"""LoRA + GRPO for Qwen2.5-0.5B-Instruct on integer arithmetic (NYU DL Fall 2026, Project 2).

Subcommands (run `python mp2.py <cmd> -h` for options):
  count    print trainable-parameter counts for a LoRA preset (no GPU needed)
  predict  single greedy completion per question -> CSV (+ .jsonl traces) and accuracy by difficulty
  sample   draw k sampled completions per TRAIN question; used for data filtering and the SFT warm start
  sft      optional warm start: SFT on the model's own correct samples (rejection sampling / STaR)
  train    GRPO with a budgeted LoRA, shaped reward, data filtering, and validation-based checkpointing

The answer parser in reward.py is the course's, unchanged. No arithmetic is computed in Python at
inference time; training labels are only read from train.csv by the reward / filtering code.
"""
import argparse, csv, json, math, random, time
from collections import defaultdict
from pathlib import Path

from reward import parse_answer, INVALID
from prompts import messages, VERSIONS

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
ATTN = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
MLP = ['gate_proj', 'up_proj', 'down_proj']

# name -> {module: rank}. Counts for Qwen2.5-0.5B (24 layers, d=896, kv=128, ffn=4864):
PRESETS = {
    'qv8':        {m: 8 for m in ['q_proj', 'v_proj']},           #   540,672 (starter baseline)
    'qv14':       {m: 14 for m in ['q_proj', 'v_proj']},          #   946,176
    'attn7':      {m: 7 for m in ATTN},                           #   946,176
    'mlp2':       {m: 2 for m in MLP},                            #   829,440
    'all1':       {m: 1 for m in ATTN + MLP},                     #   549,888
    'attn4_mlp1': {**{m: 4 for m in ATTN}, **{m: 1 for m in MLP}},  # 955,392
}


# ----------------------------------------------------------------------------- utilities
def read_rows(path, limit=0):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def pick_device(a):
    import torch
    if getattr(a, 'cpu', False):
        return 'cpu', torch.float32, False
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU found (use --cpu only for plumbing tests).')
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    return 'cuda', (torch.bfloat16 if bf16 else torch.float16), bf16


def load_base(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device, dtype, bf16 = pick_device(a)
    name = getattr(a, 'model', MODEL) or MODEL
    tok = AutoTokenizer.from_pretrained(name, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation='sdpa').to(device)
    return model, tok, device, bf16


def lora_config(preset, alpha_mult=2.0, dropout=0.0):
    from peft import LoraConfig
    ranks = PRESETS[preset]
    targets = sorted(ranks)
    r0 = ranks[targets[0]]
    return LoraConfig(task_type='CAUSAL_LM', r=r0, lora_alpha=alpha_mult * r0, target_modules=targets,
                      rank_pattern={m: r for m, r in ranks.items() if r != r0},
                      alpha_pattern={m: alpha_mult * r for m, r in ranks.items() if r != r0},
                      lora_dropout=dropout, bias='none')


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def adapters_to_fp32(model):
    # FP32 trainable adapters keep FP16/BF16 updates stable.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


def write_run_config(folder, **cfg):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    (folder / 'mp2_config.json').write_text(json.dumps(cfg, indent=2))


def prompt_version_of(adapter, fallback):
    p = Path(adapter) / 'mp2_config.json' if adapter else None
    if p and p.exists():
        return json.loads(p.read_text()).get('prompt', fallback)
    return fallback


def chat_prompt(tok, expr, version):
    return tok.apply_chat_template(messages(expr, version), tokenize=False, add_generation_prompt=True)


def greedy_eval(model, tok, rows, version, batch=64, max_new=128):
    """Single greedy completion per question; returns predictions, traces, accuracy by difficulty."""
    import torch
    was_training = model.training
    model.eval()
    preds, traces = [], []
    device = next(model.parameters()).device
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        enc = tok([chat_prompt(tok, r['expression'], version) for r in chunk], padding=True,
                  add_special_tokens=False, return_tensors='pt', return_token_type_ids=False).to(device)
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                                 pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        texts = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(chunk, texts):
            p = parse_answer(t)
            preds.append({'id': r['id'], 'answer': p})
            traces.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
                           'label': r.get('answer'), 'completion': t, 'prediction': p})
    acc = {}
    if rows and 'answer' in rows[0]:
        for level in ('all', 'easy', 'medium', 'hard'):
            sel = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if sel:
                acc[level] = sum(int(r['answer']) == p['answer'] for r, p in sel) / len(sel)
        acc['invalid'] = sum(p['answer'] == INVALID for p in preds) / len(preds)
    if was_training:
        model.train()
    return preds, traces, acc


def fmt_acc(acc):
    return ' | '.join(f'{k}: {v:.2%}' for k, v in acc.items())


# ----------------------------------------------------------------------------- split detection
import re as _re
_TWO_BY_TWO = _re.compile(r'\(?\s*(\d+)\s*\*\s*(\d+)')
_SPLIT_LINE = _re.compile(r'(?m)^\s*\d+\s*\*\s*\d0\s*=\s*-?\d+\s*$|\d+\s*\*\s*\d0\s*\+')


def is_two_by_two(expression):
    """True when the expression multiplies two numbers that both have two or more digits."""
    m = _TWO_BY_TWO.search(expression)
    return bool(m) and int(m.group(1)) >= 10 and int(m.group(2)) >= 10


def guide_prefix(expression):
    """Start of a split for 'ab * cd ...' questions, built only by copying digits (no arithmetic):
    '66 * 78 - 26' -> '66 * 70 = '. Used only when collecting SFT examples, never at inference."""
    m = _re.match(r'\s*(\d+)\s*\*\s*(\d+)', expression)
    if m and len(m.group(1)) >= 2 and len(m.group(2)) == 2:
        return f'{m.group(1)} * {m.group(2)[0]}0 = '
    return ''


def split_lines(expression):
    """Line starts a complete split must contain for 'ab * cd ...', built by copying digits only:
    '35 * 44 - 34' -> ['35 * 40 =', '35 * 4 =']; '36 * 82 - 50' -> ['36 * 80 =', '36 * 2 =']."""
    m = _re.match(r'\s*(\d+)\s*\*\s*(\d+)', expression)
    if not (m and len(m.group(1)) >= 2 and len(m.group(2)) == 2):
        return []
    a, b = m.group(1), m.group(2)
    starts = [f'{a} * {b[0]}0 =']
    if b[1] != '0':
        starts.append(f'{a} * {b[1]} =')
    return starts


def complete_split(text, expression):
    """Structure check only (no arithmetic): every split line is present, plus an addition line
    combining the two partial products when there are two."""
    starts = split_lines(expression)
    if not starts:
        return False
    lines = [l.strip() for l in text.splitlines()]
    norm = lambda l: _re.sub(r'\s+', ' ', l)
    for st in starts:
        if not any(norm(l).startswith(st) for l in lines):
            return False
    if len(starts) == 2 and not any(_re.fullmatch(r'-?\d+\s*\+\s*-?\d+\s*=\s*-?\d+', l) for l in lines):
        return False
    return True


def sub_digits(expression):
    """For 'ab * cd - ef' return ('e', 'f') copied from the question, else None."""
    m = _re.fullmatch(r'\s*\d+\s*\*\s*\d+\s*-\s*(\d\d)\s*', expression)
    return (m.group(1)[0], m.group(1)[1]) if m else None


def complete_split2(text, expression):
    """complete_split plus the final subtraction written as tens then ones (structure check only)."""
    if not complete_split(text, expression):
        return False
    d = sub_digits(expression)
    if not d:
        return True
    lines = [_re.sub(r'\s+', ' ', l.strip()) for l in text.splitlines()]
    if not any(_re.fullmatch(rf'-?\d+ - {d[0]}0 = -?\d+', l) for l in lines):
        return False
    if d[1] != '0' and not any(_re.fullmatch(rf'-?\d+ - {d[1]} = -?\d+', l) for l in lines):
        return False
    return True


def digit_line(expression):
    """'67 * 78 - 39' -> '67 * 7 =' (copied digits): the one-digit product before the tens product."""
    m = _re.match(r'\s*(\d+)\s*\*\s*(\d+)', expression)
    if not (m and len(m.group(1)) >= 2 and len(m.group(2)) == 2):
        return ''
    return f'{m.group(1)} * {m.group(2)[0]} ='


def complete_split3(text, expression):
    """complete_split2 plus the one-digit product line before the tens product (structure check only)."""
    if not complete_split2(text, expression):
        return False
    d = digit_line(expression)
    norm = lambda l: _re.sub(r'\s+', ' ', l.strip())
    return not d or any(norm(l).startswith(d) for l in text.splitlines())


def shows_split(text):
    """True when the working multiplies by a multiple of ten (the tens part of a tens/ones split)."""
    return bool(_SPLIT_LINE.search(text))


# ----------------------------------------------------------------------------- rewards
def _texts(completions):
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def correct_reward(completions, answer, **kw):
    """1 if correct else 0. Logged with weight 0 in 'shaped' mode so the training accuracy is plotted."""
    return [1.0 if parse_answer(t) == int(a) else 0.0 for t, a in zip(_texts(completions), answer)]


def starter_reward(completions, answer, **kw):
    from reward import arithmetic_reward
    return arithmetic_reward(completions, answer, **kw)


def shaped_reward(completions, answer, **kw):
    """Starter reward + partial credit for near misses + a mild penalty for rambling.
    correct -> 1.0; valid but wrong -> 0.1 + up to 0.3 when within 10% of the label; invalid -> 0.0.
    Near-miss credit keeps a learning signal on hard questions where a whole group is wrong."""
    out = []
    for t, a in zip(_texts(completions), answer):
        a = int(a); p = parse_answer(t)
        if p == a:
            r = 1.0
        elif p == INVALID:
            r = 0.0
        else:
            rel = abs(p - a) / max(abs(a), 1)
            r = 0.1 + 0.3 * max(0.0, 1.0 - 10.0 * rel)
        lines = [l for l in t.strip().splitlines() if l.strip()]
        if len(lines) > 8:                      # far more steps than any question needs
            r -= 0.05
        out.append(r)
    return out



def split_reward(completions, answer, expression=None, **kw):
    """shaped reward + 0.1 for showing the tens/ones split on two-digit x two-digit questions
    (only when the answer is in valid format). Correctness (1.0) still dominates."""
    base = shaped_reward(completions, answer)
    if expression is None:
        return base
    out = []
    for r, t, e in zip(base, _texts(completions), expression):
        if is_two_by_two(e) and parse_answer(t) != INVALID and shows_split(t):
            r += 0.1
        out.append(r)
    return out


def split_strict_reward(completions, answer, expression=None, **kw):
    """For two-digit x two-digit questions a correct answer counts fully only when the split is shown:
    correct + split -> 1.1, correct without split -> 0.6. Other questions: shaped reward."""
    base = shaped_reward(completions, answer)
    if expression is None:
        return base
    out = []
    for r, t, e, a in zip(base, _texts(completions), expression, answer):
        if is_two_by_two(e) and parse_answer(t) != INVALID:
            if shows_split(t):
                r += 0.1
            elif parse_answer(t) == int(a):
                r = 0.6
        out.append(r)
    return out


def split_full_reward(completions, answer, expression=None, **kw):
    """Two-digit x two-digit questions: reward a COMPLETE split (tens line, ones line, addition).
    correct+complete 1.2 | correct, not complete 0.5 | wrong but complete 0.3 | wrong, incomplete 0.05 (valid) / 0.
    Other questions: shaped reward. Only the final answer is compared with the label; the split check is
    a pure text-structure check built from the question's digits."""
    base = shaped_reward(completions, answer)
    if expression is None:
        return base
    out = []
    for r, t, e, a in zip(base, _texts(completions), expression, answer):
        if split_lines(e):
            p = parse_answer(t)
            full = complete_split(t, e)
            if p == INVALID:
                r = 0.0
            elif p == int(a):
                r = 1.2 if full else 0.5
            else:
                r = 0.3 if full else 0.05
        out.append(r)
    return out


def split_full2_reward(completions, answer, expression=None, **kw):
    """Like split_full, but a complete answer must also write the final subtraction as tens then ones."""
    base = shaped_reward(completions, answer)
    if expression is None:
        return base
    out = []
    for r, t, e, a in zip(base, _texts(completions), expression, answer):
        if split_lines(e):
            p = parse_answer(t)
            full = complete_split2(t, e)
            if p == INVALID:
                r = 0.0
            elif p == int(a):
                r = 1.2 if full else 0.5
            else:
                r = 0.3 if full else 0.05
        out.append(r)
    return out


def split_full3_reward(completions, answer, expression=None, **kw):
    """Like split_full2, but a complete answer must also include the one-digit product line."""
    base = shaped_reward(completions, answer)
    if expression is None:
        return base
    out = []
    for r, t, e, a in zip(base, _texts(completions), expression, answer):
        if split_lines(e):
            p = parse_answer(t)
            full = complete_split3(t, e)
            if p == INVALID:
                r = 0.0
            elif p == int(a):
                r = 1.2 if full else 0.5
            else:
                r = 0.3 if full else 0.05
        out.append(r)
    return out


# ----------------------------------------------------------------------------- commands
def cmd_count(a):
    """Exact counts on the real architecture, built from its config with random (meta) weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config
    from peft import get_peft_model
    try:
        cfg = AutoConfig.from_pretrained(a.model or MODEL)
    except Exception:  # offline: Qwen2.5-0.5B-Instruct's published config
        cfg = Qwen2Config(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                          num_attention_heads=14, num_key_value_heads=2, tie_word_embeddings=True)
    for name in ([a.preset] if a.preset else PRESETS):
        with torch.device('meta'):
            m = AutoModelForCausalLM.from_config(cfg)
        n = count_trainable(get_peft_model(m, lora_config(name)))
        print(f'{name:12s} {n:>10,d}  {"OK" if n <= CAP else "OVER CAP"}')


def cmd_predict(a):
    from peft import PeftModel
    model, tok, _, _ = load_base(a)
    version = prompt_version_of(a.adapter, a.prompt)
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    print(f'Prompt template: {version}; max_new_tokens={a.max_new}')
    rows = read_rows(a.data, a.limit)
    preds, traces, acc = greedy_eval(model, tok, rows, version, a.batch, a.max_new)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    if acc:
        print('Accuracy ->', fmt_acc(acc))
    print(f'Saved {len(preds)} predictions to {a.output}')


def _gen_lines(model, tok, texts, temperature, max_new=10):
    """Sample a short continuation for each text and keep only the number at the start of the first line."""
    import torch
    enc = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt',
              return_token_type_ids=False).to(next(model.parameters()).device)
    with torch.inference_mode():
        ids = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                             top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id)
    outs = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    vals = []
    for o in outs:
        m = _re.match(r'\s*(-?\d+)', o.split('\n')[0])
        vals.append(m.group(1) if m else o.split('\n')[0].strip())
    return vals


def staged_split_samples(model, tok, rows, version, k, temperature, max_new, split_sub=False, digit_first=False):
    """For two-digit x two-digit questions: build each answer line by line. Line starts are copied from the
    question's digits ('35 * 40 = ', '35 * 4 = ') or from the model's OWN previous results ('1400 + 140 = ');
    every number after '=' is generated by the model. Used only to collect SFT examples."""
    prompts, starts, comps = [], [], []
    for r in rows:
        for _ in range(k):
            prompts.append(chat_prompt(tok, r['expression'], version))
            st = split_lines(r['expression'])
            starts.append(([digit_line(r['expression'])] + st) if digit_first and st else st)
            comps.append('')
    # partial products (with digit_first: one-digit product, tens product, ones product)
    vals = [[] for _ in prompts]
    for step in range(max((len(st) for st in starts), default=0)):
        idx = [i for i, st in enumerate(starts) if len(st) > step]
        if not idx:
            break
        for i in idx:
            comps[i] += starts[i][step] + ' '
        new = _gen_lines(model, tok, [prompts[i] + comps[i] for i in idx], temperature)
        for i, v in zip(idx, new):
            comps[i] += v + '\n'
            vals[i].append(v)
    # addition of the two partial products (copied from the model's own lines)
    idx = [i for i in range(len(prompts)) if len(split_lines(rows[i // k]['expression'])) == 2]
    if idx:
        for i in idx:
            comps[i] += f'{vals[i][-2]} + {vals[i][-1]} = '
        new = _gen_lines(model, tok, [prompts[i] + comps[i] for i in idx], temperature)
        for i, v in zip(idx, new):
            comps[i] += v + '\n'
            vals[i].append(v)
    # optional: final subtraction as tens then ones; the left number is the model's own last result
    if split_sub:
        subd = [sub_digits(rows[i // k]['expression']) for i in range(len(prompts))]
        idx = [i for i, d in enumerate(subd) if d and vals[i]]
        if idx:
            for i in idx:
                comps[i] += f'{vals[i][-1]} - {subd[i][0]}0 = '
            new = _gen_lines(model, tok, [prompts[i] + comps[i] for i in idx], temperature)
            for i, v in zip(idx, new):
                comps[i] += v + '\n'
                vals[i].append(v)
            idx = [i for i in idx if subd[i][1] != '0']
            for i in idx:
                comps[i] += f'{vals[i][-1]} - {subd[i][1]} = '
            if idx:
                new = _gen_lines(model, tok, [prompts[i] + comps[i] for i in idx], temperature)
                for i, v in zip(idx, new):
                    comps[i] += v + '\n'
    # the rest of the answer, free generation
    import torch
    enc = tok([p + c for p, c in zip(prompts, comps)], padding=True, add_special_tokens=False,
              return_tensors='pt', return_token_type_ids=False).to(next(model.parameters()).device)
    with torch.inference_mode():
        ids = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                             top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id)
    rest = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return [c + r for c, r in zip(comps, rest)]


def cmd_sample(a):
    """k sampled completions per train question with the current policy (base or adapter)."""
    import torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(a.seed)
    model, tok, device, _ = load_base(a)
    version = prompt_version_of(a.adapter, a.prompt)
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    rows = read_rows(a.data, a.limit)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out = a.output.open('w')
    n_guided = 0
    t0 = time.monotonic()
    if a.guide_full:
        staged = [r for r in rows if split_lines(r['expression'])]
        rows = [r for r in rows if not split_lines(r['expression'])]
        for i in range(0, len(staged), a.batch):
            chunk = staged[i:i + a.batch]
            texts = staged_split_samples(model, tok, chunk, version, a.k, a.temperature, a.max_new,
                                         split_sub=a.split_sub, digit_first=a.digit_first)
            for j, r in enumerate(chunk):
                comps = texts[j * a.k:(j + 1) * a.k]
                ok = [parse_answer(c) == int(r['answer']) for c in comps]
                out.write(json.dumps({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                                      'answer': int(r['answer']), 'pass_rate': sum(ok) / a.k, 'guided': True,
                                      'correct': [c for c, k in zip(comps, ok) if k]}) + '\n')
            n_guided += len(chunk)
            print(f'staged split: {min(i + a.batch, len(staged))}/{len(staged)} questions, '
                  f'{time.monotonic() - t0:.0f}s', flush=True)
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        prefixes = [guide_prefix(r['expression']) if a.guide_split else '' for r in chunk]
        n_guided += sum(bool(p) for p in prefixes)
        enc = tok([chat_prompt(tok, r['expression'], version) + p for r, p in zip(chunk, prefixes)], padding=True,
                  add_special_tokens=False, return_tensors='pt', return_token_type_ids=False).to(device)
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=a.temperature,
                                 top_p=1.0, top_k=0, num_return_sequences=a.k, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        for j, r in enumerate(chunk):
            comps = [prefixes[j] + t for t in texts[j * a.k:(j + 1) * a.k]]
            ok = [parse_answer(c) == int(r['answer']) for c in comps]
            out.write(json.dumps({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                                  'answer': int(r['answer']), 'pass_rate': sum(ok) / a.k,
                                  'correct': [c for c, k in zip(comps, ok) if k]}) + '\n')
        print(f'{min(i + a.batch, len(rows))}/{len(rows)} questions, {time.monotonic() - t0:.0f}s', flush=True)
    out.close()
    if a.guide_split or a.guide_full:
        print(f'Guided {n_guided} two-digit x two-digit questions')
    summarize_samples(a.output)


def summarize_samples(path):
    recs = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in recs:
        by[r['difficulty']].append(r['pass_rate'])
    for d, v in sorted(by.items()):
        print(f'{d:6s} mean pass@1={sum(v) / len(v):.2%}  all-correct={sum(x == 1 for x in v)}  '
              f'all-wrong={sum(x == 0 for x in v)}  n={len(v)}')


def cmd_sft(a):
    """Warm start on the model's OWN correct completions for train questions (rejection sampling).
    Targets come from the model, filtered by the provided train labels; nothing is generated by Python."""
    import torch
    from peft import get_peft_model
    from transformers import set_seed, get_cosine_schedule_with_warmup
    set_seed(a.seed); random.seed(a.seed)
    model, tok, device, bf16 = load_base(a)
    version = a.prompt
    model = get_peft_model(model, lora_config(a.preset, a.alpha_mult))
    adapters_to_fp32(model)
    n = count_trainable(model); print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP
    pairs = []
    for rec in map(json.loads, open(a.samples)):
        if rec['correct']:
            # shortest = most concise; longest = most worked steps (e.g. tens/ones split); all = up to 4 distinct
            uniq = sorted(dict.fromkeys(c.strip() for c in rec['correct']), key=len)  # deterministic tie order
            if a.pick in ('full', 'full2', 'full3') and split_lines(rec['expression']):
                check = {'full': complete_split, 'full2': complete_split2, 'full3': complete_split3}[a.pick]
                full = [c for c in uniq if check(c, rec['expression']) and ',' not in c]
                if not full:
                    continue          # no correct complete split: leave this question out of SFT
                chosen = full[:a.per_question]
            elif a.pick == 'split' and is_two_by_two(rec['expression']):
                split = [c for c in uniq if shows_split(c)]
                if not split:
                    continue          # no correct split-style answer: leave this question out of SFT
                chosen = split[:1]
            else:
                chosen = {'shortest': uniq[:1], 'longest': uniq[-1:], 'all': uniq[-4:], 'split': uniq[:1], 'full': uniq[:1], 'full2': uniq[:1], 'full3': uniq[:1]}[a.pick]
            pairs += [(rec['expression'], c) for c in chosen]
    print(f'SFT examples: {len(pairs)}')
    eos = tok.convert_tokens_to_ids('<|im_end|>') if '<|im_end|>' in tok.get_vocab() else tok.eos_token_id
    data = []
    for expr, comp in pairs:
        p = tok(chat_prompt(tok, expr, version), add_special_tokens=False)['input_ids']
        c = tok(comp, add_special_tokens=False)['input_ids'] + [eos]
        data.append((p + c, [-100] * len(p) + c))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(data) / a.batch) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    model.train(); step = 0; t0 = time.monotonic(); hist = []
    ctx = torch.autocast(device_type=device, dtype=torch.bfloat16 if bf16 else torch.float16) if device == 'cuda' \
        else torch.autocast(device_type='cpu', enabled=False)
    scaler = torch.amp.GradScaler(enabled=(device == 'cuda' and not bf16))
    for ep in range(a.epochs):
        random.shuffle(data)
        for i in range(0, len(data), a.batch):
            b = data[i:i + a.batch]; L = max(len(x) for x, _ in b)
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in b], device=device)
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in b], device=device)
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in b], device=device)
            with ctx:
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            hist.append({'step': step, 'loss': loss.item()})
            if step % 10 == 0:
                print(f'epoch {ep} step {step}/{steps} loss {loss.item():.4f}', flush=True)
    out = a.output / 'adapter'
    model.save_pretrained(str(out)); tok.save_pretrained(str(out))
    write_run_config(out, prompt=version, preset=a.preset, stage='sft', seed=a.seed, pick=a.pick)
    (a.output / 'history.json').write_text(json.dumps(hist, indent=2))
    _, traces, acc = greedy_eval(model, tok, read_rows(a.val, a.val_limit), version, a.eval_batch, a.max_new)
    print('SFT-only validation ->', fmt_acc(acc))
    (a.output / 'stats.json').write_text(json.dumps({'trainable_parameters': n, 'seconds': time.monotonic() - t0,
                                                     'examples': len(data), 'val': acc}, indent=2))


def build_train_rows(a):
    rows = read_rows(a.data)
    if a.filter_samples:
        rate = {r['id']: r['pass_rate'] for r in map(json.loads, open(a.filter_samples))}
        before = len(rows)
        # A question every sample already solves gives zero GRPO gradient: drop it.
        rows = [r for r in rows if rate.get(r['id'], 0.0) < a.drop_above]
        print(f'Filtering: kept {len(rows)}/{before} questions with sampled pass rate < {a.drop_above}')
    weights = {'easy': a.w_easy, 'medium': a.w_medium, 'hard': a.w_hard}
    out = []
    for r in rows:  # integer reweighting by repetition
        out += [r] * max(0, int(round(weights[r['difficulty']])))
    if a.curriculum:  # easy -> medium -> hard, otherwise shuffled by the trainer
        order = {'easy': 0, 'medium': 1, 'hard': 2}
        random.Random(a.seed).shuffle(out)
        out.sort(key=lambda r: order[r['difficulty']])
    from collections import Counter
    print('Training mix:', dict(Counter(r['difficulty'] for r in out)))
    return out


def cmd_train(a):
    import torch
    from datasets import Dataset
    from peft import get_peft_model, PeftModel
    from transformers import set_seed, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    model, tok, device, bf16 = load_base(a)
    version = prompt_version_of(a.init_adapter, a.prompt)
    if a.init_adapter:  # continue from an SFT warm start
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
        preset = json.loads((Path(a.init_adapter) / 'mp2_config.json').read_text()).get('preset', a.preset)
    else:
        model = get_peft_model(model, lora_config(a.preset, a.alpha_mult)); preset = a.preset
    adapters_to_fp32(model)
    n = count_trainable(model); print(f'Trainable parameters: {n:,}  (preset {preset}, prompt {version})')
    assert 0 < n <= CAP
    rows = build_train_rows(a)
    ds = Dataset.from_list([{'prompt': messages(r['expression'], version), 'answer': int(r['answer']),
                             'expression': r['expression']} for r in rows])

    longest = max(len(tok.apply_chat_template(p, add_generation_prompt=True)) for p in ds['prompt'])
    print(f'Longest prompt: {longest} tokens (limit {a.max_prompt})')
    if longest > a.max_prompt:
        raise SystemExit(f'Prompts up to {longest} tokens exceed --max-prompt {a.max_prompt}: TRL would cut the '
                         f'question off the start. Raise --max-prompt.')
    rewards = {'starter': [starter_reward, correct_reward], 'shaped': [shaped_reward, correct_reward],
               'split': [split_reward, correct_reward], 'split_strict': [split_strict_reward, correct_reward],
               'split_full': [split_full_reward, correct_reward],
               'split_full2': [split_full2_reward, correct_reward],
               'split_full3': [split_full3_reward, correct_reward]}[a.reward]
    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=a.steps, learning_rate=a.lr, lr_scheduler_type=a.scheduler,
        warmup_ratio=a.warmup, per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=a.prompts_per_step * a.group // a.micro_batch,
        num_generations=a.group, max_prompt_length=a.max_prompt, max_completion_length=a.max_new,
        temperature=a.temperature, top_p=1.0, top_k=None, beta=a.beta, loss_type=a.loss,
        scale_rewards=not a.no_scale_rewards, epsilon=a.clip, num_iterations=1,
        reward_weights=[1.0, 0.0], shuffle_dataset=not a.curriculum,
        fp16=(device == 'cuda' and not bf16), bf16=bf16, use_cpu=(device == 'cpu'),
        gradient_checkpointing=device == 'cuda', gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False, logging_steps=a.log_every, save_strategy='no', report_to='none',
        remove_unused_columns=False, seed=a.seed, log_completions=False, disable_tqdm=True)

    val_rows = read_rows(a.val, a.val_limit)
    best = {'acc': -1.0, 'step': None}
    evals = []

    class ValCallback(TrainerCallback):
        """Greedy validation accuracy every --eval-every steps; keeps the best adapter (selection on val only)."""
        def on_step_end(self, args, state, control, **kw):
            if a.eval_every and state.global_step % a.eval_every == 0:
                self.run(state.global_step)
        def run(self, step):
            _, traces, acc = greedy_eval(model, tok, val_rows, version, a.eval_batch, a.max_new_eval)
            acc['step'] = step; evals.append(acc)
            print(f'[val @ step {step}] {fmt_acc({k: v for k, v in acc.items() if k != "step"})}', flush=True)
            if acc['all'] > best['acc']:
                best.update(acc=acc['all'], step=step)
                out = a.output / 'best_adapter'
                model.save_pretrained(str(out)); tok.save_pretrained(str(out))
                write_run_config(out, prompt=version, preset=preset, stage='grpo', step=step, seed=a.seed)

    cb = ValCallback()
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=rewards,
                          train_dataset=ds, callbacks=[cb])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    if a.eval_every:
        cb.run(0)  # starting point (base or SFT)
    trainer.train()
    train_secs = time.monotonic() - t0
    if a.eval_every and (not evals or evals[-1]['step'] != a.steps):
        cb.run(a.steps)
    last = a.output / 'adapter'
    model.save_pretrained(str(last)); tok.save_pretrained(str(last))
    write_run_config(last, prompt=version, preset=preset, stage='grpo', step=a.steps, seed=a.seed)
    (a.output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    (a.output / 'val_curve.json').write_text(json.dumps(evals, indent=2))
    stats = {'trainable_parameters': n, 'preset': preset, 'prompt': version, 'reward': a.reward,
             'seconds_total': train_secs, 'steps': a.steps, 'group': a.group,
             'prompts_per_step': a.prompts_per_step, 'lr': a.lr, 'beta': a.beta, 'temperature': a.temperature,
             'loss': a.loss, 'seed': a.seed, 'best_val': best, 'train_questions': len(rows),
             'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else None,
             'args': {k: str(v) for k, v in vars(a).items()}}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != 'args'}, indent=2))


# ----------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(s):
        s.add_argument('--model', default=MODEL, help=argparse.SUPPRESS)
        s.add_argument('--cpu', action='store_true', help='plumbing tests only')
        s.add_argument('--seed', type=int, default=42)

    c = sub.add_parser('count'); c.add_argument('--preset', choices=PRESETS); c.add_argument('--model', default=None)

    e = sub.add_parser('predict'); common(e)
    e.add_argument('--data', type=Path, default=Path('validation.csv'))
    e.add_argument('--adapter', type=Path)
    e.add_argument('--prompt', choices=VERSIONS, default='v1', help='used only when no adapter config exists')
    e.add_argument('--output', type=Path, default=Path('predictions.csv'))
    e.add_argument('--batch', type=int, default=64); e.add_argument('--limit', type=int, default=0)
    e.add_argument('--max-new', type=int, default=128, help='rules allow at most 128')

    s = sub.add_parser('sample'); common(s)
    s.add_argument('--data', type=Path, default=Path('train.csv'))
    s.add_argument('--adapter', type=Path); s.add_argument('--prompt', choices=VERSIONS, default='v2')
    s.add_argument('--output', type=Path, default=Path('samples.jsonl'))
    s.add_argument('--k', type=int, default=8); s.add_argument('--temperature', type=float, default=1.0)
    s.add_argument('--batch', type=int, default=32); s.add_argument('--limit', type=int, default=0)
    s.add_argument('--guide-split', action='store_true',
                   help='start answers to two-digit x two-digit questions with the first split line (SFT data only)')
    s.add_argument('--digit-first', action='store_true',
                   help='with --guide-full: write the one-digit product before the tens product')
    s.add_argument('--split-sub', action='store_true',
                   help='with --guide-full: also write the final subtraction as tens then ones')
    s.add_argument('--guide-full', action='store_true',
                   help='build two-digit x two-digit answers line by line: all split line starts given, model computes every number (SFT data only)')
    s.add_argument('--max-new', type=int, default=128)

    f = sub.add_parser('sft'); common(f)
    f.add_argument('--samples', type=Path, default=Path('samples.jsonl'))
    f.add_argument('--prompt', choices=VERSIONS, default='v2')
    f.add_argument('--preset', choices=PRESETS, default='attn4_mlp1'); f.add_argument('--alpha-mult', type=float, default=2.0)
    f.add_argument('--lr', type=float, default=2e-4); f.add_argument('--epochs', type=int, default=2)
    f.add_argument('--pick', choices=['shortest', 'longest', 'all', 'split', 'full', 'full2', 'full3'], default='shortest',
                   help='which correct sample(s) per question to train on')
    f.add_argument('--per-question', type=int, default=1,
                   help='with --pick full/full2/full3: distinct complete answers kept per two-digit product question')
    f.add_argument('--batch', type=int, default=16)
    f.add_argument('--val', type=Path, default=Path('validation.csv')); f.add_argument('--val-limit', type=int, default=0)
    f.add_argument('--eval-batch', type=int, default=64); f.add_argument('--max-new', type=int, default=128)
    f.add_argument('--output', type=Path, default=Path('runs/sft'))

    t = sub.add_parser('train'); common(t)
    t.add_argument('--data', type=Path, default=Path('train.csv'))
    t.add_argument('--output', type=Path, default=Path('runs/grpo'))
    t.add_argument('--init-adapter', type=Path, help='SFT adapter to continue from')
    t.add_argument('--prompt', choices=VERSIONS, default='v2')
    t.add_argument('--preset', choices=PRESETS, default='attn4_mlp1'); t.add_argument('--alpha-mult', type=float, default=2.0)
    t.add_argument('--reward', choices=['starter', 'shaped', 'split', 'split_strict', 'split_full', 'split_full2', 'split_full3'], default='shaped')
    t.add_argument('--steps', type=int, default=600)
    t.add_argument('--group', type=int, default=8, help='completions per question (G)')
    t.add_argument('--prompts-per-step', type=int, default=8)
    t.add_argument('--micro-batch', type=int, default=16, help='completions per forward/backward')
    t.add_argument('--lr', type=float, default=5e-5); t.add_argument('--scheduler', default='cosine')
    t.add_argument('--warmup', type=float, default=0.05)
    t.add_argument('--beta', type=float, default=0.02, help='KL penalty')
    t.add_argument('--temperature', type=float, default=1.0)
    t.add_argument('--loss', choices=['grpo', 'bnpo', 'dr_grpo'], default='grpo')
    t.add_argument('--no-scale-rewards', action='store_true'); t.add_argument('--clip', type=float, default=0.2)
    t.add_argument('--max-prompt', type=int, default=512,
                   help='prompt token limit in GRPO; TRL cuts longer prompts from the START (the question)'); t.add_argument('--max-new', type=int, default=128)
    t.add_argument('--filter-samples', type=Path, help='samples.jsonl from `sample`; drops already-solved questions')
    t.add_argument('--drop-above', type=float, default=1.0, help='drop questions with pass rate >= this')
    t.add_argument('--w-easy', type=float, default=1); t.add_argument('--w-medium', type=float, default=1)
    t.add_argument('--w-hard', type=float, default=2)
    t.add_argument('--curriculum', action='store_true', help='easy -> medium -> hard instead of shuffling')
    t.add_argument('--val', type=Path, default=Path('validation.csv')); t.add_argument('--val-limit', type=int, default=0)
    t.add_argument('--eval-every', type=int, default=50); t.add_argument('--eval-batch', type=int, default=64)
    t.add_argument('--max-new-eval', type=int, default=128); t.add_argument('--log-every', type=int, default=5)

    a = p.parse_args()
    {'count': cmd_count, 'predict': cmd_predict, 'sample': cmd_sample, 'sft': cmd_sft, 'train': cmd_train}[a.cmd](a)


if __name__ == '__main__':
    main()
