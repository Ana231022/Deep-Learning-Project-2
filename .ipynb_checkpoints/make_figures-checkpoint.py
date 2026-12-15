"""Report figures from saved results (no GPU, no training). Run from the project folder:
    python make_figures.py
or paste into a notebook cell. Writes PNGs to figures/ and prints the tables behind them.
Missing runs are skipped with a note, so it works on a partial set of results."""
import json, re
from pathlib import Path
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

FIG = Path('figures'); FIG.mkdir(exist_ok=True)
GOLD = pd.read_csv('validation.csv')
LEVELS = ['easy', 'medium', 'hard']
GREY, BLUE, LIGHT = '#9e9e9e', '#1f6fd1', '#9cc3f0'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# label -> predictions CSV (validation)
MAIN = [
    ('Frozen base (v1)',        'results/base_v1_val.csv'),
    ('Starter GRPO baseline',   'results/starter_val.csv'),
    ('GRPO, our settings (v1)', 'results/main_val.csv'),
    ('SFT + GRPO (v2)',         'results/sft_grpo_long_val.csv'),
    ('Complete split (v3)',     'results/grpo_fullsft_val.csv'),
    ('+ split subtraction (v4)','results/grpo_full2_val.csv'),
    ('+ one-digit tens (v5)',   'results/grpo_full3_val.csv'),
]
SFT_PAIRS = [  # (label, SFT-only csv, SFT+GRPO csv)
    ('v2 (longest)', 'results/sft_long_only_val.csv',  'results/sft_grpo_long_val.csv'),
    ('v3',           'results/sft_full_only_val.csv',  'results/grpo_fullsft_val.csv'),
    ('v4',           'results/sft_full2_only_val.csv', 'results/grpo_full2_val.csv'),
    ('v5',           'results/sft_full3_only_val.csv', 'results/grpo_full3_val.csv'),
]
ABL = ['ref', 'starter_reward', 'group4', 'lora_qv8', 'no_filter']
ABL_NAMES = {'ref': 'Reference', 'starter_reward': 'Starter reward', 'group4': 'Group size 4',
             'lora_qv8': 'LoRA q,v rank 8', 'no_filter': 'No filtering'}
TWO_BY_TWO = [
    ('Frozen base (v3)',               'results/base_v3_val.jsonl',          'recall'),
    ('SFT + GRPO (v2)',                'results/sft_grpo_long_val.jsonl',    'recall'),
    ('Split prompt (v3)',              'results/sft_grpo_split_val.jsonl',   'recall'),
    ('First line guided',              'results/sft_grpo_guided_val.jsonl',  'recall'),
    ('Complete-split reward only',     'results/grpo_full_val.jsonl',        'recall'),
    ('Complete-split SFT only (v3)',   'results/sft_full_only_val.jsonl',    'split'),
    ('Complete split + GRPO (v3)',     'results/grpo_fullsft_val.jsonl',     'split'),
    ('Complete split + GRPO (v4)',     'results/grpo_full2_val.jsonl',       'split'),
    ('Complete split + GRPO (v5)',     'results/grpo_full3_val.jsonl',       'split'),
]
FINAL_RUN = 'runs/grpo_full3'
WARM_RUNS = [('v3', 'runs/grpo_fullsft'), ('v4', 'runs/grpo_full2'), ('v5', 'runs/grpo_full3')]


def have(path):
    ok = Path(path).exists()
    if not ok:
        print(f'  (skipped, not found: {path})')
    return ok


def acc(csv_path):
    df = GOLD.merge(pd.read_csv(csv_path), on='id', suffixes=('', '_pred'))
    ok = df['answer'] == df['answer_pred']
    row = {'all': ok.mean() * 100}
    for lv in LEVELS:
        row[lv] = ok[df.difficulty == lv].mean() * 100
    return row


def bar_labels(ax, bars, fmt='{:.1f}'):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha='center', va='bottom', fontsize=8, xytext=(0, 2), textcoords='offset points')


# 1) Progression: overall + per difficulty
print('\n[1] Validation accuracy by method')
rows = [{'model': n, **acc(p)} for n, p in MAIN if have(p)]
if rows:
    t = pd.DataFrame(rows).set_index('model'); print(t.round(1).to_string())
    fig, ax = plt.subplots(figsize=(11, 4.2))
    xs = range(len(t)); w = 0.2
    for k, (col, c) in enumerate(zip(['all'] + LEVELS, [BLUE, '#c7c7c7', GREY, '#4d4d4d'])):
        bars = ax.bar([x + (k - 1.5) * w for x in xs], t[col], w, label=col, color=c)
        if col == 'all':
            bar_labels(ax, bars)
    ax.set_xticks(list(xs)); ax.set_xticklabels(t.index, rotation=15, ha='right')
    ax.set_ylabel('Validation accuracy (%)'); ax.set_ylim(0, 108)
    ax.legend(ncol=4, frameon=False, loc='lower right', bbox_to_anchor=(1, 1.0))
    ax.set_title(f"Validation accuracy: {t['all'].iloc[0]:.1f}% → {t['all'].iloc[-1]:.1f}%", loc='left')
    fig.tight_layout(); fig.savefig(FIG / 'fig1_progression.png', dpi=200); plt.close(fig)

# 2) SFT-only vs SFT + GRPO
print('\n[2] SFT warm start vs SFT + GRPO')
pairs = [(n, acc(a)['all'], acc(b)['all']) for n, a, b in SFT_PAIRS if have(a) and have(b)]
if pairs:
    t = pd.DataFrame(pairs, columns=['prompt', 'SFT only', 'SFT + GRPO']).set_index('prompt')
    t['GRPO gain'] = t['SFT + GRPO'] - t['SFT only']; print(t.round(1).to_string())
    fig, ax = plt.subplots(figsize=(7, 3.8)); xs = range(len(t)); w = 0.38
    bar_labels(ax, ax.bar([x - w / 2 for x in xs], t['SFT only'], w, label='SFT only', color=LIGHT))
    bar_labels(ax, ax.bar([x + w / 2 for x in xs], t['SFT + GRPO'], w, label='SFT + GRPO', color=BLUE))
    ax.set_xticks(list(xs)); ax.set_xticklabels(t.index); ax.set_ylim(80, 101)
    ax.set_ylabel('Validation accuracy (%)  (axis starts at 80)'); ax.legend(frameon=False, loc='lower right')
    ax.set_title('The SFT warm start carries most of the gain; GRPO adds a little')
    fig.tight_layout(); fig.savefig(FIG / 'fig2_sft_vs_grpo.png', dpi=200); plt.close(fig)

# 3) Two-digit x two-digit products: recall vs complete split
print('\n[3] Accuracy on two-digit x two-digit questions')
tbt = lambda e: bool(re.search(r'(\d{2,}) \* (\d{2,})', e))
rows = []
for n, p, kind in TWO_BY_TWO:
    if have(p):
        d = pd.read_json(p, lines=True); d = d[d.expression.map(tbt)]
        rows.append({'run': n, 'acc': (d.prediction == d.label).mean() * 100, 'n': len(d), 'kind': kind})
if rows:
    t = pd.DataFrame(rows); print(t.round(1).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
    bars = ax.barh(t.run[::-1], t.acc[::-1], color=[BLUE if k == 'split' else GREY for k in t.kind[::-1]])
    for b in bars:
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f'{b.get_width():.0f}%', va='center', fontsize=8)
    best = t[t.kind == 'recall'].acc.max()
    ax.axvline(best, ls='--', color='#555', lw=1); ax.text(best - 1, len(t) - 0.4, f'best without split: {best:.0f}%',
                                                           ha='right', fontsize=8, color='#555')
    ax.set_xlim(0, 105); ax.set_xlabel(f'Accuracy on the {t.n.iloc[0]} two-digit product questions (%)')
    ax.set_title('Writing out the complete split broke the recall ceiling')
    fig.tight_layout(); fig.savefig(FIG / 'fig3_two_digit_products.png', dpi=200); plt.close(fig)

# 4) Controlled variations
print('\n[4] Controlled variations (300 steps each)')
rows = [{'variation': ABL_NAMES[n], **acc(f'results/abl_{n}_val.csv')} for n in ABL if have(f'results/abl_{n}_val.csv')]
if rows:
    t = pd.DataFrame(rows).set_index('variation'); print(t.round(1).to_string())
    se = (t['all'].mean() / 100 * (1 - t['all'].mean() / 100) / len(GOLD)) ** 0.5 * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars = ax.bar(t.index, t['all'], yerr=se, capsize=4, color=[BLUE] + [GREY] * (len(t) - 1))
    bar_labels(ax, bars); ax.set_ylim(0, 70); ax.set_ylabel('Validation accuracy (%)')
    ax.set_title(f'All variations within noise (error bars: ±{se:.1f} points, 1 s.e.)')
    plt.setp(ax.get_xticklabels(), rotation=12, ha='right')
    fig.tight_layout(); fig.savefig(FIG / 'fig4_controlled_variations.png', dpi=200); plt.close(fig)

# 5) Final GRPO run: training reward, sampled accuracy + greedy validation, zero-variance groups
print('\n[5] Training curves of the final run')
if have(f'{FINAL_RUN}/history.json'):
    h = pd.DataFrame([r for r in json.loads(Path(f'{FINAL_RUN}/history.json').read_text()) if 'reward' in r])
    sm = lambda s: s.rolling(5, min_periods=1).mean()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(h.step, sm(h.reward), color=BLUE); ax[0].set_title('Mean training reward')
    if 'rewards/correct_reward/mean' in h:
        ax[1].plot(h.step, sm(h['rewards/correct_reward/mean']) * 100, color=GREY, label='sampled, train')
    if Path(f'{FINAL_RUN}/val_curve.json').exists():
        v = pd.DataFrame(json.loads(Path(f'{FINAL_RUN}/val_curve.json').read_text()))
        ax[1].plot(v.step, v['all'] * 100, 'o-', color=BLUE, label='greedy, validation')
    ax[1].set_title('Accuracy (%)'); ax[1].legend(frameon=False)
    if 'frac_reward_zero_std' in h:
        ax[2].plot(h.step, sm(h.frac_reward_zero_std), color=GREY); ax[2].set_title('Groups with zero reward variance')
    for a in ax:
        a.set_xlabel('optimizer step'); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / 'fig5_final_training_curves.png', dpi=200); plt.close(fig)

# 6) Greedy validation accuracy during GRPO for the warm-started runs
print('\n[6] Validation accuracy during GRPO after the warm start')
fig, ax = plt.subplots(figsize=(7, 3.6)); drew = False
for (n, d), shade in zip(WARM_RUNS, [0.35, 0.65, 1.0]):
    if have(f'{d}/val_curve.json'):
        v = pd.DataFrame(json.loads(Path(f'{d}/val_curve.json').read_text()))
        ax.plot(v.step, v['all'] * 100, 'o-', color=BLUE, alpha=shade, label=n); drew = True
        best = v.loc[v['all'].idxmax()]; print(f'  {n}: start {v["all"].iloc[0]*100:.1f}%, best {best["all"]*100:.1f}% at step {int(best.step)}')
if drew:
    ax.set_xlabel('GRPO step (0 = SFT warm start)'); ax.set_ylabel('Validation accuracy (%)'); ax.grid(alpha=.3)
    ax.legend(frameon=False); ax.set_title('GRPO peaks early after the warm start')
    fig.tight_layout(); fig.savefig(FIG / 'fig6_grpo_after_warm_start.png', dpi=200)
plt.close(fig)

print('\nSaved:', ', '.join(sorted(p.name for p in FIG.glob('fig*.png'))))
