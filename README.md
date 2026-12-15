# Teaching a 0.5B Model to Multiply: SFT Warm Starts and GRPO for Integer Arithmetic

NYU CS-GY 6953 Deep Learning, Fall 2026: Project 2
Ananya Bhatnagar (ab13093)

We adapt **Qwen2.5-0.5B-Instruct** to integer arithmetic with a **955,392-parameter LoRA adapter** (under the
1,000,000 cap), trained with a supervised (SFT) warm start followed by **GRPO**. With one greedy completion per
question, the final adapter reaches **99.3% validation accuracy**. The frozen model scores 46.3% and the supplied
GRPO baseline 47.3%.

| Model | Trainable params | Validation (all) | Easy | Medium | Hard | Kaggle public |
|---|---|---|---|---|---|---|
| Frozen Qwen2.5-0.5B-Instruct | 0 | 46.3% | 95% | 41% | 3% | |
| Supplied GRPO baseline (q, v rank 8, 150 steps) | 540,672 | 47.3% | 96% | 44% | 2% | |
| GRPO only, our settings (prompt v1) | 955,392 | 54.3% | 100% | 58% | 5% | 0.561 |
| SFT warm start + GRPO (prompt v2) | 955,392 | 96.3% | 100% | 100% | 89% | 0.939 |
| **Complete-procedure SFT + GRPO (prompt v5, final)** | **955,392** | **99.3%** | **100%** | **100%** | **98%** | *see Kaggle* |

The full write-up, with all experiments, figures and analysis, is in [`report.pdf`](report.pdf).

## Key idea

After GRPO, almost every remaining error was a **two-digit × two-digit product the model recalled in one step**
(63 × 73 = 4529 instead of 4599). GRPO can only reinforce behaviour the model already samples, and the model
almost never wrote out a multiplication procedure, so rewards and prompts alone could not fix this. What worked was an
**SFT warm start on complete, step-by-step answers that the model itself generated**. These were collected line by
line and kept only when the final answer matched the training label:

```
63 * 7 = 441
63 * 70 = 4410
63 * 3 = 189
4410 + 189 = 4599
4599 - 10 = 4589
4589 - 6 = 4583
FINAL: 4583
```

A short GRPO stage on top added the last ~1 point.

## Repository layout

```
.
├── README.md
├── report.pdf                  # final report (≤ 8 pages)
├── requirements.txt            # pinned versions from the starter kit
├── reward.py                   # course answer parser + starter reward (unchanged)
├── baseline.py                 # supplied starter GRPO script (unchanged)
├── prompts.py                  # fixed prompt templates v1–v5
├── mp2.py                      # our pipeline: count / predict / sample / sft / train
├── make_figures.py             # report figures from saved results
├── project2.ipynb              # executed notebook: baselines, runs, tables, plots
├── train.csv  validation.csv  test.csv
├── runs/
│   ├── grpo_full3_fix/
│   │   ├── best_adapter/       # FINAL adapter (+ mp2_config.json: prompt template, preset)
│   │   ├── stats.json          # params, GPU, time, peak memory, best checkpoint
│   │   ├── history.json        # TRL training logs (reward, KL, zero-variance groups)
│   │   └── val_curve.json      # greedy validation accuracy during training
│   ├── sft_full3/adapter/      # SFT-only warm start (reported separately)
│   └── ...                     # earlier runs and controlled variations
├── results/                    # validation predictions (*.csv) and full answers (*.jsonl)
├── figures/                    # fig1–fig6 used in the report
└── submission.csv              # Kaggle submission from the final adapter
```

## Setup

Tested on Windows with an NVIDIA RTX 5080 (16 GB). Blackwell GPUs need a CUDA 12.8 PyTorch build.

```bash
conda create -n mp2 python=3.11 -y
conda activate mp2
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt matplotlib pandas jupyterlab ipykernel
python reward.py          # parser tests
python mp2.py count       # trainable parameters for every LoRA preset
```

## Reproduce the Kaggle submission (inference only)

```bash
python mp2.py predict --adapter runs/grpo_full3_fix/best_adapter --data validation.csv --output results/final_val.csv
python mp2.py predict --adapter runs/grpo_full3_fix/best_adapter --data test.csv --output submission.csv
```

The prompt template is read from `best_adapter/mp2_config.json`, so inference always uses the template the adapter was
trained with. Inference uses one greedy completion, at most 128 new tokens and the unchanged course parser, with no
tools or Python arithmetic. Re-running inference on saved adapters reproduced our Kaggle scores exactly.

## Retrain the final model

All commands use seed 42 by default. Times are for an RTX 5080.

```bash
# 1) Frozen-model samples (prompt v3), used to filter already-solved questions before GRPO
python mp2.py sample --prompt v3 --k 16 --output runs/samples_base_v3.jsonl

# 2) Warm-start data: 16 answers per training question with prompt v5. For two-digit products the answer is
#    built line by line (line starts copied from the question's digits or the model's own earlier results;
#    the model computes every number). Only answers matching the train.csv label are kept.
python mp2.py sample --prompt v5 --guide-full --split-sub --digit-first --k 16 --output runs/samples_full_v5.jsonl

# 3) SFT warm start: up to 3 complete procedure answers per two-digit product question, 3 epochs
python mp2.py sft --samples runs/samples_full_v5.jsonl --prompt v5 --pick full3 --per-question 3 \
    --epochs 3 --output runs/sft_full3

# 4) GRPO from the warm start: complete-procedure reward, gentle LR, strong KL, best checkpoint by validation
python mp2.py train --init-adapter runs/sft_full3/adapter --filter-samples runs/samples_base_v3.jsonl \
    --max-prompt 512 --reward split_full3 --lr 1e-5 --beta 0.1 --steps 150 --eval-every 25 \
    --output runs/grpo_full3_fix
```

Retraining gives close but not bit-identical numbers, because GPU sampling during GRPO is not deterministic. The
released adapter is the one behind the reported scores.

**Note:** `--max-prompt` must be at least the longest prompt (the v5 template is over 256 tokens). TRL truncates prompts
from the start, which removes the question. Training now stops with an error if a prompt would be cut. Two earlier
runs (v4 and the first v5 run) trained GRPO on truncated prompts; see Section 4.2 of the report.

## Other experiments

<details>
<summary>Commands for the baselines, the v1/v2 runs and the controlled variations</summary>

```bash
# Frozen model and supplied baseline
python mp2.py predict --prompt v1 --output results/base_v1_val.csv
python baseline.py train --steps 150 --output runs/starter
python baseline.py predict --adapter runs/starter/adapter --data validation.csv --output results/starter_val.csv

# GRPO only, prompt v1 (600 steps)
python mp2.py sample --prompt v1 --k 8 --output runs/samples_base_v1.jsonl
python mp2.py train --prompt v1 --filter-samples runs/samples_base_v1.jsonl --steps 600 --output runs/grpo_main

# Controlled variations (300 steps each, one change from the reference)
python mp2.py train --prompt v1 --filter-samples runs/samples_base_v1.jsonl --steps 300 --output runs/abl_ref
python mp2.py train --prompt v1 --filter-samples runs/samples_base_v1.jsonl --steps 300 --reward starter --output runs/abl_starter_reward
python mp2.py train --prompt v1 --filter-samples runs/samples_base_v1.jsonl --steps 300 --group 4 --output runs/abl_group4
python mp2.py train --prompt v1 --filter-samples runs/samples_base_v1.jsonl --steps 300 --preset qv8 --output runs/abl_lora_qv8
python mp2.py train --prompt v1 --steps 300 --output runs/abl_no_filter

# SFT warm start + GRPO, prompt v2 (shortest / longest correct answer)
python mp2.py sample --prompt v2 --k 8 --output runs/samples_base_v2.jsonl
python mp2.py sft --samples runs/samples_base_v2.jsonl --prompt v2 --output runs/sft_v2
python mp2.py train --init-adapter runs/sft_v2/adapter --filter-samples runs/samples_base_v2.jsonl --steps 600 --output runs/sft_grpo_v2
python mp2.py sft --samples runs/samples_base_v2.jsonl --prompt v2 --pick longest --output runs/sft_long
python mp2.py train --init-adapter runs/sft_long/adapter --filter-samples runs/samples_base_v2.jsonl --steps 600 --output runs/sft_grpo_long

# Complete-procedure warm start, prompts v3 and v4
python mp2.py sample --prompt v3 --guide-full --k 8 --output runs/samples_full_v3.jsonl
python mp2.py sft --samples runs/samples_full_v3.jsonl --prompt v3 --pick full --epochs 3 --output runs/sft_full
python mp2.py train --init-adapter runs/sft_full/adapter --filter-samples runs/samples_base_v3.jsonl \
    --reward split_full --lr 1e-5 --beta 0.1 --steps 400 --eval-every 50 --output runs/grpo_fullsft
python mp2.py sample --prompt v4 --guide-full --split-sub --k 8 --output runs/samples_full_v4.jsonl
python mp2.py sft --samples runs/samples_full_v4.jsonl --prompt v4 --pick full2 --epochs 3 --output runs/sft_full2
python mp2.py train --init-adapter runs/sft_full2/adapter --filter-samples runs/samples_base_v3.jsonl \
    --reward split_full2 --lr 1e-5 --beta 0.1 --steps 150 --eval-every 25 --output runs/grpo_full2
```

The v4 GRPO run above was originally trained with a 256-token prompt limit (truncated prompts); with the current default
of 512 it trains on full prompts.

</details>

Report figures are made from the saved results with:

```bash
python make_figures.py runs/grpo_full3_fix
```

## Rule compliance

- **Parameters:** 955,392 trainable LoRA parameters (q, k, v, o at rank 4; gate, up, down at rank 1), asserted to be at
  most 1,000,000 in every run. Base weights are frozen; no other model or adapter is used.
- **Data:** training uses only `train.csv` questions and labels. `validation.csv` is used only for checkpoint and
  setting selection. No generated problems or external data.
- **SFT warm start:** the model's own sampled answers to training questions, kept only when the final answer matched
  the label. For two-digit products, line starts were supplied during collection (copied from the question's digits or
  the model's earlier lines); the model generated every number. GRPO is always run after SFT, and SFT-only results are
  reported separately.
- **Inference:** one greedy completion per question, at most 128 new tokens, a fixed prompt template, and the unchanged
  answer parser. No calculators, Python arithmetic, sampling, reranking or ensembling. During training, Python only
  compares final answers with training labels and checks the text structure of answers.

## Acknowledgements and citations

- Starter code (`baseline.py`, `reward.py`, notebook) provided by the course.
- Libraries: [TRL](https://github.com/huggingface/trl), [PEFT](https://github.com/huggingface/peft),
  [Transformers](https://github.com/huggingface/transformers).
- Methods: LoRA ([Hu et al., 2022](https://arxiv.org/abs/2106.09685)), GRPO
  ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)), rejection-sampling warm start as in STaR
  ([Zelikman et al., 2022](https://arxiv.org/abs/2203.14465)), Qwen2.5
  ([Qwen Team, 2024](https://arxiv.org/abs/2412.15115)).
- **Coding assistance:** the training and inference code (`mp2.py`, `prompts.py`, `make_figures.py`, notebook) was
  written with help from Claude (Anthropic).
