# BFCL Fine-Tuning Experiments

Portfolio archive of experiments aimed at improving [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) scores with supervised fine-tuning (SFT) and LoRA.

**Start here if you are not technical:** read [START_HERE.md](START_HERE.md).  
**Numbers at a glance:** [results/summary/all_runs_summary.csv](results/summary/all_runs_summary.csv).  
**Full run log:** [EXPERIMENTS.md](EXPERIMENTS.md).

---

## What this project is about

Language models can call tools/APIs (function calling). BFCL measures how accurately a model chooses the right function and arguments. This repo documents a series of fine-tuning attempts on a GPU pod (RunPod), including what worked, what failed, and the raw score files.

## Headline findings (plain English)

1. **Tiny specialized model (FunctionGemma 270M):** several LoRA recipes left scores essentially unchanged; full fine-tuning on mismatched data **hurt** the model badly.
2. **Stronger open model (Qwen3-4B):** already good at single-turn calls (~73% live). Multi-turn was the weak spot.
3. **Biggest multi-turn win was context length, not training:** raising context from 8k → 32k improved `multi_turn_base` from **15.5% → 24.0%**. Synthetic multi-turn LoRA then scored **22.0%** (slight regression vs the 32k baseline).
4. A checker-filtered follow-up train (C2) was started but **not fully evaluated** before this archive; adapter weights were not recoverable from the pod volume.

## Repository layout

```
START_HERE.md          # non-technical overview
README.md              # this file
EXPERIMENTS.md         # detailed experiment log (technical)
requirements.txt       # Python packages used for training scripts
scripts/               # data generation + training scripts
data/
  samples/             # first few rows of each training JSONL (examples)
  meta/                # dataset metadata + baseline error report
results/
  summary/             # one-row-per-run CSV + copied BFCL summary CSVs
  raw/                 # full BFCL score dumps pulled from RunPod
  logs/                # training / eval logs from the pod
docs/
  REPRODUCE.md         # how a technical person would re-run work
```

## Models tried

| Track | Model | Status |
|---|---|---|
| A | `google/functiongemma-270m-it` (FC) | Archived — CE SFT plateau / full FT collapse |
| B | `meta-llama/Llama-3.2-3B-Instruct` | Blocked (Meta gated weights) |
| C | `Qwen/Qwen3-4B-Instruct-2507` (Prompt) | Main showcase — multi-turn focus |

## Results snapshot

### FunctionGemma-270m (single-turn categories)

| Run | Live overall | Notes |
|---|---:|---|
| Baseline | 25.76% | Starting point |
| LoRA skill / failmode | ~25.8% | Effectively flat |
| Full FT (OpenFunctions) | 9.77% | Large regression |

### Qwen3-4B

| Run | Metric | Score |
|---|---|---:|
| Single-turn baseline | Live overall | **73.06%** |
| Multi-turn @ 8k ctx | `multi_turn_base` | 15.50% |
| Multi-turn @ 32k ctx | `multi_turn_base` | **24.00%** |
| Multi-turn LoRA (merged) @ 32k | `multi_turn_base` | 22.00% |

Raw BFCL CSVs and per-example score JSONs live under `results/raw/score_*`.

## Artifacts (weights + full JSONLs)

Stored under [`artifacts/`](artifacts/) via **Git LFS** (see [`artifacts/README.md`](artifacts/README.md)):

- Final LoRA adapters (FunctionGemma skill/failmode, Qwen C1 + C2)
- FunctionGemma full-FT checkpoint (cautionary — BFCL regression)
- Full training JSONLs (skill, failmode, Qwen multi-turn, etc.)

Base models are **not** included — download from Hugging Face. Clone with `git lfs install` first.

## What is *not* in this repo

- Base model weights (FunctionGemma / Qwen from Hub)
- Intermediate `checkpoint-*` folders and optimizer states
- SSH keys, API tokens, or RunPod credentials

## Related upstream

Training and eval relied on the [Gorilla / BFCL](https://github.com/ShishirPatil/gorilla) toolchain (`berkeley-function-call-leaderboard`) plus Hugging Face models and vLLM for serving.
