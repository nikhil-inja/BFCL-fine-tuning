# Reproducing / continuing the work

This is a **technical** companion to `START_HERE.md`. The original runs used a RunPod L4 (24GB) with durable storage under `/workspace` and the Gorilla BFCL tree checked out beside a `training/` folder.

## Prerequisites

- NVIDIA GPU with enough VRAM for the chosen model (Qwen3-4B LoRA fit on 24GB L4 in our runs)
- Python 3.10+ recommended
- Hugging Face access for model downloads
- Clone of [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla) for BFCL eval (`berkeley-function-call-leaderboard`)
- Install training deps: `pip install -r requirements.txt` (plus `torch` matching your CUDA)

BFCL eval historically needed a pinned stack around vLLM / `transformers>=4.51,<5` / `protobuf>=5,<8`. Re-pin after installing BFCL if imports break.

## Scripts in this repo

| Script | Role |
|---|---|
| `train_functiongemma_sft.py` | LoRA / full SFT for FunctionGemma (completion-only by default) |
| `train_llama32_sft.py` | Shared LoRA SFT trainer also used for Qwen multi-turn |
| `generate_bfcl_skill_sft.py` | Synthetic single-turn skill mix (non-test prompts) |
| `generate_failmode_sft.py` | Fail-mode targeted synthetic rows |
| `mine_baseline_errors.py` | Summarize baseline fail modes → `data/meta/baseline_error_report.json` |
| `generate_multiturn_sft.py` | Synthetic multi-turn trajectories (C1) |
| `generate_multiturn_checked_sft.py` | Checker-filtered multi-turn trajectories (C2) |
| `build_llama32_sft_data.py` | Llama/xLAM data build (Track B; gated) |
| `live_generate.py` | Constrained decode helper for live probing |
| `split_openfunctions_for_sft_rl.py` | OpenFunctions SFT/RL split helper |

## Data

- `data/samples/*.sample.jsonl` — first few rows only (safe for git)
- `data/meta/*.meta.json` — counts / mix metadata from generators
- Full JSONLs were tens of MB; regenerate with the scripts above rather than committing binaries

## Evaluation notes that bit us

1. **Separate `result_*` / `score_*` directories per run** so baselines are not overwritten.
2. For LoRA + BFCL/vLLM, **`--lora-modules` can silently not apply** if the client requests the base model name. Prefer **merging adapters** into a standalone checkpoint before eval (as done for Qwen C1).
3. Multi-turn needs enough **max model length** (we used 32k for the fair Qwen baseline).
4. Do **not** train on BFCL test `question` / `ground_truth` for categories you report.

## Suggested next experiments

1. Finish C2: regenerate checker-filtered data → LoRA → merge → eval `multi_turn_base` @ 32k.
2. Move past CE SFT: preference / RL using BFCL checker signal.
3. Keep FunctionGemma as a cautionary archived track unless trying RL, not more CE LoRA variants.
