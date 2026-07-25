# Artifacts (Git LFS)

Trained adapters / full-FT weights and full training JSONLs pulled from RunPod.

| Path | What it is |
|---|---|
| `adapters/qwen3-4b-mt-lora/` | Qwen3-4B multi-turn LoRA (C1) — final adapter |
| `adapters/qwen3-4b-mt-checked-lora/` | Qwen3-4B checker-filtered multi-turn LoRA (C2) — final adapter; **BFCL eval not completed** |
| `adapters/functiongemma-sft-lora-skill/` | FunctionGemma LoRA on skill-synthetic data |
| `adapters/functiongemma-sft-lora-failmode/` | FunctionGemma LoRA on fail-mode data |
| `adapters/functiongemma-sft-full/` | FunctionGemma **full FT** (regressed on BFCL — cautionary) |
| `data/*.jsonl` | Full SFT JSONLs used for the runs above |

Base Hugging Face models are **not** included (re-download from Hub). Intermediate `checkpoint-*` / optimizer states are omitted.

Clone with LFS:

```bash
git lfs install
git clone https://github.com/nikhil-inja/BFCL-fine-tuning.git
```
