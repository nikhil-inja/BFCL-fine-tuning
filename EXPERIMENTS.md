# BFCL fine-tuning experiments

## Track C — Qwen3-4B-Instruct-2507 multi-turn (active showcase)

**Model:** `Qwen/Qwen3-4B-Instruct-2507` (Prompt)  
**Local weights:** `/workspace/checkpoints/Qwen3-4B-Instruct-2507`  
**Format:** BFCL python prompting `[func(arg=value), ...]` + `tool` role for execution results  
**Why:** Single-turn already strong (~73–94% on reported cats); multi-turn has headroom.

### Single-turn baseline (reference)

| Split | Score |
|---|---|
| Live overall | 73.06% (`live_simple` 78.29%, `live_multiple` 74.55%) |
| Non-live cats | `simple_python` 93.75%, `multiple` 91%, `parallel` 87.5%, `parallel_multiple` 89.5% |
| Result / score | `result_qwen3_4b_baseline` / `score_qwen3_4b_baseline` |

### Multi-turn baselines (`multi_turn_base` only)

| Run | Ctx | Acc | Correct | Notes |
|---|---|---:|---:|---|
| Baseline 8k | 8192 | **15.50%** | 31/200 | 78× `inference_error` (context overflow) |
| Baseline 32k | 32768 | **24.00%** | 48/200 | Fair baseline; overflow gone |
| Score dirs | | | | `score_qwen3_4b_mt_baseline` / `score_qwen3_4b_mt_baseline_32k` |

### Run C1 — LoRA SFT on synthetic multi-turn

| Field | Value |
|---|---|
| Method | PEFT LoRA via `train_llama32_sft.py` (completion-only), then **merged** for eval |
| Data | `training/data/qwen3_multiturn_sft.jsonl` (~3.1k assistant-turn rows from 1200 synthetic dialogs) |
| Generator | `generate_multiturn_sft.py` (FS / Message / Math APIs; not BFCL test prompts) |
| LR | `1e-4`, 1 epoch, batch 1, grad accum 16, max length 4096 |
| Output | adapter `qwen3-4b-mt-lora` → merged `Qwen3-4B-Instruct-2507-mt-lora-merged` |
| Eval | `score_qwen3_4b_mt_lora` @ 32k |

| Compare @ 32k | Acc | Δ vs 32k baseline |
|---|---:|---:|
| Baseline 32k | 24.00% | — |
| LoRA merged | **22.00%** (44/200) | **−2.0 pp** |

**Takeaway:** Context 8k→32k was the real win (+8.5 pp). Synthetic multi-turn SFT did not lift `multi_turn_base`; slight regression. Fail mass shifted toward `force_terminated` / execution mismatch rather than empty turns.

### Run C2 — Checker-filtered synthetic multi-turn (active)

| Field | Value |
|---|---|
| Method | Same LoRA recipe; data must pass `multi_turn_checker` self-check |
| Data gen | `generate_multiturn_checked_sft.py` — new FS / Message / Vehicle scenarios + gold calls validated by BFCL executor/checker, then executed for real tool results |
| Contamination | No BFCL test `question` / `ground_truth` in train |
| Target fails | state mismatch (FS, Vehicle, …), execution mismatch |
| Output | `qwen3_multiturn_checked_sft.jsonl` → `qwen3-4b-mt-checked-lora` |

### C2 status (archive note)

Training for `qwen3-4b-mt-checked-lora` was started on RunPod (checkpoints 24/32/33 directory shells present; train log archived under `results/logs/`). **Post-train BFCL eval was not completed** before shutdown prep. Adapter weights were **not recoverable** from the volume (checkpoint trees empty / no `adapter_model.safetensors`). Regenerate data with `scripts/generate_multiturn_checked_sft.py` and retrain to continue this line.


---

## Track B — Llama-3.2-3B-Instruct (blocked on Meta gate)

**Model:** `meta-llama/Llama-3.2-3B-Instruct`  
**BFCL ID:** `meta-llama/Llama-3.2-3B-Instruct-FC`  
**Data / scripts:** `llama32_*`, `build_llama32_sft_data.py`, `train_llama32_sft.py`

> Meta weights gated; switched active work to Track C (Qwen).

---

# Track A — FunctionGemma-270m (archived / flat results)

Running log of training / eval attempts. Goal: improve BFCL single-turn AST over the base `google/functiongemma-270m-it` checkpoint without contaminating the reported test categories.

**Eval categories (fixed):** `simple_python`, `multiple`, `parallel`, `parallel_multiple`, `live_simple`, `live_multiple`  
**BFCL model ID:** `google/functiongemma-270m-it-FC`  
**Base weights:** `/workspace/checkpoints/functiongemma-270m-it` (patch `sliding_window_pattern: 6` for vLLM 0.8.5)

---

## Baseline (no training)

| Field | Value |
|---|---|
| Date | ~2026-07-21 |
| Method | Base model only |
| Result dirs | `result_baseline` / `score_baseline` |

| Split | Overall | simple_python | multiple | parallel | parallel_multiple | live_simple | live_multiple |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-live | 37.12% | 63.00% | 60.50% | 36.50% | 30.50% | — | — |
| Live | 25.76% | — | — | — | — | 32.56% | 25.07% |

Notes: Fresh pod / BFCL+vLLM setup; keep `transformers>=4.51,<5`. Re-pin `protobuf>=5,<8` after vLLM so wandb stays importable.

---

## Run 1 — LoRA SFT on cleaned OpenFunctions

| Field | Value |
|---|---|
| Date | ~2026-07-21 |
| Method | PEFT LoRA (`r=16`, `alpha=32`) via TRL `SFTTrainer` |
| Data | `training/data/functiongemma_sft.jsonl` (5704 rows from OpenFunctions v1, schema-filtered) |
| LR | default LoRA `2e-4` |
| Schedule | 1 epoch, batch 1, grad accum 16, max length 2048 |
| Output | `functiongemma-sft-lora` (adapter) |
| Eval | base + `--enable-lora` |

**Result:** ~null transfer vs baseline (live ≈ +0.08% in earlier notes). Train CE looked good; BFCL flat.

**Takeaway:** OpenFunctions is heavily `aws.*` / `gcloud.*` / `requests.*` — OOD vs BFCL. LoRA preserves base behavior but does not lift AST.

---

## Run 2 — Full fine-tune on cleaned OpenFunctions

| Field | Value |
|---|---|
| Date | ~2026-07-22 |
| Method | Full FT (all weights), `--full-finetune` |
| Data | same OpenFunctions SFT JSONL (5704) |
| LR | `2e-5` |
| Schedule | 1 epoch, batch 1, grad accum 16, max length 2048 |
| Output | `functiongemma-sft-full` |
| Result / score dirs | `result_full` / `score_full` |

| Split | Overall | simple_python | multiple | parallel | parallel_multiple | live_simple | live_multiple |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-live | 10.63% | 28.50% | 21.00% | 9.00% | 3.00% | — | — |
| Live | 9.77% | — | — | — | — | 20.93% | 7.41% |

**Failure mode (confirmed from dumps):** still emits `<start_function_call>…` but invents/duplicates args and runs long (latency ~2s → ~23s). Example: baseline `calculate_triangle_area{base:10,height:5}` vs full FT adding hallucinated `unit` and repeating arg blocks.

**Takeaway:** Full FT on this 270M + OOD data overwrites base FC priors. Train loss ≠ BFCL. Do not repeat full FT on OpenFunctions.

Also: saved `config.json` collapsed `eos_token_id` from `[1, 50]` to `1` (likely secondary; gen_config still had multiple stops).

---

## Run 3 — LoRA SFT on synthetic BFCL-skill data

| Field | Value |
|---|---|
| Date | 2026-07-22 |
| Method | PEFT LoRA (`r=16`) |
| Data | `training/data/functiongemma_bfcl_skill_sft.jsonl` (2400 rows) from `training/scripts/generate_bfcl_skill_sft.py` |
| Mix | simple / multiple / parallel / parallel_multiple / optional_discipline (non-BFCL prompts/tools) |
| LR | `1e-4` |
| Schedule | 1 epoch, batch 1, grad accum 16, max length 2048 |
| Output | `functiongemma-sft-lora-skill` |
| Result / score dirs | `result_lora_skill` / `score_lora_skill` |

| Split | Overall | simple_python | multiple | parallel | parallel_multiple | live_simple | live_multiple |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-live | 37.15% | 63.25% | 60.00% | 36.00% | 31.50% | — | — |
| Live | 25.76% | — | — | — | — | 32.17% | 25.17% |

**Δ vs baseline:** noise only (≈0 overall). No regression (unlike Run 2).

**Takeaway:** Safer than full FT, but generic skill-synthetic CE SFT still does not move BFCL AST on this model. Bottleneck is likely objective / targeting (need fail-mode data or checker RL), not only “OpenFunctions bad under LoRA.”

---

## Training script notes

- Script: `training/scripts/train_functiongemma_sft.py`
- Default = LoRA; `--full-finetune` = update all weights
- Currently formats full chat to `text` and trains full-sequence NLL (`loss_type="nll"`). **Not yet** completion-only / assistant-only masking (FunctionGemma chat template lacks `{% generation %}` markers).
- Pod lesson: durable artifacts under `/workspace`; reinstall pip env each new pod. After BFCL/vLLM install, re-pin `transformers<5`, `protobuf>=5`, `wandb`, `soundfile`.

---

## Run 4 prep — completion-only + fail-mode data + decode constraints (2026-07-22)

Implemented (not yet BFCL-scored as of this note):

1. **Completion-only loss** in `train_functiongemma_sft.py` (default). Prompt/tools masked; loss on assistant call string only. Legacy: `--full-sequence-loss`.
2. **Fail-mode data**
   - Mine: `training/scripts/mine_baseline_errors.py` → `training/data/baseline_error_report.json`
   - Top baseline fails: `value_error:string` (412), multi/parallel wrong counts (~264+105), wrong tool name (118), missing_required (39), unexpected_param (17), …
   - Generate: `training/scripts/generate_failmode_sft.py` → `training/data/functiongemma_bfcl_failmode_sft.jsonl` (3000 rows; tool selection / parallel counts / required / optional discipline / type / exact copy)
3. **Decode constraints** for live gen: `training/scripts/live_generate.py` (`max_new_tokens=128`, stop on `<end_function_call>` / `<end_of_turn>`, trim after last call end)

**Train:** LoRA r=16, completion-only, lr `1e-4`, 1 epoch → `functiongemma-sft-lora-failmode`  
**Eval dirs:** `result_lora_failmode` / `score_lora_failmode`

| Split | Overall | simple_python | multiple | parallel | parallel_multiple | live_simple | live_multiple |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-live | 36.73% | 62.75% | 59.00% | 36.50% | 30.50% | — | — |
| Live | 25.83% | — | — | — | — | 32.95% | 25.07% |

**Δ vs baseline:** ~noise (live +0.07, non-live −0.39). Still effectively flat.

**Takeaway:** Completion-only + fail-mode-targeted synthetic CE SFT also does not move BFCL AST on this 270M model. Stronger signal that next step should be checker-based preference/RL (or much closer fail clones), not another CE LoRA variant.

---

## Hypotheses still open

1. **RL / preference with AST checker** is now the primary path past CE plateau.
2. Closer fail clones (schema/value patterns nearer BFCL, still non-test prompts) may help more than generic fail-mode mix.
3. Full FT at `5e-6`–`1e-5` remains high-risk secondary probe only.

---

## Do / don’t

| Do | Don’t |
|---|---|
| LoRA for adaptation experiments | Full FT on OpenFunctions again |
| Separate `result_*` / `score_*` per run | Train on BFCL categories you report |
| Log every run in this file | Trust train CE / wandb alone |
| Push adapters/datasets to HF Hub for durability | Commit large `.safetensors` into git without LFS |

---

## Changelog template (copy for new runs)

```md
## Run N — <short title>

| Field | Value |
|---|---|
| Date | |
| Method | LoRA / full FT / RL / … |
| Data | path + n rows + how built |
| LR / schedule | |
| Output | checkpoint path |
| Result / score dirs | |

| Split | Overall | … |
|---|---:|---:|
| Non-live | | |
| Live | | |

**Δ vs baseline:**
**What we learned:**
```
