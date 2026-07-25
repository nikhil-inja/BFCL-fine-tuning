# Results

- **`summary/all_runs_summary.csv`** — one row per scored experiment (start here).
- **`summary/score_*/`** — BFCL’s own `data_*.csv` tables copied for each run.
- **`raw/score_*/`** — full dumps from the RunPod BFCL tree, including per-example `*_score.json` files.
- **`logs/`** — train/eval logs recovered from the pod.

Note: BFCL “Overall Acc” mixes many categories. For this project’s claims, prefer the **live** columns for FunctionGemma/Qwen single-turn and **`multi_turn_base`** for Qwen multi-turn runs.
