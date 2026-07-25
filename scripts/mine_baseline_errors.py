#!/usr/bin/env python3
"""Mine BFCL baseline score files for error-type taxonomy.

Reads score JSONL produced by `bfcl evaluate` (first line = summary, rest = per-example).

Usage:
  python training/scripts/mine_baseline_errors.py \
    --score-dir /workspace/gorilla/berkeley-function-call-leaderboard/score_baseline \
    --out training/data/baseline_error_report.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_score_file(path: Path) -> tuple[dict | None, list[dict]]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return None, []
    summary = None
    rows: list[dict] = []
    try:
        first = json.loads(lines[0])
        if "accuracy" in first or "correct_count" in first:
            summary = first
            rest = lines[1:]
        else:
            rest = lines
    except json.JSONDecodeError:
        rest = lines
    for ln in rest:
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-dir",
        type=Path,
        default=Path(
            "/workspace/gorilla/berkeley-function-call-leaderboard/score_baseline"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/nikhil/gorilla/training/data/baseline_error_report.json"),
    )
    parser.add_argument("--max-examples-per-type", type=int, default=5)
    args = parser.parse_args()

    by_type: Counter[str] = Counter()
    by_cat_type: Counter[str] = Counter()
    samples: dict[str, list[dict]] = defaultdict(list)
    n_fail = 0
    n_ok = 0

    for path in sorted(args.score_dir.rglob("*_score.json")):
        _summary, rows = load_score_file(path)
        for row in rows:
            if row.get("valid") is True:
                n_ok += 1
                continue
            if "error_type" not in row and "error" not in row:
                continue
            n_fail += 1
            et = row.get("error_type") or "unknown"
            cat = row.get("test_category") or path.stem
            by_type[et] += 1
            by_cat_type[f"{cat}::{et}"] += 1
            if len(samples[et]) < args.max_examples_per_type:
                samples[et].append(
                    {
                        "id": row.get("id"),
                        "test_category": cat,
                        "error": row.get("error"),
                        "error_type": et,
                        "prompt_user": (
                            ((row.get("prompt") or {}).get("question") or [[[{}]]])[0][
                                0
                            ].get("content")
                            if isinstance((row.get("prompt") or {}).get("question"), list)
                            else None
                        ),
                    }
                )

    report = {
        "score_dir": str(args.score_dir),
        "n_correct_rows": n_ok,
        "n_fail_rows": n_fail,
        "error_type_counts": dict(by_type.most_common()),
        "category_error_counts": dict(by_cat_type.most_common(50)),
        "training_priorities": [
            {
                "error_type": "simple_function_checker:wrong_func_name",
                "skill": "multiple / tool selection",
                "count": by_type.get("simple_function_checker:wrong_func_name", 0),
            },
            {
                "error_type": "multiple_function_checker:wrong_count",
                "skill": "parallel count / multi-call",
                "count": by_type.get("multiple_function_checker:wrong_count", 0),
            },
            {
                "error_type": "parallel_function_checker_no_order:wrong_count",
                "skill": "parallel count",
                "count": by_type.get(
                    "parallel_function_checker_no_order:wrong_count", 0
                ),
            },
            {
                "error_type": "simple_function_checker:missing_required",
                "skill": "required args",
                "count": by_type.get("simple_function_checker:missing_required", 0),
            },
            {
                "error_type": "simple_function_checker:unexpected_param",
                "skill": "optional_discipline / no invented args",
                "count": by_type.get("simple_function_checker:unexpected_param", 0),
            },
            {
                "error_type": "type_error:simple",
                "skill": "type fidelity (number vs string)",
                "count": by_type.get("type_error:simple", 0),
            },
            {
                "error_type": "value_error:string",
                "skill": "exact value copy from user text",
                "count": by_type.get("value_error:string", 0),
            },
        ],
        "samples": {k: samples[k] for k in list(dict(by_type.most_common()).keys())[:15]},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_fail_rows", "error_type_counts")}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
