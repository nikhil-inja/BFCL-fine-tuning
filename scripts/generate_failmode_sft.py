#!/usr/bin/env python3
"""Generate fail-mode-targeted FunctionGemma SFT data.

Weighted toward error types seen in baseline BFCL scores (see mine_baseline_errors.py):
  - tool selection (wrong_func_name)
  - multi-call / parallel counts
  - required args present
  - no invented optional args
  - type fidelity (number vs string)
  - exact value copy from the user text

Prompts/tools are synthetic (not BFCL test items).

Usage:
  python training/scripts/generate_failmode_sft.py \
    --out training/data/functiongemma_bfcl_failmode_sft.jsonl \
    --n 3000 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

# Reuse skill generator primitives.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_bfcl_skill_sft import (  # noqa: E402
    Example,
    format_function_call_content,
    gen_multiple,
    gen_optional_discipline,
    gen_parallel,
    gen_parallel_multiple,
    gen_simple,
    to_sft_row,
    tool_bank,
    validate_row,
)


def gen_type_fidelity(rng: random.Random, bank: list[dict]) -> Example:
    """User states a number; gold must use a JSON number, not a string."""
    # Prefer tools with a number/integer required field.
    candidates = []
    for t in bank:
        props = t["fn"]["parameters"]["properties"]
        req = t["fn"]["parameters"]["required"]
        for k in req:
            if props.get(k, {}).get("type") in ("number", "integer"):
                candidates.append((t, k, props[k]["type"]))
                break
    if not candidates:
        return gen_simple(rng, bank, with_optional=False)
    tool, key, typ = rng.choice(candidates)
    sample = tool["samples"]()
    # Force numeric sample
    if typ == "integer":
        sample[key] = int(sample[key]) if not isinstance(sample[key], bool) else 3
    else:
        sample[key] = float(sample[key]) if not isinstance(sample[key], bool) else 3.5
    # Phrase that tempts stringification
    ask = (
        f"Call {tool['fn']['name']} with {key} set to '{sample[key]}' "
        f"(use a real {typ}, not a quoted string)."
    )
    # Fill other required from sample
    req = tool["fn"]["parameters"]["required"]
    args = {k: sample[k] for k in req}
    return Example(
        category="type_fidelity",
        question=ask,
        functions=[tool["fn"]],
        calls=[(tool["fn"]["name"], args)],
    )


def gen_exact_value_copy(rng: random.Random, bank: list[dict]) -> Example:
    """User gives an exact string/code; gold must copy it verbatim."""
    candidates = [
        t
        for t in bank
        if any(
            t["fn"]["parameters"]["properties"][k].get("type") == "string"
            for k in t["fn"]["parameters"]["required"]
            if k in t["fn"]["parameters"]["properties"]
        )
    ]
    tool = rng.choice(candidates or bank)
    sample = tool["samples"]()
    req = tool["fn"]["parameters"]["required"]
    str_keys = [
        k
        for k in req
        if tool["fn"]["parameters"]["properties"].get(k, {}).get("type") == "string"
    ]
    if not str_keys:
        return gen_simple(rng, bank, with_optional=False)
    focus = str_keys[0]
    # Make a slightly unusual exact token to copy
    exact = sample[focus]
    if isinstance(exact, str) and " " not in exact:
        exact = exact + rng.choice(["_v2", "-prod", "/main"])
        sample[focus] = exact
    ask = (
        f"Use {tool['fn']['name']} and set {focus} exactly to `{exact}` "
        f"(copy that value character-for-character)."
    )
    args = {k: sample[k] for k in req}
    return Example(
        category="exact_value_copy",
        question=ask,
        functions=[tool["fn"]],
        calls=[(tool["fn"]["name"], args)],
    )


def gen_required_args(rng: random.Random, bank: list[dict]) -> Example:
    """All required fields stated clearly; gold must include every required key."""
    tool = rng.choice(bank)
    sample = tool["samples"]()
    req = tool["fn"]["parameters"]["required"]
    parts = [f"{k}={sample[k]!r}" for k in req]
    ask = (
        f"Please call {tool['fn']['name']} with these required arguments: "
        + ", ".join(parts)
        + ". Do not add other parameters."
    )
    args = {k: sample[k] for k in req}
    return Example(
        category="required_args",
        question=ask,
        functions=[tool["fn"]],
        calls=[(tool["fn"]["name"], args)],
    )


def gen_close_distractor_multiple(rng: random.Random, bank: list[dict]) -> Example:
    """Multiple tools with similar names/domains — forces careful selection."""
    # Group by prefix
    by_pref: dict[str, list] = {}
    for t in bank:
        pref = t["fn"]["name"].split(".")[0]
        by_pref.setdefault(pref, []).append(t)
    # Prefer groups with 2+ ; else fall back
    groups = [g for g in by_pref.values() if len(g) >= 2]
    if groups:
        group = rng.choice(groups)
        target = rng.choice(group)
        others = [t for t in group if t["fn"]["name"] != target["fn"]["name"]]
        # add more distractors from bank
        extra = [t for t in bank if t["fn"]["name"] != target["fn"]["name"] and t not in others]
        chosen = [target] + others + rng.sample(extra, min(2, len(extra)))
    else:
        return gen_multiple(rng, bank)
    rng.shuffle(chosen)
    sample = target["samples"]()
    req = target["fn"]["parameters"]["required"]
    args = {k: sample[k] for k in req}
    ask = target["ask"](sample) + f" (Use only {target['fn']['name']}.)"
    return Example(
        category="tool_selection",
        question=ask,
        functions=[t["fn"] for t in chosen],
        calls=[(target["fn"]["name"], args)],
    )


GENERATORS = {
    "tool_selection": gen_close_distractor_multiple,
    "parallel_count": gen_parallel,
    "parallel_multiple_count": gen_parallel_multiple,
    "required_args": gen_required_args,
    "optional_discipline": gen_optional_discipline,
    "type_fidelity": gen_type_fidelity,
    "exact_value_copy": gen_exact_value_copy,
    "multiple": gen_multiple,
    "simple": lambda rng, bank: gen_simple(rng, bank, with_optional=False),
}


DEFAULT_MIX = {
    # Mapped to baseline priorities
    "tool_selection": 0.18,
    "multiple": 0.10,
    "parallel_count": 0.16,
    "parallel_multiple_count": 0.12,
    "required_args": 0.12,
    "optional_discipline": 0.14,
    "type_fidelity": 0.08,
    "exact_value_copy": 0.10,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/home/nikhil/gorilla/training/data/functiongemma_bfcl_failmode_sft.jsonl"
        ),
    )
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bank = tool_bank(rng)

    mix = DEFAULT_MIX
    total_w = sum(mix.values())
    mix = {k: v / total_w for k, v in mix.items()}
    target_counts = {k: int(round(args.n * w)) for k, w in mix.items()}
    while sum(target_counts.values()) < args.n:
        target_counts[max(mix, key=mix.get)] += 1
    while sum(target_counts.values()) > args.n:
        k = max(target_counts, key=target_counts.get)
        target_counts[k] -= 1

    rows = []
    idx = 0
    for category, need in target_counts.items():
        gen = GENERATORS[category]
        for _ in range(need):
            ex = gen(rng, bank)
            # normalize category label on example
            if category in ("parallel_count", "parallel_multiple_count"):
                ex.category = category
            elif category == "tool_selection":
                ex.category = "tool_selection"
            row = to_sft_row(ex, idx)
            err = validate_row(row)
            if err:
                for _retry in range(8):
                    ex = gen(rng, bank)
                    if category in ("parallel_count", "parallel_multiple_count", "tool_selection"):
                        ex.category = category
                    row = to_sft_row(ex, idx)
                    if validate_row(row) is None:
                        break
                else:
                    raise RuntimeError(f"validate failed for {category}: {err}")
            # Soft check: exact_value_copy must contain the backtick value
            if row["category"] == "exact_value_copy":
                user = row["messages"][1]["content"]
                m = re.search(r"`([^`]+)`", user)
                if m and m.group(1) not in row["messages"][2]["content"]:
                    # regenerate once more
                    ex = gen(rng, bank)
                    row = to_sft_row(ex, idx)
            rows.append(row)
            idx += 1

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    meta = {
        "n": len(rows),
        "seed": args.seed,
        "mix": mix,
        "counts": counts,
        "based_on_baseline_error_priorities": True,
        "out": str(args.out),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
