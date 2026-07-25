#!/usr/bin/env python3
"""Build Llama-3.2 SFT data in BFCL python prompting format.

Llama-3.2-*-Instruct-FC is evaluated by BFCL as a *prompting* model:
  - system prompt lists tools as JSON and requires
    [func(arg=value), ...]
  - NOT FunctionGemma call: syntax
  - NOT HuggingFace native tool_calls JSON

Primary: Salesforce/xlam-function-calling-60k subset (or --primary-fallback-skill)
Secondary: fail-mode synthetic (same generators as FunctionGemma failmode)

Usage:
  python training/scripts/build_llama32_sft_data.py \
    --out-dir training/data \
    --primary-n 8000 --secondary-n 3000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

# Local generators
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_bfcl_skill_sft import (  # noqa: E402
    Example,
    gen_multiple,
    gen_optional_discipline,
    gen_parallel,
    gen_parallel_multiple,
    gen_simple,
    tool_bank,
)
from generate_failmode_sft import (  # noqa: E402
    DEFAULT_MIX,
    GENERATORS,
)

# BFCL default system prompt (classic / python / no tool_call tag / json docs).
# Kept inline so this script does not need the full bfcl_eval dependency tree.
_BFCL_SYSTEM_TEMPLATE = """\
You are an expert in composing functions. You are given a question and a set of possible functions. \
Based on the question, you will need to make one or more function/tool calls to achieve the purpose. \
If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.
You should only return the function calls in your response.

If you decide to invoke any of the function(s), you MUST put it in the format of \
[func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]
 You SHOULD NOT include any other text in the response.

At each turn, you should try your best to complete the tasks requested by the user within the current turn. \
Continue to output functions to call until you have fulfilled the user's request to the best of your ability. \
Once you have no more functions to call, the system will consider the current turn complete and proceed to the next turn or task.

Here is a list of functions in json format that you can invoke.
{functions}
"""

XLAM_REPO = "Salesforce/xlam-function-calling-60k"
XLAM_FILE = "xlam_function_calling_60k.json"

TYPE_MAP = {
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "str": "string",
    "string": "string",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}


def format_python_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(format_python_value(v) for v in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(
            f"{repr(k)}: {format_python_value(v)}" for k, v in value.items()
        )
        return "{" + inner + "}"
    return repr(value)


def format_python_calls(calls: list[tuple[str, dict]]) -> str:
    parts = []
    for name, args in calls:
        arg_str = ", ".join(f"{k}={format_python_value(v)}" for k, v in args.items())
        parts.append(f"{name}({arg_str})")
    return "[" + ", ".join(parts) + "]"


def bfcl_system_prompt(functions: list[dict]) -> str:
    return _BFCL_SYSTEM_TEMPLATE.format(
        functions=json.dumps(functions, indent=4)
    )


def to_llama_row(
    *,
    row_id: str,
    category: str,
    question: str,
    functions: list[dict],
    calls: list[tuple[str, dict]],
    source: str,
) -> dict:
    return {
        "id": row_id,
        "category": category,
        "source": source,
        "messages": [
            {"role": "system", "content": bfcl_system_prompt(functions)},
            {"role": "user", "content": question},
            {"role": "assistant", "content": format_python_calls(calls)},
        ],
    }


def xlam_tool_to_bfcl(tool: dict) -> dict:
    """Convert xLAM tool schema → BFCL function doc."""
    raw_params = tool.get("parameters") or {}
    properties: dict[str, dict] = {}
    required: list[str] = []
    for name, meta in raw_params.items():
        if not isinstance(meta, dict):
            continue
        typ = TYPE_MAP.get(str(meta.get("type", "string")).lower(), "string")
        prop: dict[str, Any] = {
            "type": typ,
            "description": meta.get("description") or name,
        }
        if "default" in meta:
            prop["default"] = meta["default"]
        if typ == "array" and "items" not in prop:
            prop["items"] = {"type": "string"}
        properties[name] = prop
        if meta.get("required", False):
            required.append(name)
    return {
        "name": tool["name"],
        "description": tool.get("description") or tool["name"],
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _maybe_json(x: Any) -> Any:
    if isinstance(x, str):
        return json.loads(x)
    return x


def load_xlam_rows(cache_dir: Path | None) -> list[dict]:
    """Load xLAM JSON; requires HF access acceptance + token if gated."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub required to download xLAM. pip install huggingface_hub"
        ) from e

    path = hf_hub_download(
        repo_id=XLAM_REPO,
        filename=XLAM_FILE,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict) and "query" in data:
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Unexpected xLAM JSON type: {type(data)}")
    return data


def convert_xlam_entry(entry: dict, idx: int) -> dict | None:
    try:
        query = entry["query"] if isinstance(entry["query"], str) else str(entry["query"])
        tools = _maybe_json(entry["tools"])
        answers = _maybe_json(entry["answers"])
    except (KeyError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(tools, list) or not isinstance(answers, list) or not answers:
        return None
    functions = [xlam_tool_to_bfcl(t) for t in tools if isinstance(t, dict) and "name" in t]
    if not functions:
        return None
    names = {f["name"] for f in functions}
    calls: list[tuple[str, dict]] = []
    for ans in answers:
        if not isinstance(ans, dict) or "name" not in ans:
            return None
        name = ans["name"]
        if name not in names:
            return None
        args = ans.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict):
            return None
        calls.append((name, args))
    n_calls = len(calls)
    unique = {c[0] for c in calls}
    if n_calls == 1:
        category = "simple" if len(functions) == 1 else "multiple"
    elif len(unique) == 1:
        category = "parallel"
    else:
        category = "parallel_multiple"
    return to_llama_row(
        row_id=f"xlam_{idx}",
        category=category,
        question=query,
        functions=functions,
        calls=calls,
        source="xlam",
    )


def build_primary_xlam(
    n: int, seed: int, cache_dir: Path | None
) -> tuple[list[dict], dict]:
    raw = load_xlam_rows(cache_dir)
    rng = random.Random(seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)
    rows: list[dict] = []
    skipped = 0
    for i in indices:
        if len(rows) >= n:
            break
        row = convert_xlam_entry(raw[i], len(rows))
        if row is None:
            skipped += 1
            continue
        rows.append(row)
    meta = {
        "source": "Salesforce/xlam-function-calling-60k",
        "requested": n,
        "n": len(rows),
        "skipped": skipped,
        "pool": len(raw),
        "seed": seed,
    }
    return rows, meta


def build_primary_skill_fallback(n: int, seed: int) -> tuple[list[dict], dict]:
    """xLAM-like synthetic primary when HF gated dataset is unavailable."""
    rng = random.Random(seed)
    bank = tool_bank(rng)
    mix = {
        "simple": 0.35,
        "multiple": 0.25,
        "parallel": 0.20,
        "parallel_multiple": 0.20,
    }
    gens = {
        "simple": lambda: gen_simple(rng, bank, with_optional=False),
        "multiple": lambda: gen_multiple(rng, bank),
        "parallel": lambda: gen_parallel(rng, bank),
        "parallel_multiple": lambda: gen_parallel_multiple(rng, bank),
    }
    counts = {k: int(round(n * w)) for k, w in mix.items()}
    while sum(counts.values()) < n:
        counts["simple"] += 1
    while sum(counts.values()) > n:
        counts[max(counts, key=counts.get)] -= 1

    rows: list[dict] = []
    idx = 0
    for cat, need in counts.items():
        for _ in range(need):
            ex: Example = gens[cat]()
            rows.append(
                to_llama_row(
                    row_id=f"skill_{ex.category}_{idx}",
                    category=ex.category,
                    question=ex.question,
                    functions=ex.functions,
                    calls=ex.calls,
                    source="skill_fallback",
                )
            )
            idx += 1
    rng.shuffle(rows)
    meta = {
        "source": "skill_fallback (xLAM unavailable)",
        "n": len(rows),
        "seed": seed,
        "counts": counts,
    }
    return rows, meta


def build_secondary_failmode(n: int, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    bank = tool_bank(rng)
    mix = {k: v / sum(DEFAULT_MIX.values()) for k, v in DEFAULT_MIX.items()}
    target_counts = {k: int(round(n * w)) for k, w in mix.items()}
    while sum(target_counts.values()) < n:
        target_counts[max(mix, key=mix.get)] += 1
    while sum(target_counts.values()) > n:
        k = max(target_counts, key=target_counts.get)
        target_counts[k] -= 1

    rows: list[dict] = []
    idx = 0
    for category, need in target_counts.items():
        gen = GENERATORS[category]
        for _ in range(need):
            ex = gen(rng, bank)
            if category in (
                "parallel_count",
                "parallel_multiple_count",
                "tool_selection",
            ):
                ex.category = category
            # Soft check for exact_value_copy
            if category == "exact_value_copy":
                m = re.search(r"`([^`]+)`", ex.question)
                if m:
                    gold = format_python_calls(ex.calls)
                    if m.group(1) not in gold:
                        ex = gen(rng, bank)
                        ex.category = category
            rows.append(
                to_llama_row(
                    row_id=f"failmode_{ex.category}_{idx}",
                    category=ex.category,
                    question=ex.question,
                    functions=ex.functions,
                    calls=ex.calls,
                    source="failmode",
                )
            )
            idx += 1
    rng.shuffle(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    meta = {
        "source": "failmode_synthetic",
        "n": len(rows),
        "seed": seed,
        "mix": mix,
        "counts": counts,
    }
    return rows, meta


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_samples(name: str, rows: list[dict], k: int = 2) -> None:
    print("\n" + "=" * 72)
    print(f"{name}: {len(rows)} rows — showing {min(k, len(rows))} samples")
    print("=" * 72)
    for row in rows[:k]:
        msgs = row["messages"]
        sys_preview = msgs[0]["content"]
        # Trim long tool dump for readability
        if "Here is a list of functions" in sys_preview:
            head, _, rest = sys_preview.partition("Here is a list of functions")
            tools_snip = rest[:280].replace("\n", " ")
            sys_show = head + "Here is a list of functions" + tools_snip + " ..."
        else:
            sys_show = sys_preview[:400]
        print(json.dumps(
            {
                "id": row["id"],
                "category": row["category"],
                "source": row.get("source"),
                "system_preview": sys_show,
                "user": msgs[1]["content"],
                "assistant": msgs[2]["content"],
            },
            indent=2,
            ensure_ascii=False,
        ))
        print("-" * 40)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    parser.add_argument("--primary-n", type=int, default=8000)
    parser.add_argument("--secondary-n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=None,
        help="Optional HF cache dir (e.g. /workspace/hf_cache)",
    )
    parser.add_argument(
        "--primary-fallback-skill",
        action="store_true",
        help="Force synthetic skill primary instead of xLAM.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2,
        help="How many samples to print per split.",
    )
    args = parser.parse_args()

    # --- primary ---
    primary_meta: dict
    if args.primary_fallback_skill:
        primary, primary_meta = build_primary_skill_fallback(args.primary_n, args.seed)
    else:
        try:
            primary, primary_meta = build_primary_xlam(
                args.primary_n, args.seed, args.hf_cache
            )
            if len(primary) < max(100, args.primary_n // 10):
                raise RuntimeError(
                    f"Only converted {len(primary)} xLAM rows; falling back."
                )
        except Exception as e:
            print(f"[warn] xLAM primary failed ({e}); using skill fallback.")
            primary, primary_meta = build_primary_skill_fallback(
                args.primary_n, args.seed
            )
            primary_meta["xlam_error"] = str(e)

    # --- secondary ---
    secondary, secondary_meta = build_secondary_failmode(
        args.secondary_n, args.seed + 1
    )

    # --- combined (primary first, then secondary; shuffle with fixed seed) ---
    combined = list(primary) + list(secondary)
    rng = random.Random(args.seed + 99)
    rng.shuffle(combined)

    primary_path = args.out_dir / "llama32_xlam_primary_sft.jsonl"
    secondary_path = args.out_dir / "llama32_failmode_secondary_sft.jsonl"
    combined_path = args.out_dir / "llama32_sft_combined.jsonl"

    write_jsonl(primary_path, primary)
    write_jsonl(secondary_path, secondary)
    write_jsonl(combined_path, combined)

    meta = {
        "primary": {**primary_meta, "path": str(primary_path)},
        "secondary": {**secondary_meta, "path": str(secondary_path)},
        "combined": {
            "n": len(combined),
            "path": str(combined_path),
            "format": "BFCL python prompting [func(arg=val), ...]",
            "model_target": "meta-llama/Llama-3.2-3B-Instruct",
        },
    }
    meta_path = args.out_dir / "llama32_sft.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

    print_samples("PRIMARY", primary, args.samples)
    print_samples("SECONDARY (failmode)", secondary, args.samples)


if __name__ == "__main__":
    main()
