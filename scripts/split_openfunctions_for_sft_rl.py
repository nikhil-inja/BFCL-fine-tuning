#!/usr/bin/env python3
"""Convert OpenFunctions v1 train JSONL into FunctionGemma SFT + RL splits.

SFT rows: messages + tools (ready for tokenizer.apply_chat_template)
RL rows: question + function schemas + BFCL-style ground_truth for checker reward

Quality filters (applied after optional RapidAPI nested-params repair):
- do not auto-mark every property as required
- drop calls with undeclared parameters
- drop calls missing explicitly required parameters
- drop URL-like values stuffed into non-URL parameters
- drop calls whose function is not in the tool list
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are a model that can do function calling with the following functions"
)


def _parse_obj(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        raise TypeError(f"Unsupported type: {type(raw)}")
    try:
        return ast.literal_eval(raw)
    except Exception:
        return json.loads(raw)


def _normalize_type(t: Any) -> str:
    if t is None:
        return "string"
    if isinstance(t, list):
        t = t[0] if t else "string"
    t = str(t).lower()
    mapping = {
        "str": "string",
        "string": "string",
        "int": "integer",
        "integer": "integer",
        "float": "number",
        "number": "number",
        "double": "number",
        "bool": "boolean",
        "boolean": "boolean",
        "dict": "object",
        "object": "object",
        "list": "array",
        "array": "array",
        "tensor": "string",
        "any": "string",
    }
    return mapping.get(t, "string")


def _prop_from_entry(entry: dict) -> tuple[str, dict]:
    name = entry.get("name") or entry.get("parameter") or entry.get("arg")
    if not name:
        raise ValueError(f"Param entry missing name: {entry}")
    prop: dict[str, Any] = {
        "type": _normalize_type(entry.get("type", "string")),
        "description": str(entry.get("description", name)),
    }
    if "enum" in entry:
        prop["enum"] = entry["enum"]
    return str(name), prop


def normalize_function(raw_fn: Any) -> dict:
    """Convert OpenFunctions schema variants into BFCL/OpenAI-style function dict."""
    fn = _parse_obj(raw_fn)
    name = fn.get("api_name") or fn.get("name")
    if not name or not isinstance(name, str):
        raise ValueError(f"Missing function name in {fn}")
    # Some api_name fields incorrectly include a call signature.
    name = name.split("(")[0].strip()
    description = str(fn.get("description") or name)
    params = fn.get("parameters", {})

    properties: dict[str, Any] = {}
    required: list[str] = []

    if isinstance(params, list):
        for item in params:
            if not isinstance(item, dict):
                continue
            pname, prop = _prop_from_entry(item)
            properties[pname] = prop
            # OpenFunctions list schemas rarely distinguish required vs optional.
            # Only mark required when the entry explicitly says so.
            if item.get("required") is True:
                required.append(pname)
    elif isinstance(params, dict):
        if "required" in params or "optional" in params:
            for item in params.get("required") or []:
                if isinstance(item, dict):
                    pname, prop = _prop_from_entry(item)
                elif isinstance(item, str):
                    pname, prop = item, {"type": "string", "description": item}
                else:
                    continue
                properties[pname] = prop
                required.append(pname)
            for item in params.get("optional") or []:
                if isinstance(item, dict):
                    pname, prop = _prop_from_entry(item)
                elif isinstance(item, str):
                    pname, prop = item, {"type": "string", "description": item}
                else:
                    continue
                properties[pname] = prop
        elif "properties" in params and isinstance(params["properties"], dict):
            for pname, prop in params["properties"].items():
                if isinstance(prop, dict):
                    properties[pname] = {
                        "type": _normalize_type(prop.get("type", "string")),
                        "description": str(prop.get("description", pname)),
                    }
                else:
                    properties[pname] = {"type": "string", "description": str(pname)}
            required = list(params.get("required") or [])
        else:
            # Named parameter map: {start: {type, description}, ...}
            for pname, prop in params.items():
                if pname in {"type", "required", "optional"}:
                    continue
                if isinstance(prop, dict):
                    properties[pname] = {
                        "type": _normalize_type(prop.get("type", "string")),
                        "description": str(prop.get("description", pname)),
                    }
                    if prop.get("required") is True:
                        required.append(pname)
                else:
                    properties[pname] = {"type": "string", "description": str(pname)}
            # Do NOT force every property into required when unspecified.
            # That previously marked optional CLI flags as required and
            # created schema/call mismatches in the SFT labels.

    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "dict",
            "properties": properties,
            "required": required,
        },
    }


_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_URLISH_PARAM_NAMES = {
    "url",
    "uri",
    "href",
    "link",
    "endpoint",
    "host",
    "base_url",
    "baseurl",
}


def _looks_like_url(value: Any) -> bool:
    return isinstance(value, str) and bool(_URL_RE.match(value.strip()))


def _param_allows_url(name: str, prop: dict | None) -> bool:
    n = name.lower().replace("-", "_")
    if n in _URLISH_PARAM_NAMES or n.endswith("_url") or n.endswith("_uri"):
        return True
    desc = str((prop or {}).get("description") or "").lower()
    return "url" in desc or "uri" in desc or "endpoint" in desc


def _find_schema(name: str, functions: list[dict]) -> dict | None:
    schema = next((f for f in functions if f["name"] == name), None)
    if schema is not None:
        return schema
    return next(
        (f for f in functions if f["name"].endswith(name) or name.endswith(f["name"])),
        None,
    )


def repair_call_args(name: str, args: dict, functions: list[dict]) -> dict:
    """Fix common OpenFunctions RapidAPI scrape artifacts.

    Pattern: requests.get(activity=<API URL>, headers=..., params={activity: real, ...})
    where the real arguments live under nested ``params`` and a URL was stuffed into
    a top-level schema field.
    """
    schema = _find_schema(name, functions)
    props = (schema or {}).get("parameters", {}).get("properties", {}) or {}
    nested = args.get("params")
    if not isinstance(nested, dict) or not nested:
        return args

    # Only rewrite when nested keys clearly belong to the declared schema
    # (or schema is empty / missing, in which case nested is still better than URL junk).
    nested_keys = set(map(str, nested.keys()))
    prop_keys = set(props.keys())
    if prop_keys and not (nested_keys & prop_keys):
        return args

    repaired: dict[str, Any] = {str(k): v for k, v in nested.items()}
    for k, v in args.items():
        if k in {"params", "headers", "header"}:
            continue
        if prop_keys and k not in prop_keys:
            continue
        if _looks_like_url(v) and not _param_allows_url(k, props.get(k)):
            continue
        if k not in repaired:
            repaired[k] = v
    return repaired


def validate_call(name: str, args: dict, functions: list[dict]) -> tuple[bool, str]:
    """Return (ok, reason) for schema consistency of one gold call."""
    schema = _find_schema(name, functions)
    if schema is None:
        return False, f"called function not in tool list: {name}"

    props = schema["parameters"].get("properties", {}) or {}
    required = set(schema["parameters"].get("required") or [])
    declared = set(props.keys())
    called = set(args.keys())

    if not declared and called:
        return False, f"undeclared params on empty schema: {sorted(called)}"

    undeclared = called - declared
    if undeclared:
        return False, f"undeclared params: {sorted(undeclared)}"

    missing = required - called
    if missing:
        return False, f"missing required params: {sorted(missing)}"

    for k, v in args.items():
        if _looks_like_url(v) and not _param_allows_url(k, props.get(k)):
            return False, f"url-like value in non-url param: {k}"

    return True, "ok"


def validate_example(calls: list[tuple[str, dict]], functions: list[dict]) -> tuple[bool, str]:
    if not calls:
        return False, "no calls"
    for name, args in calls:
        ok, reason = validate_call(name, args, functions)
        if not ok:
            return False, reason
    return True, "ok"


def _jsonable(value: Any) -> Any:
    """Make parsed Python values JSON-serializable."""
    if isinstance(value, set):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _literal_eval_maybe(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return _jsonable(node.value)
    if isinstance(node, ast.Name):
        # Keep bare identifiers as strings (common in this dataset).
        return node.id
    if isinstance(node, ast.List):
        return [_literal_eval_maybe(x) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return [_literal_eval_maybe(x) for x in node.elts]
    if isinstance(node, ast.Set):
        return [_literal_eval_maybe(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        return {
            str(_literal_eval_maybe(k)): _literal_eval_maybe(v)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _literal_eval_maybe(node.operand)
        if isinstance(v, (int, float)):
            return -v
    try:
        return _jsonable(ast.literal_eval(node))
    except Exception:
        return ast.unparse(node)


def parse_python_call(call_str: str) -> tuple[str, dict]:
    """Parse `fn(a=1,b=2)` or `fn(a,b)` into (name, args_dict)."""
    call_str = call_str.strip()
    if call_str.endswith(";"):
        call_str = call_str[:-1]
    tree = ast.parse(call_str, mode="eval")
    if not isinstance(tree.body, ast.Call):
        raise ValueError(f"Not a call: {call_str}")
    call = tree.body
    name = ast.unparse(call.func).strip()
    args: dict[str, Any] = {}
    for i, arg in enumerate(call.args):
        args[f"arg{i}"] = _literal_eval_maybe(arg)
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError(f"**kwargs not supported: {call_str}")
        args[kw.arg] = _literal_eval_maybe(kw.value)
    return name, args


def coerce_outputs(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw]
    if isinstance(raw, str):
        s = raw.strip()
        # Rare rows store a Python list as a string.
        if s.startswith("[") and s.endswith("]"):
            try:
                val = ast.literal_eval(s)
                if isinstance(val, list):
                    return [str(x).strip() for x in val]
            except Exception:
                pass
        return [s]
    raise TypeError(f"Bad Output type: {type(raw)}")


def map_positional_args(name: str, args: dict, functions: list[dict]) -> dict:
    """Rename arg0/arg1/... using schema required/property order when possible."""
    if not any(k.startswith("arg") and k[3:].isdigit() for k in args):
        return args

    schema = next((f for f in functions if f["name"] == name), None)
    if schema is None:
        # Fuzzy: suffix match
        schema = next(
            (f for f in functions if f["name"].endswith(name) or name.endswith(f["name"])),
            None,
        )
    if schema is None:
        return args

    props = list(schema["parameters"].get("properties", {}).keys())
    required = schema["parameters"].get("required") or props
    order = list(required) + [p for p in props if p not in required]

    mapped: dict[str, Any] = {}
    positional = sorted(
        ((int(k[3:]), v) for k, v in args.items() if k.startswith("arg") and k[3:].isdigit()),
        key=lambda x: x[0],
    )
    for (idx, val), pname in zip(positional, order):
        mapped[pname] = val
    # Keep any explicit kwargs
    for k, v in args.items():
        if not (k.startswith("arg") and k[3:].isdigit()):
            mapped[k] = v
    return mapped


def format_fg_value(value: Any, escape_keys: bool = False) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f"<escape>{value}<escape>"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(format_fg_value(v, escape_keys) for v in value) + "]"
    if isinstance(value, dict):
        parts = []
        for k in sorted(value.keys(), key=lambda x: str(x)):
            key = f"<escape>{k}<escape>" if escape_keys else str(k)
            parts.append(f"{key}:{format_fg_value(value[k], escape_keys)}")
        return "{" + ",".join(parts) + "}"
    return str(value)


def format_function_call_content(calls: list[tuple[str, dict]]) -> str:
    parts = []
    for name, args in calls:
        parts.append(
            f"<start_function_call>call:{name}{format_fg_value(args, escape_keys=False)}"
            f"<end_function_call>"
        )
    return "".join(parts)


def to_tools(functions: list[dict]) -> list[dict]:
    tools = []
    for fn in functions:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": fn["name"],
                    "description": fn["description"],
                    "parameters": {
                        "type": "object",
                        "properties": fn["parameters"]["properties"],
                        "required": fn["parameters"]["required"],
                    },
                },
            }
        )
    return tools


def ground_truth_from_calls(calls: list[tuple[str, dict]]) -> list[dict]:
    gt = []
    for name, args in calls:
        gt.append({name: {k: [v] for k, v in args.items()}})
    return gt


def convert_row(row: dict, idx: int) -> tuple[dict | None, str | None]:
    """Convert one OpenFunctions row. Returns (item, drop_reason)."""
    try:
        functions = [normalize_function(f) for f in row["Functions"]]
        # Deduplicate by name, keep first
        seen = set()
        uniq_functions = []
        for fn in functions:
            if fn["name"] in seen:
                continue
            seen.add(fn["name"])
            uniq_functions.append(fn)

        outputs = coerce_outputs(row["Output"])
        calls: list[tuple[str, dict]] = []
        for out in outputs:
            name, args = parse_python_call(out)
            args = map_positional_args(name, args, uniq_functions)
            args = repair_call_args(name, args, uniq_functions)
            calls.append((name, args))

        ok, reason = validate_example(calls, uniq_functions)
        if not ok:
            return None, reason

        assistant_content = format_function_call_content(calls)
        question = str(row["Instruction"]).strip()

        return (
            {
                "id": f"openfunctions_{idx}",
                "question": question,
                "function": uniq_functions,
                "tools": to_tools(uniq_functions),
                "messages": [
                    {"role": "developer", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": assistant_content},
                ],
                "ground_truth": ground_truth_from_calls(calls),
                "raw_output": outputs,
            },
            None,
        )
    except Exception as e:
        return None, f"exception: {type(e).__name__}: {e}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "/home/nikhil/gorilla/openfunctions/openfunctions-v1/gorilla_openfunctions_v1_train.json"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/nikhil/gorilla/training/data"),
    )
    parser.add_argument("--sft-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_rows = [json.loads(line) for line in args.input.open()]
    converted = []
    failed = 0
    parse_failed = 0
    drop_reasons: dict[str, int] = {}
    for i, row in enumerate(raw_rows):
        item, reason = convert_row(row, i)
        if item is None:
            failed += 1
            key = (reason or "unknown").split(":")[0]
            drop_reasons[key] = drop_reasons.get(key, 0) + 1
            if reason and reason.startswith("exception:"):
                parse_failed += 1
            continue
        converted.append(item)

    rng = random.Random(args.seed)
    rng.shuffle(converted)

    sft_size = min(args.sft_size, len(converted))
    sft_rows = converted[:sft_size]
    rl_rows = converted[sft_size:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.out_dir / "functiongemma_sft.jsonl"
    rl_path = args.out_dir / "functiongemma_rl.jsonl"
    meta_path = args.out_dir / "split_meta.json"

    with sft_path.open("w") as f:
        for row in sft_rows:
            f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "messages": row["messages"],
                        "tools": row["tools"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    with rl_path.open("w") as f:
        for row in rl_rows:
            f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "question": row["question"],
                        "function": row["function"],
                        "ground_truth": row["ground_truth"],
                        "messages": row["messages"][:2],  # no gold assistant
                        "tools": row["tools"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    meta = {
        "source": str(args.input),
        "seed": args.seed,
        "raw_rows": len(raw_rows),
        "converted_rows": len(converted),
        "failed_rows": failed,
        "parse_failed_rows": parse_failed,
        "quality_filtered_rows": failed - parse_failed,
        "drop_reasons": dict(sorted(drop_reasons.items(), key=lambda x: -x[1])),
        "filters": [
            "no auto-require-all-properties",
            "repair RapidAPI nested params",
            "drop undeclared params",
            "drop missing required params",
            "drop url-like values in non-url params",
            "drop calls to unknown tools",
        ],
        "sft_rows": len(sft_rows),
        "rl_rows": len(rl_rows),
        "sft_path": str(sft_path),
        "rl_path": str(rl_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
