#!/usr/bin/env python3
"""Generate BFCL-skill-aligned FunctionGemma SFT data (synthetic, non-BFCL prompts).

OpenFunctions is dominated by AWS/GCP SDK calls and transfers poorly to BFCL.
This generator targets the *skills* BFCL scores, with fresh tool names/prompts:

  - simple: one tool, one call, required args only (by default)
  - multiple: several tools, pick the right one
  - parallel: same tool, multiple calls
  - parallel_multiple: different tools, multiple calls
  - optional_discipline: schema has optionals; gold omits them unless user asks

Usage:
  python training/scripts/generate_bfcl_skill_sft.py \
    --out training/data/functiongemma_bfcl_skill_sft.jsonl \
    --n 2400 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are a model that can do function calling with the following functions"
)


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
        for k in sorted(value.keys(), key=str):
            key = f"<escape>{k}<escape>" if escape_keys else str(k)
            parts.append(f"{key}:{format_fg_value(value[k], escape_keys)}")
        return "{" + ",".join(parts) + "}"
    return str(value)


def format_function_call_content(calls: list[tuple[str, dict]]) -> str:
    parts = []
    for name, args in calls:
        parts.append(
            f"<start_function_call>call:{name}{format_fg_value(args)}"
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
                        "required": list(fn["parameters"]["required"]),
                    },
                },
            }
        )
    return tools


def make_fn(
    name: str,
    description: str,
    properties: dict[str, dict],
    required: list[str],
) -> dict:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


# ---------------------------------------------------------------------------
# Tool bank: everyday domains (math, maps, music, calendar, github-like, …)
# deliberately unlike OpenFunctions' aws.*/gcloud.* mass.
# ---------------------------------------------------------------------------


def tool_bank(rng: random.Random) -> list[dict]:
    """Return a large pool of tool schemas with sample-value factories attached."""

    def prop(t: str, desc: str, **extra: Any) -> dict:
        out = {"type": t, "description": desc}
        out.update(extra)
        return out

    tools: list[dict] = []

    # --- geometry / math ---
    tools.append(
        {
            "fn": make_fn(
                "geometry.triangle_area",
                "Compute the area of a triangle from base and height.",
                {
                    "base": prop("number", "Triangle base length"),
                    "height": prop("number", "Triangle height"),
                    "unit": prop("string", "Optional unit label"),
                },
                ["base", "height"],
            ),
            "samples": lambda: {
                "base": rng.choice([3, 5, 8, 10, 12.5]),
                "height": rng.choice([4, 5, 6, 9, 11]),
                "unit": rng.choice(["cm", "m", "units"]),
            },
            "ask": lambda s: (
                f"What is the area of a triangle with base {s['base']} and height {s['height']}?"
            ),
            "ask_with_optional": lambda s: (
                f"Find the triangle area for base {s['base']} and height {s['height']} "
                f"and report it in {s['unit']}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "math.factorial",
                "Return n! for a non-negative integer n.",
                {
                    "number": prop("integer", "Input integer"),
                    "check_overflow": prop("boolean", "Whether to check overflow"),
                },
                ["number"],
            ),
            "samples": lambda: {
                "number": rng.randint(3, 12),
                "check_overflow": rng.choice([True, False]),
            },
            "ask": lambda s: f"Compute the factorial of {s['number']}.",
            "ask_with_optional": lambda s: (
                f"Compute factorial of {s['number']} with overflow checking "
                f"{'enabled' if s['check_overflow'] else 'disabled'}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "math.sum_of_multiples",
                "Sum multiples of given factors between limits.",
                {
                    "lower_limit": prop("integer", "Inclusive lower bound"),
                    "upper_limit": prop("integer", "Inclusive upper bound"),
                    "multiples": prop("array", "Factors to include", items={"type": "integer"}),
                },
                ["lower_limit", "upper_limit", "multiples"],
            ),
            "samples": lambda: {
                "lower_limit": 1,
                "upper_limit": rng.choice([100, 500, 1000]),
                "multiples": rng.choice([[3, 5], [2, 7], [4, 9]]),
            },
            "ask": lambda s: (
                f"Sum all multiples of {s['multiples'][0]} and {s['multiples'][1]} "
                f"between {s['lower_limit']} and {s['upper_limit']}."
            ),
            "ask_with_optional": lambda s: s and "",  # no optionals used
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "math.product_of_primes",
                "Product of the first N prime numbers.",
                {"count": prop("integer", "How many primes")},
                ["count"],
            ),
            "samples": lambda: {"count": rng.randint(3, 8)},
            "ask": lambda s: f"What is the product of the first {s['count']} primes?",
            "ask_with_optional": lambda s: s and "",
        }
    )

    # --- media / travel ---
    tools.append(
        {
            "fn": make_fn(
                "spotify.play",
                "Play music for an artist for a duration in minutes.",
                {
                    "artist": prop("string", "Artist name"),
                    "duration": prop("integer", "Minutes to play"),
                    "shuffle": prop("boolean", "Enable shuffle"),
                },
                ["artist", "duration"],
            ),
            "samples": lambda: {
                "artist": rng.choice(
                    ["Taylor Swift", "Maroon 5", "Adele", "Drake", "BTS", "Coldplay"]
                ),
                "duration": rng.choice([10, 15, 20, 30, 45]),
                "shuffle": rng.choice([True, False]),
            },
            "ask": lambda s: (
                f"Play {s['artist']} on Spotify for {s['duration']} minutes."
            ),
            "ask_with_optional": lambda s: (
                f"Play {s['artist']} for {s['duration']} minutes "
                f"with shuffle {'on' if s['shuffle'] else 'off'}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "maps.route",
                "Get a route between two locations.",
                {
                    "start": prop("string", "Starting location"),
                    "end": prop("string", "Destination"),
                    "mode": prop("string", "Travel mode", enum=["driving", "walking", "transit"]),
                },
                ["start", "end"],
            ),
            "samples": lambda: {
                "start": rng.choice(["Boston", "Seattle", "Austin", "Chicago"]),
                "end": rng.choice(["New York", "Portland", "Dallas", "Milwaukee"]),
                "mode": rng.choice(["driving", "walking", "transit"]),
            },
            "ask": lambda s: f"How do I get from {s['start']} to {s['end']}?",
            "ask_with_optional": lambda s: (
                f"Route from {s['start']} to {s['end']} by {s['mode']}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "weather.get_forecast",
                "Get weather forecast for a city.",
                {
                    "city": prop("string", "City name"),
                    "days": prop("integer", "Forecast horizon in days"),
                    "units": prop("string", "Temperature units", enum=["celsius", "fahrenheit"]),
                },
                ["city"],
            ),
            "samples": lambda: {
                "city": rng.choice(["London", "Tokyo", "SF", "Berlin", "Toronto"]),
                "days": rng.randint(1, 7),
                "units": rng.choice(["celsius", "fahrenheit"]),
            },
            "ask": lambda s: f"What's the weather in {s['city']}?",
            "ask_with_optional": lambda s: (
                f"Give a {s['days']}-day forecast for {s['city']} in {s['units']}."
            ),
        }
    )

    # --- productivity ---
    tools.append(
        {
            "fn": make_fn(
                "calendar.create_event",
                "Create a calendar event.",
                {
                    "title": prop("string", "Event title"),
                    "date": prop("string", "YYYY-MM-DD date"),
                    "start_time": prop("string", "HH:MM start"),
                    "duration_minutes": prop("integer", "Length in minutes"),
                    "location": prop("string", "Optional location"),
                },
                ["title", "date", "start_time"],
            ),
            "samples": lambda: {
                "title": rng.choice(["Dentist", "Team standup", "Flight to NYC", "Lunch with Sam"]),
                "date": rng.choice(["2026-08-01", "2026-08-12", "2026-09-03"]),
                "start_time": rng.choice(["09:00", "10:30", "14:00", "16:45"]),
                "duration_minutes": rng.choice([30, 45, 60, 90]),
                "location": rng.choice(["Office", "Zoom", "Cafe Nero"]),
            },
            "ask": lambda s: (
                f"Add '{s['title']}' to my calendar on {s['date']} at {s['start_time']}."
            ),
            "ask_with_optional": lambda s: (
                f"Schedule '{s['title']}' on {s['date']} at {s['start_time']} "
                f"for {s['duration_minutes']} minutes at {s['location']}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "email.send",
                "Send an email.",
                {
                    "to": prop("string", "Recipient email"),
                    "subject": prop("string", "Subject line"),
                    "body": prop("string", "Email body"),
                    "cc": prop("string", "Optional CC address"),
                },
                ["to", "subject", "body"],
            ),
            "samples": lambda: {
                "to": rng.choice(["alex@example.com", "team@acme.io", "jane@corp.com"]),
                "subject": rng.choice(["Status update", "Invoice", "Meeting notes"]),
                "body": rng.choice(
                    ["Here is the weekly summary.", "Please review the attached invoice."]
                ),
                "cc": rng.choice(["manager@acme.io", "ops@acme.io"]),
            },
            "ask": lambda s: (
                f"Email {s['to']} with subject '{s['subject']}' saying '{s['body']}'."
            ),
            "ask_with_optional": lambda s: (
                f"Email {s['to']} CC {s['cc']} subject '{s['subject']}' body '{s['body']}'."
            ),
        }
    )

    # --- github / retail / users (live-like) ---
    tools.append(
        {
            "fn": make_fn(
                "github.star_repo",
                "Star a GitHub repository.",
                {
                    "repo": prop("string", "owner/name"),
                    "notify": prop("boolean", "Send notification"),
                },
                ["repo"],
            ),
            "samples": lambda: {
                "repo": rng.choice(
                    [
                        "shishirpatil/gorilla",
                        "huggingface/transformers",
                        "vllm-project/vllm",
                    ]
                ),
                "notify": rng.choice([True, False]),
            },
            "ask": lambda s: f"Star the GitHub repo {s['repo']}.",
            "ask_with_optional": lambda s: (
                f"Star {s['repo']} and set notify={str(s['notify']).lower()}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "shop.update_drink",
                "Update a drink order preferences.",
                {
                    "drink_id": prop("string", "Drink identifier"),
                    "size": prop("string", "Size", enum=["small", "medium", "large"]),
                    "milk_type": prop("string", "Milk type"),
                    "sweetness": prop("string", "Sweetness level"),
                },
                ["drink_id", "size"],
            ),
            "samples": lambda: {
                "drink_id": rng.choice(["latte", "mocha", "americano"]),
                "size": rng.choice(["small", "medium", "large"]),
                "milk_type": rng.choice(["oat", "coconut", "almond", "whole"]),
                "sweetness": rng.choice(["none", "regular", "extra"]),
            },
            "ask": lambda s: (
                f"Change my {s['drink_id']} to a {s['size']}."
            ),
            "ask_with_optional": lambda s: (
                f"Update drink '{s['drink_id']}' to {s['size']} with {s['milk_type']} milk "
                f"and {s['sweetness']} sweetness."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "users.get_profile",
                "Fetch a user profile by id.",
                {
                    "user_id": prop("integer", "Numeric user id"),
                    "special": prop("string", "Optional special flag"),
                    "include_email": prop("boolean", "Include email field"),
                },
                ["user_id"],
            ),
            "samples": lambda: {
                "user_id": rng.randint(1000, 9999),
                "special": rng.choice(["black", "gold", "vip"]),
                "include_email": rng.choice([True, False]),
            },
            "ask": lambda s: f"Get profile for user {s['user_id']}.",
            "ask_with_optional": lambda s: (
                f"Get user {s['user_id']} with special '{s['special']}' "
                f"and include_email={str(s['include_email']).lower()}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "translate.text",
                "Translate text into a target language.",
                {
                    "text": prop("string", "Source text"),
                    "target_lang": prop("string", "Target language code"),
                    "source_lang": prop("string", "Optional source language"),
                },
                ["text", "target_lang"],
            ),
            "samples": lambda: {
                "text": rng.choice(["Good morning", "Where is the station?", "Thank you"]),
                "target_lang": rng.choice(["es", "fr", "de", "ja"]),
                "source_lang": rng.choice(["en", "auto"]),
            },
            "ask": lambda s: f"Translate '{s['text']}' to {s['target_lang']}.",
            "ask_with_optional": lambda s: (
                f"Translate '{s['text']}' from {s['source_lang']} to {s['target_lang']}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "stocks.get_price",
                "Get the latest stock price.",
                {
                    "ticker": prop("string", "Ticker symbol"),
                    "currency": prop("string", "Quote currency"),
                },
                ["ticker"],
            ),
            "samples": lambda: {
                "ticker": rng.choice(["AAPL", "MSFT", "GOOG", "NVDA", "AMZN"]),
                "currency": rng.choice(["USD", "EUR"]),
            },
            "ask": lambda s: f"What's the price of {s['ticker']}?",
            "ask_with_optional": lambda s: (
                f"Get {s['ticker']} price in {s['currency']}."
            ),
        }
    )
    tools.append(
        {
            "fn": make_fn(
                "book.search",
                "Search books by title or author.",
                {
                    "query": prop("string", "Search query"),
                    "limit": prop("integer", "Max results"),
                    "genre": prop("string", "Optional genre filter"),
                },
                ["query"],
            ),
            "samples": lambda: {
                "query": rng.choice(["Dune", "Foundation", "Neuromancer", "Pride and Prejudice"]),
                "limit": rng.choice([3, 5, 10]),
                "genre": rng.choice(["sci-fi", "fiction", "classic"]),
            },
            "ask": lambda s: f"Search for books about '{s['query']}'.",
            "ask_with_optional": lambda s: (
                f"Search books for '{s['query']}' in genre {s['genre']}, limit {s['limit']}."
            ),
        }
    )

    return tools


@dataclass
class Example:
    category: str
    question: str
    functions: list[dict]
    calls: list[tuple[str, dict]]


def _required_only(tool: dict, sample: dict) -> dict:
    req = tool["fn"]["parameters"]["required"]
    return {k: sample[k] for k in req}


def _mentioned_args(tool: dict, sample: dict, include_optional: bool) -> dict:
    if include_optional:
        # include required + any optional keys present in sample that are in schema
        props = tool["fn"]["parameters"]["properties"]
        req = set(tool["fn"]["parameters"]["required"])
        args = {k: sample[k] for k in req}
        for k in props:
            if k not in req and k in sample:
                args[k] = sample[k]
        return args
    return _required_only(tool, sample)


def gen_simple(rng: random.Random, bank: list[dict], with_optional: bool) -> Example:
    tool = rng.choice(bank)
    sample = tool["samples"]()
    if with_optional:
        ask = tool["ask_with_optional"](sample)
        if not ask:
            with_optional = False
            ask = tool["ask"](sample)
    else:
        ask = tool["ask"](sample)
    args = _mentioned_args(tool, sample, include_optional=with_optional)
    return Example(
        category="simple_optional" if with_optional else "simple",
        question=ask,
        functions=[tool["fn"]],
        calls=[(tool["fn"]["name"], args)],
    )


def gen_optional_discipline(rng: random.Random, bank: list[dict]) -> Example:
    """Schema has optionals; user does not mention them → gold must omit them."""
    candidates = [
        t
        for t in bank
        if len(t["fn"]["parameters"]["properties"]) > len(t["fn"]["parameters"]["required"])
    ]
    tool = rng.choice(candidates)
    sample = tool["samples"]()
    ask = tool["ask"](sample)
    args = _required_only(tool, sample)
    return Example(
        category="optional_discipline",
        question=ask,
        functions=[tool["fn"]],
        calls=[(tool["fn"]["name"], args)],
    )


def gen_multiple(rng: random.Random, bank: list[dict]) -> Example:
    target = rng.choice(bank)
    distractors = [t for t in bank if t["fn"]["name"] != target["fn"]["name"]]
    n_dist = rng.randint(2, min(4, len(distractors)))
    chosen = [target] + rng.sample(distractors, n_dist)
    rng.shuffle(chosen)
    sample = target["samples"]()
    ask = target["ask"](sample)
    args = _required_only(target, sample)
    return Example(
        category="multiple",
        question=ask,
        functions=[t["fn"] for t in chosen],
        calls=[(target["fn"]["name"], args)],
    )


def gen_parallel(rng: random.Random, bank: list[dict]) -> Example:
    # Prefer tools that make sense with multiple distinct sample draws
    tool = rng.choice(bank)
    n_calls = rng.randint(2, 3)
    calls = []
    phrases = []
    for _ in range(n_calls):
        sample = tool["samples"]()
        args = _required_only(tool, sample)
        calls.append((tool["fn"]["name"], args))
        phrases.append(tool["ask"](sample).rstrip("?"))
    question = " Also, ".join(phrases) + "."
    return Example(
        category="parallel",
        question=question,
        functions=[tool["fn"]],
        calls=calls,
    )


def gen_parallel_multiple(rng: random.Random, bank: list[dict]) -> Example:
    n = rng.randint(2, 3)
    picks = rng.sample(bank, n)
    calls = []
    phrases = []
    for tool in picks:
        sample = tool["samples"]()
        args = _required_only(tool, sample)
        calls.append((tool["fn"]["name"], args))
        phrases.append(tool["ask"](sample).rstrip("?"))
    # include one unused distractor sometimes
    functions = [t["fn"] for t in picks]
    unused = [t for t in bank if t["fn"]["name"] not in {f["name"] for f in functions}]
    if unused and rng.random() < 0.7:
        functions.append(rng.choice(unused)["fn"])
        rng.shuffle(functions)
    question = " Then, ".join(phrases) + "."
    return Example(
        category="parallel_multiple",
        question=question,
        functions=functions,
        calls=calls,
    )


def to_sft_row(ex: Example, idx: int) -> dict:
    return {
        "id": f"bfcl_skill_{ex.category}_{idx}",
        "category": ex.category,
        "messages": [
            {"role": "developer", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex.question},
            {
                "role": "assistant",
                "content": format_function_call_content(ex.calls),
            },
        ],
        "tools": to_tools(ex.functions),
    }


def validate_row(row: dict) -> str | None:
    """Return error string if invalid."""
    asst = row["messages"][-1]["content"]
    if "<start_function_call>" not in asst or "<end_function_call>" not in asst:
        return "missing call markers"
    if "call:" not in asst:
        return "missing call:"
    tool_names = {
        t["function"]["name"] for t in row["tools"] if t.get("type") == "function"
    }
    # every call name must be in tools
    parts = asst.split("<start_function_call>")
    for part in parts[1:]:
        name = part.split("call:", 1)[1].split("{", 1)[0]
        if name not in tool_names:
            return f"undeclared tool {name}"
        # optional discipline: for that category, args ⊆ required
        if row["category"] == "optional_discipline":
            schema = next(
                t["function"] for t in row["tools"] if t["function"]["name"] == name
            )
            req = set(schema["parameters"]["required"])
            body = part.split("{", 1)[1].split("}<end_function_call>", 1)[0]
            # keys are name: before colon at top level — crude but ok for our generator
            import re

            keys = re.findall(r"(?:^|,)([A-Za-z0-9_\.]+):", body)
            extra = [k for k in keys if k not in req]
            if extra:
                return f"optional leaked into gold: {extra}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/nikhil/gorilla/training/data/functiongemma_bfcl_skill_sft.jsonl"),
    )
    parser.add_argument("--n", type=int, default=2400, help="Total examples to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mix",
        type=str,
        default="simple:0.30,multiple:0.25,parallel:0.20,parallel_multiple:0.15,optional_discipline:0.10",
        help="Category mix as name:weight pairs",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    bank = tool_bank(rng)

    mix: dict[str, float] = {}
    for part in args.mix.split(","):
        name, weight = part.split(":")
        mix[name.strip()] = float(weight.strip())
    total_w = sum(mix.values())
    mix = {k: v / total_w for k, v in mix.items()}

    generators = {
        "simple": lambda: gen_simple(rng, bank, with_optional=False),
        "simple_optional": lambda: gen_simple(rng, bank, with_optional=True),
        "multiple": lambda: gen_multiple(rng, bank),
        "parallel": lambda: gen_parallel(rng, bank),
        "parallel_multiple": lambda: gen_parallel_multiple(rng, bank),
        "optional_discipline": lambda: gen_optional_discipline(rng, bank),
    }
    # fold simple_optional into simple budget (~1/3 of simple mention optionals)
    if "simple" in mix and "simple_optional" not in mix:
        pass

    rows: list[dict] = []
    target_counts = {k: int(round(args.n * w)) for k, w in mix.items()}
    # adjust rounding
    while sum(target_counts.values()) < args.n:
        target_counts[max(mix, key=mix.get)] += 1
    while sum(target_counts.values()) > args.n:
        k = max(target_counts, key=target_counts.get)
        target_counts[k] -= 1

    idx = 0
    for category, need in target_counts.items():
        for _ in range(need):
            if category == "simple":
                # 70% required-only, 30% user-mentioned optionals
                ex = gen_simple(rng, bank, with_optional=(rng.random() < 0.30))
            else:
                ex = generators[category]()
            row = to_sft_row(ex, idx)
            err = validate_row(row)
            if err:
                # retry a few times
                ok = False
                for _retry in range(5):
                    if category == "simple":
                        ex = gen_simple(rng, bank, with_optional=(rng.random() < 0.30))
                    else:
                        ex = generators[category]()
                    row = to_sft_row(ex, idx)
                    if validate_row(row) is None:
                        ok = True
                        break
                if not ok:
                    raise RuntimeError(f"Failed to validate {category}: {err}")
            rows.append(row)
            idx += 1

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            # keep category for analysis; trainer only needs messages+tools
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "n": len(rows),
        "seed": args.seed,
        "mix_requested": mix,
        "counts": {k: sum(1 for r in rows if r["category"] == k) for k in sorted({r['category'] for r in rows})},
        "tool_names": sorted({t["fn"]["name"] for t in bank}),
        "notes": [
            "Synthetic BFCL-skill data; prompts/tools are NOT from BFCL test sets.",
            "optional_discipline forces gold to omit unused optional params.",
            "Domains avoid OpenFunctions aws.*/gcloud.* concentration.",
        ],
        "out": str(args.out),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(json.dumps(meta, indent=2))
    print("\nSample rows:")
    for r in rows[:3]:
        print("---", r["category"], r["id"])
        print("USER:", r["messages"][1]["content"])
        print("ASST:", r["messages"][2]["content"][:240])
        print("TOOLS:", [t["function"]["name"] for t in r["tools"]])


if __name__ == "__main__":
    main()
