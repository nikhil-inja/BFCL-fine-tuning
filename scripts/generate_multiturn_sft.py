#!/usr/bin/env python3
"""Synthetic multi-turn SFT for BFCL prompting format (Qwen / Llama prompt mode).

Teaches skills that dominate multi_turn_base fails:
  - multi-step calls in one turn: [f1(...), f2(...)]
  - continue after tool results across user turns
  - navigate state (cd before file ops)
  - empty [] when the turn is done / nothing to call

Uses BFCL multi_turn_func_doc schemas (tool interface only — NOT BFCL test prompts).

Each dialogue is expanded into one row per assistant turn (completion-only friendly).

Usage:
  python training/scripts/generate_multiturn_sft.py \
    --out training/data/qwen3_multiturn_sft.jsonl \
    --n-dialogs 1200 --seed 11
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

BFCL_DATA = (
    Path(__file__).resolve().parents[2]
    / "berkeley-function-call-leaderboard"
    / "bfcl_eval"
    / "data"
    / "multi_turn_func_doc"
)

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


def load_func_doc(name: str) -> list[dict]:
    path = BFCL_DATA / name
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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


def format_calls(calls: list[tuple[str, dict]]) -> str:
    if not calls:
        return "[]"
    parts = []
    for name, args in calls:
        arg_str = ", ".join(f"{k}={format_python_value(v)}" for k, v in args.items())
        parts.append(f"{name}({arg_str})")
    return "[" + ", ".join(parts) + "]"


def fake_exec(name: str, args: dict, cwd: str) -> str:
    """Deterministic fake tool outputs for dialogue continuity."""
    if name == "pwd":
        return json.dumps({"current_working_directory": cwd})
    if name == "cd":
        folder = args.get("folder", ".")
        if folder == "..":
            parts = cwd.rstrip("/").split("/")
            new = "/".join(parts[:-1]) if len(parts) > 1 else "/"
        else:
            new = cwd.rstrip("/") + "/" + folder
        return json.dumps({"current_working_directory": new})
    if name == "ls":
        return json.dumps(
            {"current_directory_content": ["notes.txt", "report.pdf", "tmp", "data.csv"]}
        )
    if name == "mkdir":
        return json.dumps({})
    if name == "touch":
        return json.dumps({})
    if name == "mv":
        return json.dumps(
            {
                "result": f"Moved {args.get('source')} to {args.get('destination')}"
            }
        )
    if name == "cp":
        return json.dumps(
            {
                "result": f"Copied {args.get('source')} to {args.get('destination')}"
            }
        )
    if name == "cat":
        return json.dumps(
            {
                "file_content": f"Content of {args.get('file_name')}: budget analysis line and summary."
            }
        )
    if name == "grep":
        return json.dumps(
            {
                "matching_lines": [
                    f"line matching {args.get('pattern')} in {args.get('file_name')}"
                ]
            }
        )
    if name == "sort":
        return json.dumps(
            {"sorted_content": f"sorted({args.get('file_name')})"}
        )
    if name == "diff":
        return json.dumps(
            {
                "diff_lines": f"diff {args.get('file_name1')} vs {args.get('file_name2')}"
            }
        )
    if name == "rm":
        return json.dumps({"result": f"Removed {args.get('file_name')}"})
    if name == "echo":
        return json.dumps({"terminal_output": None})
    if name == "wc":
        return json.dumps({"count": 12, "type": "lines"})
    if name == "find":
        return json.dumps({"matches": [f"./{args.get('name') or 'report.pdf'}"]})
    if name == "list_users":
        return json.dumps({"user_list": ["alice", "bob", "carol"]})
    if name == "get_user_id":
        u = args.get("user", "alice")
        return json.dumps({"user_id": f"USR_{u.upper()}"})
    if name == "message_login":
        return json.dumps({"login_status": True, "message": "ok"})
    if name == "add_contact":
        return json.dumps(
            {
                "added_status": True,
                "user_id": f"USR_{str(args.get('user_name')).upper()}",
                "message": "added",
            }
        )
    if name == "send_message":
        return json.dumps(
            {"sent_status": True, "message_id": 42, "message": "sent"}
        )
    if name == "view_messages_sent":
        return json.dumps({"messages": {"USR_BOB": ["hello"]}})
    if name == "search_messages":
        return json.dumps(
            {
                "results": [
                    {
                        "receiver_id": "USR_BOB",
                        "message": f"contains {args.get('keyword')}",
                    }
                ]
            }
        )
    if name == "get_message_stats":
        return json.dumps(
            {"stats": {"received_count": 3, "total_contacts": 2}}
        )
    if name == "logarithm":
        return json.dumps({"result": 2.0})
    if name == "mean":
        return json.dumps({"result": 5.0})
    if name == "standard_deviation":
        return json.dumps({"result": 1.5})
    if name == "get_prime_factors":
        return json.dumps({"prime_factors": [2, 3, 5]})
    return json.dumps({"ok": True, "function": name, "args": args})


def apply_cwd(cwd: str, name: str, args: dict) -> str:
    if name == "cd":
        folder = args.get("folder", ".")
        if folder == "..":
            parts = [p for p in cwd.split("/") if p]
            return "/" + "/".join(parts[:-1]) if parts[:-1] else "/workspace"
        if folder in (".",):
            return cwd
        return cwd.rstrip("/") + "/" + folder
    return cwd


# ---------------------------------------------------------------------------
# Scenario generators → list of turns:
#   each turn: {"user": str, "steps": [ {"calls": [(name,args), ...]} , ...] }
# Within a turn, model may do multiple inference steps (call → tool → call).
# For SFT we flatten steps: after tools, next assistant message continues.
# ---------------------------------------------------------------------------


def scen_fs_move_and_grep(rng: random.Random) -> tuple[list[dict], list[dict]]:
    funcs = load_func_doc("gorilla_file_system.json")
    folder = rng.choice(["document", "reports", "workspace"])
    fname = rng.choice(["final_report.pdf", "budget.txt", "notes.md"])
    dest = rng.choice(["temp", "archive", "out"])
    pattern = rng.choice(["budget analysis", "revenue", "risk"])
    turns = [
        {
            "user": (
                f"Move '{fname}' within {folder} directory to '{dest}' directory "
                f"in {folder}. Make sure to create the directory."
            ),
            "steps": [
                {
                    "calls": [
                        ("cd", {"folder": folder}),
                        ("mkdir", {"dir_name": dest}),
                        ("mv", {"source": fname, "destination": dest}),
                    ]
                }
            ],
        },
        {
            "user": (
                f"Perform a detailed search using grep to identify sections in the file "
                f"pertaining to '{pattern}'."
            ),
            "steps": [
                {
                    "calls": [
                        ("cd", {"folder": dest}),
                        ("grep", {"file_name": fname, "pattern": pattern}),
                    ]
                }
            ],
        },
        {
            "user": f"Sort '{fname}' by line for improved clarity.",
            "steps": [{"calls": [("sort", {"file_name": fname})]}],
        },
    ]
    return funcs, turns


def scen_fs_copy_diff(rng: random.Random) -> tuple[list[dict], list[dict]]:
    funcs = load_func_doc("gorilla_file_system.json")
    a = rng.choice(["a.txt", "old.pdf", "v1.md"])
    b = rng.choice(["b.txt", "new.pdf", "v2.md"])
    folder = rng.choice(["docs", "document", "files"])
    turns = [
        {
            "user": f"Go into {folder}, list files, then copy {a} to backup_{a}.",
            "steps": [
                {
                    "calls": [
                        ("cd", {"folder": folder}),
                        ("ls", {}),
                        ("cp", {"source": a, "destination": f"backup_{a}"}),
                    ]
                }
            ],
        },
        {
            "user": f"Compare {a} and {b} with diff.",
            "steps": [
                {"calls": [("diff", {"file_name1": a, "file_name2": b})]}
            ],
        },
        {
            "user": "Show the current directory path.",
            "steps": [{"calls": [("pwd", {})]}],
        },
    ]
    return funcs, turns


def scen_fs_explore_then_edit(rng: random.Random) -> tuple[list[dict], list[dict]]:
    funcs = load_func_doc("gorilla_file_system.json")
    name = rng.choice(["todo.txt", "readme.md", "log.txt"])
    content = rng.choice(["alpha beta", "ship it", "budget analysis draft"])
    turns = [
        {
            "user": f"Find anything named like '{name.split('.')[0]}', then show pwd.",
            "steps": [
                {
                    "calls": [
                        ("find", {"path": ".", "name": name.split(".")[0]}),
                        ("pwd", {}),
                    ]
                }
            ],
        },
        {
            "user": f"Create {name} if needed and write '{content}' into it.",
            "steps": [
                {
                    "calls": [
                        ("touch", {"file_name": name}),
                        ("echo", {"content": content, "file_name": name}),
                    ]
                }
            ],
        },
        {
            "user": f"Count lines in {name} and display the file.",
            "steps": [
                {
                    "calls": [
                        ("wc", {"file_name": name, "mode": "l"}),
                        ("cat", {"file_name": name}),
                    ]
                }
            ],
        },
    ]
    return funcs, turns


def scen_msg_login_send(rng: random.Random) -> tuple[list[dict], list[dict]]:
    funcs = load_func_doc("message_api.json")
    user = rng.choice(["alice", "bob", "carol"])
    peer = rng.choice([u for u in ["alice", "bob", "carol", "dave"] if u != user])
    text = rng.choice(["Hello there", "Status update?", "Meeting at 3"])
    turns = [
        {
            "user": f"Log in as {user} for messaging (resolve id first if needed).",
            "steps": [
                {"calls": [("get_user_id", {"user": user})]},
                # second step after tool result — login with returned id pattern
                {"calls": [("message_login", {"user_id": f"USR_{user.upper()}"})]},
            ],
        },
        {
            "user": f"Add {peer} as a contact, then send them: {text}",
            "steps": [
                {
                    "calls": [
                        ("add_contact", {"user_name": peer}),
                        (
                            "send_message",
                            {
                                "receiver_id": f"USR_{peer.upper()}",
                                "message": text,
                            },
                        ),
                    ]
                }
            ],
        },
        {
            "user": "Show my sent messages and message stats.",
            "steps": [
                {
                    "calls": [
                        ("view_messages_sent", {}),
                        ("get_message_stats", {}),
                    ]
                }
            ],
        },
    ]
    return funcs, turns


def scen_msg_search(rng: random.Random) -> tuple[list[dict], list[dict]]:
    funcs = load_func_doc("message_api.json")
    kw = rng.choice(["budget", "hello", "invoice"])
    turns = [
        {
            "user": "List all users in the workspace.",
            "steps": [{"calls": [("list_users", {})]}],
        },
        {
            "user": f"Search messages for '{kw}'.",
            "steps": [{"calls": [("search_messages", {"keyword": kw})]}],
        },
    ]
    return funcs, turns


def scen_math_chain(rng: random.Random) -> tuple[list[dict], list[dict]]:
    funcs = load_func_doc("math_api.json")
    # Keep to common ops present in math_api
    names = {f["name"] for f in funcs}
    turns = []
    if "mean" in names and "standard_deviation" in names:
        nums = [rng.randint(1, 9) for _ in range(4)]
        turns.append(
            {
                "user": f"Compute the mean of {nums}, then the standard deviation of the same list.",
                "steps": [
                    {
                        "calls": [
                            ("mean", {"numbers": nums}),
                            ("standard_deviation", {"numbers": nums}),
                        ]
                    }
                ],
            }
        )
    if "square_root" in names and "power" in names:
        n = rng.choice([9, 16, 25, 36])
        turns.append(
            {
                "user": f"What is the square root of {n}, then raise 2 to the power 8?",
                "steps": [
                    {
                        "calls": [
                            ("square_root", {"number": n}),
                            ("power", {"base": 2, "exponent": 8}),
                        ]
                    }
                ],
            }
        )
    if not turns:
        # fallback: first function with a simple required int/string
        f0 = funcs[0]
        turns = [
            {
                "user": f"Call {f0['name']} appropriately for a simple request.",
                "steps": [{"calls": [(f0["name"], {})]}],
            }
        ]
    return funcs, turns


def scen_empty_when_done(rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Teach [] when user acknowledges / no more tool work."""
    funcs = load_func_doc("gorilla_file_system.json")
    turns = [
        {
            "user": "Show me the current working directory.",
            "steps": [{"calls": [("pwd", {})]}],
        },
        {
            "user": "Thanks, that's all I needed.",
            "steps": [{"calls": []}],  # empty
        },
    ]
    return funcs, turns


SCENARIOS = [
    scen_fs_move_and_grep,
    scen_fs_copy_diff,
    scen_fs_explore_then_edit,
    scen_msg_login_send,
    scen_msg_search,
    scen_math_chain,
    scen_empty_when_done,
]


def dialog_to_messages(functions: list[dict], turns: list[dict]) -> list[dict]:
    messages: list[dict] = [
        {
            "role": "system",
            "content": _BFCL_SYSTEM_TEMPLATE.format(
                functions=json.dumps(functions, indent=4)
            ),
        }
    ]
    cwd = "/workspace"
    for turn in turns:
        messages.append({"role": "user", "content": turn["user"]})
        for step in turn["steps"]:
            calls = step["calls"]
            content = format_calls(calls)
            messages.append({"role": "assistant", "content": content})
            for name, args in calls:
                result = fake_exec(name, args, cwd)
                cwd = apply_cwd(cwd, name, args)
                messages.append(
                    {
                        "role": "tool",
                        "name": name,
                        "content": result,
                    }
                )
    return messages


def expand_assistant_turns(messages: list[dict], dialog_id: str) -> list[dict]:
    """One SFT row per assistant message (prompt = prefix, completion = assistant)."""
    rows = []
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        rows.append(
            {
                "id": f"{dialog_id}_turn{len(rows)}",
                "messages": messages[: i + 1],  # includes this assistant
                "category": "multi_turn",
                "source": "synthetic_multiturn",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "qwen3_multiturn_sft.jsonl",
    )
    parser.add_argument("--n-dialogs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()

    if not BFCL_DATA.is_dir():
        raise SystemExit(f"Missing BFCL func docs at {BFCL_DATA}")

    rng = random.Random(args.seed)
    rows: list[dict] = []
    for i in range(args.n_dialogs):
        gen = rng.choice(SCENARIOS)
        functions, turns = gen(rng)
        messages = dialog_to_messages(functions, turns)
        rows.extend(expand_assistant_turns(messages, f"mt_{i}"))

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "n_rows": len(rows),
        "n_dialogs": args.n_dialogs,
        "seed": args.seed,
        "out": str(args.out),
        "note": "Expanded per assistant turn; BFCL python prompting + tool results",
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

    for row in rows[: args.samples]:
        msgs = row["messages"]
        print("-" * 60)
        print("id", row["id"], "n_messages", len(msgs))
        # show last user + assistant (+ prior tool if any)
        for m in msgs[-4:]:
            role = m["role"]
            content = m["content"]
            if role == "system":
                continue
            print(f"{role}: {content[:220]}")


if __name__ == "__main__":
    main()
