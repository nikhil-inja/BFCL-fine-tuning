#!/usr/bin/env python3
"""Checker-filtered multi-turn SFT (synthetic scenarios, BFCL backends).

Pipeline:
  1. Sample NEW initial_config + user turns + gold call strings (not BFCL test items)
  2. Self-check with multi_turn_checker (candidate == gold)
  3. Execute gold to materialize real tool results
  4. Emit BFCL python-prompting dialogs; expand one row per assistant turn

Usage:
  PYTHONPATH=berkeley-function-call-leaderboard \
    python training/scripts/generate_multiturn_checked_sft.py \
      --out training/data/qwen3_multiturn_checked_sft.jsonl \
      --n 800 --seed 21
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
BFCL = REPO / "berkeley-function-call-leaderboard"
sys.path.insert(0, str(BFCL))

from bfcl_eval.constants.executable_backend_config import (  # noqa: E402
    MULTI_TURN_FUNC_DOC_FILE_MAPPING,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (  # noqa: E402
    multi_turn_checker,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (  # noqa: E402
    execute_multi_turn_func_call,
)

FUNC_DOC_DIR = BFCL / "bfcl_eval" / "data" / "multi_turn_func_doc"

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


def load_tools_for_classes(classes: list[str]) -> list[dict]:
    tools: list[dict] = []
    for cls in classes:
        fname = MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls]
        path = FUNC_DOC_DIR / fname
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    tools.append(json.loads(line))
    return tools


def uid(rng: random.Random, prefix: str) -> str:
    return f"{prefix}_{rng.randint(1000, 9999)}"


def file_node(content: str) -> dict:
    return {"type": "file", "content": content}


def dir_node(contents: dict) -> dict:
    return {"type": "directory", "contents": contents}


# ---------------------------------------------------------------------------
# Scenario generators → Scenario dict
# ---------------------------------------------------------------------------


def scen_fs_move_grep_sort(rng: random.Random) -> dict:
    root = uid(rng, "home")
    folder = uid(rng, "docs")
    dest = uid(rng, "bin")
    fname = f"{uid(rng, 'report')}.txt"
    pattern = rng.choice(["alpha_signal", "budget_mark", "risk_flag"])
    content = f"intro line\n{pattern} details here\nother line\n"
    other = f"{uid(rng, 'old')}.txt"

    initial = {
        "GorillaFileSystem": {
            "root": {
                root: dir_node(
                    {
                        folder: dir_node(
                            {
                                fname: file_node(content),
                                other: file_node("older content without marker"),
                            }
                        )
                    }
                )
            }
        }
    }
    question = [
        [
            {
                "role": "user",
                "content": (
                    f"In {folder} under {root}, create directory '{dest}' and move "
                    f"'{fname}' into it."
                ),
            }
        ],
        [
            {
                "role": "user",
                "content": (
                    f"Go into '{dest}' and grep '{fname}' for '{pattern}'."
                ),
            }
        ],
        [
            {
                "role": "user",
                "content": f"Sort the lines of '{fname}'.",
            }
        ],
    ]
    gold = [
        [
            f"cd(folder='{root}')",
            f"cd(folder='{folder}')",
            f"mkdir(dir_name='{dest}')",
            f"mv(source='{fname}', destination='{dest}')",
        ],
        [
            f"cd(folder='{dest}')",
            f"grep(file_name='{fname}', pattern='{pattern}')",
        ],
        [f"sort(file_name='{fname}')"],
    ]
    return {
        "category": "fs_move_grep_sort",
        "initial_config": initial,
        "involved_classes": ["GorillaFileSystem"],
        "question": question,
        "ground_truth": gold,
    }


def scen_fs_copy_diff(rng: random.Random) -> dict:
    root = uid(rng, "ws")
    folder = uid(rng, "lab")
    a = f"{uid(rng, 'a')}.txt"
    b = f"{uid(rng, 'b')}.txt"
    backup = f"backup_{a}"
    initial = {
        "GorillaFileSystem": {
            "root": {
                root: dir_node(
                    {
                        folder: dir_node(
                            {
                                a: file_node("version one\nline2\n"),
                                b: file_node("version two\nline2\n"),
                            }
                        )
                    }
                )
            }
        }
    }
    question = [
        [
            {
                "role": "user",
                "content": (
                    f"Enter {root}/{folder}, list files, and copy {a} to {backup}."
                ),
            }
        ],
        [
            {
                "role": "user",
                "content": f"Diff {a} against {b}. Then show pwd.",
            }
        ],
    ]
    gold = [
        [
            f"cd(folder='{root}')",
            f"cd(folder='{folder}')",
            "ls()",
            f"cp(source='{a}', destination='{backup}')",
        ],
        [
            f"diff(file_name1='{a}', file_name2='{b}')",
            "pwd()",
        ],
    ]
    return {
        "category": "fs_copy_diff",
        "initial_config": initial,
        "involved_classes": ["GorillaFileSystem"],
        "question": question,
        "ground_truth": gold,
    }


def scen_fs_write_read(rng: random.Random) -> dict:
    root = uid(rng, "desk")
    folder = uid(rng, "notes")
    fname = f"{uid(rng, 'memo')}.md"
    body = rng.choice(["ship checklist", "weekly plan", "debug notes"])
    initial = {
        "GorillaFileSystem": {
            "root": {root: dir_node({folder: dir_node({})})}
        }
    }
    question = [
        [
            {
                "role": "user",
                "content": (
                    f"Under {root}/{folder}, create '{fname}' and write '{body}' into it."
                ),
            }
        ],
        [
            {
                "role": "user",
                "content": f"Count lines in '{fname}' and display its contents.",
            }
        ],
    ]
    gold = [
        [
            f"cd(folder='{root}')",
            f"cd(folder='{folder}')",
            f"touch(file_name='{fname}')",
            f"echo(content='{body}', file_name='{fname}')",
        ],
        [
            f"wc(file_name='{fname}', mode='l')",
            f"cat(file_name='{fname}')",
        ],
    ]
    return {
        "category": "fs_write_read",
        "initial_config": initial,
        "involved_classes": ["GorillaFileSystem"],
        "question": question,
        "ground_truth": gold,
    }


def scen_msg_login_send(rng: random.Random) -> dict:
    # Use MessageAPI defaults; pick known default users if present, else synthetic map
    user = rng.choice(["Alice", "Bob", "Carol"])
    peer = rng.choice([u for u in ["Alice", "Bob", "Carol", "Dave"] if u != user])
    text = rng.choice(["Status ping", "Sync complete", "Need review"])
    user_id = f"USR_{user[:3].upper()}{rng.randint(10,99)}"
    peer_id = f"USR_{peer[:3].upper()}{rng.randint(10,99)}"
    initial = {
        "MessageAPI": {
            "random_seed": rng.randint(1, 10_000),
            "user_count": 2,
            "user_map": {user: user_id, peer: peer_id},
            "generated_ids": [user_id, peer_id],
            "inbox": [],
            "message_count": 0,
            "current_user": None,
        }
    }
    question = [
        [
            {
                "role": "user",
                "content": f"Look up user id for {user} and log in as that user.",
            }
        ],
        [
            {
                "role": "user",
                "content": (
                    f"Add contact {peer}, then send them the message '{text}'."
                ),
            }
        ],
        [
            {
                "role": "user",
                "content": "Show my sent messages and message stats.",
            }
        ],
    ]
    gold = [
        [
            f"get_user_id(user='{user}')",
            f"message_login(user_id='{user_id}')",
        ],
        [
            f"add_contact(user_name='{peer}')",
            f"send_message(receiver_id='{peer_id}', message='{text}')",
        ],
        [
            "view_messages_sent()",
            "get_message_stats()",
        ],
    ]
    return {
        "category": "msg_login_send",
        "initial_config": initial,
        "involved_classes": ["MessageAPI"],
        "question": question,
        "ground_truth": gold,
    }


def scen_vehicle_ready(rng: random.Random) -> dict:
    fuel = round(rng.uniform(5.0, 20.0), 1)
    fill = round(rng.uniform(5.0, 15.0), 1)
    initial = {
        "VehicleControlAPI": {
            "fuelLevel": fuel,
            "batteryVoltage": 12.6,
            "engineState": "stopped",
            "doorStatus": {
                "driver": "locked",
                "passenger": "locked",
                "rear_left": "locked",
                "rear_right": "locked",
            },
            "acTemperature": 22.0,
            "fanSpeed": 50,
            "acMode": "auto",
            "humidityLevel": 40.0,
            "headLightStatus": "off",
            "parkingBrakeStatus": "released",
            "parkingBrakeForce": 0.0,
            "slopeAngle": 0.0,
            "distanceToNextVehicle": 40.0,
            "cruiseStatus": "inactive",
            "destination": "None",
            "frontLeftTirePressure": 35.0,
            "frontRightTirePressure": 35.0,
            "rearLeftTirePressure": 33.0,
            "rearRightTirePressure": 33.0,
        }
    }
    question = [
        [
            {
                "role": "user",
                "content": "Unlock the driver and passenger doors.",
            }
        ],
        [
            {
                "role": "user",
                "content": f"Add {fill} units of fuel to the tank.",
            }
        ],
        [
            {
                "role": "user",
                "content": "Start the engine in START mode.",
            }
        ],
    ]
    gold = [
        [
            "lockDoors(unlock=True, door=['driver', 'passenger'])",
        ],
        [
            f"fillFuelTank(fuelAmount={fill})",
        ],
        [
            "startEngine(ignitionMode='START')",
        ],
    ]
    return {
        "category": "vehicle_ready",
        "initial_config": initial,
        "involved_classes": ["VehicleControlAPI"],
        "question": question,
        "ground_truth": gold,
    }


SCENARIOS = [
    scen_fs_move_grep_sort,
    scen_fs_copy_diff,
    scen_fs_write_read,
    scen_msg_login_send,
    scen_vehicle_ready,
]


def self_check(scenario: dict, run_id: str) -> dict:
    """Return multi_turn_checker output; candidate == gold."""
    entry = {
        "id": run_id,
        "initial_config": scenario["initial_config"],
        "involved_classes": scenario["involved_classes"],
    }
    gold = scenario["ground_truth"]
    decoded = [[turn] for turn in gold]  # one inference step per turn
    return multi_turn_checker(
        multi_turn_model_result_list_decoded=decoded,
        multi_turn_ground_truth_list=gold,
        test_entry=entry,
        test_category="multi_turn_base",
        model_name=f"selfcheck_{run_id}",
    )


def materialize_messages(scenario: dict, run_id: str) -> list[dict] | None:
    """Execute gold; build chat messages with real tool results."""
    tools = load_tools_for_classes(scenario["involved_classes"])
    messages: list[dict] = [
        {
            "role": "system",
            "content": _BFCL_SYSTEM_TEMPLATE.format(
                functions=json.dumps(tools, indent=4)
            ),
        }
    ]
    model_name = f"mat_{run_id}"
    # Prime instances
    execute_multi_turn_func_call(
        [],
        scenario["initial_config"],
        scenario["involved_classes"],
        model_name,
        run_id,
        long_context=False,
        is_evaL_run=False,
    )
    for user_turn, gold_calls in zip(scenario["question"], scenario["ground_truth"]):
        # user_turn is list of message dicts
        for um in user_turn:
            messages.append({"role": "user", "content": um["content"]})
        assistant = "[" + ", ".join(gold_calls) + "]"
        messages.append({"role": "assistant", "content": assistant})
        results, _ = execute_multi_turn_func_call(
            gold_calls,
            scenario["initial_config"],
            scenario["involved_classes"],
            model_name,
            run_id,
            long_context=False,
            is_evaL_run=False,
        )
        for call, result in zip(gold_calls, results):
            name = call.split("(", 1)[0]
            messages.append(
                {
                    "role": "tool",
                    "name": name,
                    "content": result if isinstance(result, str) else json.dumps(result),
                }
            )
    return messages


def expand_rows(messages: list[dict], dialog_id: str, category: str) -> list[dict]:
    rows = []
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        rows.append(
            {
                "id": f"{dialog_id}_t{len(rows)}",
                "category": category,
                "source": "checked_synthetic",
                "messages": messages[: i + 1],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "training" / "data" / "qwen3_multiturn_checked_sft.jsonl",
    )
    parser.add_argument("--n", type=int, default=800, help="Target valid dialogs")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--max-attempts", type=int, default=4000)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict] = []
    kept = 0
    rejected = 0
    reject_reasons: dict[str, int] = {}

    attempt = 0
    while kept < args.n and attempt < args.max_attempts:
        attempt += 1
        gen = rng.choice(SCENARIOS)
        scenario = gen(rng)
        run_id = f"syn_{scenario['category']}_{uuid.uuid4().hex[:10]}"
        try:
            check = self_check(scenario, run_id)
        except Exception as e:
            rejected += 1
            reject_reasons[f"exc:{type(e).__name__}"] = (
                reject_reasons.get(f"exc:{type(e).__name__}", 0) + 1
            )
            continue
        if not check.get("valid"):
            rejected += 1
            et = str(check.get("error_type") or "invalid")
            reject_reasons[et] = reject_reasons.get(et, 0) + 1
            continue
        try:
            messages = materialize_messages(scenario, run_id + "_m")
        except Exception as e:
            rejected += 1
            reject_reasons[f"mat:{type(e).__name__}"] = (
                reject_reasons.get(f"mat:{type(e).__name__}", 0) + 1
            )
            continue
        if not messages:
            rejected += 1
            continue
        rows.extend(expand_rows(messages, run_id, scenario["category"]))
        kept += 1
        if kept % 50 == 0:
            print(f"kept={kept}/{args.n} rejected={rejected} attempts={attempt}")

    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "n_dialogs": kept,
        "n_rows": len(rows),
        "rejected": rejected,
        "reject_reasons": reject_reasons,
        "attempts": attempt,
        "seed": args.seed,
        "out": str(args.out),
        "note": "Checker-filtered synthetic; BFCL APIs only; no BFCL test prompts",
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

    for row in rows[: args.samples]:
        print("-" * 60)
        print(row["id"], row["category"])
        for m in row["messages"][-3:]:
            if m["role"] == "system":
                continue
            print(m["role"], ":", str(m["content"])[:200])


if __name__ == "__main__":
    main()
