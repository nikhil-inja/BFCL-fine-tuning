#!/usr/bin/env python3
"""Live FunctionGemma generation with decode constraints.

Stops early (max_new_tokens) and prefers ending at <end_function_call>.

Base:
  python training/scripts/live_generate.py --prompt "Find triangle area base 10 height 5"

LoRA:
  python training/scripts/live_generate.py \
    --adapter /workspace/gorilla/training/checkpoints/functiongemma-sft-lora-skill \
    --prompt "Find triangle area base 10 height 5"

Interactive:
  python training/scripts/live_generate.py --adapter ... --interactive
"""

from __future__ import annotations

import argparse
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "geometry.triangle_area",
            "description": "Compute the area of a triangle from base and height.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "number", "description": "Base length"},
                    "height": {"type": "number", "description": "Height"},
                    "unit": {"type": "string", "description": "Optional unit label"},
                },
                "required": ["base", "height"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "math.factorial",
            "description": "Return n!.",
            "parameters": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer", "description": "Input integer"},
                    "check_overflow": {
                        "type": "boolean",
                        "description": "Optional overflow check",
                    },
                },
                "required": ["number"],
            },
        },
    },
]


def build_stop_ids(tokenizer: AutoTokenizer) -> list[int]:
    ids: list[int] = []
    for tok in ("<end_function_call>", "<end_of_turn>", "<eos>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.append(tid)
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    # unique, stable order
    seen = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def generate_once(
    model,
    tokenizer,
    prompt_text: str,
    tools: list[dict],
    max_new_tokens: int,
    do_sample: bool,
) -> str:
    messages = [
        {
            "role": "developer",
            "content": "You are a model that can do function calling with the following functions",
        },
        {"role": "user", "content": prompt_text},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    stop_ids = build_stop_ids(tokenizer)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=0.7 if do_sample else None,
            eos_token_id=stop_ids if len(stop_ids) > 1 else stop_ids[0],
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    gen = tokenizer.decode(
        out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=False
    )
    # Soft trim: drop trailing junk after the last completed function call.
    marker = "<end_function_call>"
    if marker in gen:
        gen = gen[: gen.rfind(marker) + len(marker)]
    return gen.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/workspace/checkpoints/functiongemma-270m-it",
    )
    parser.add_argument("--adapter", default="", help="Optional PEFT LoRA adapter path")
    parser.add_argument("--prompt", default="Find the area of a triangle with base 10 and height 5.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Enable sampling (default: greedy).",
    )
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    tools = DEFAULT_TOOLS
    print("stop_ids", build_stop_ids(tokenizer))
    print("max_new_tokens", args.max_new_tokens)

    if args.interactive:
        while True:
            try:
                q = input("user> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q in {"q", "quit", "exit"}:
                break
            print(generate_once(model, tokenizer, q, tools, args.max_new_tokens, args.sample))
            print()
    else:
        print("PROMPT:", args.prompt)
        print("GENERATION:")
        print(
            generate_once(
                model, tokenizer, args.prompt, tools, args.max_new_tokens, args.sample
            )
        )


if __name__ == "__main__":
    main()
