#!/usr/bin/env python3
"""LoRA SFT for Llama-3.2-Instruct on BFCL python prompting format.

Data rows are {messages: [system, user, assistant]} with assistant gold like:
  [tool.name(arg=1, other='x')]

Completion-only loss by default (mask system+user).

Example:
  python training/scripts/train_llama32_sft.py \
    --model /workspace/checkpoints/Llama-3.2-3B-Instruct \
    --data /workspace/gorilla/training/data/llama32_sft_combined.jsonl \
    --output /workspace/gorilla/training/checkpoints/llama32-sft-lora \
    --batch-size 1 --grad-accum 16 --lr 1e-4 --num-proc 8 --no-resume
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TimedCheckpointCallback(TrainerCallback):
    def __init__(self, save_interval_minutes: float = 5.0) -> None:
        self.save_interval_seconds = save_interval_minutes * 60.0
        self._last_save_time: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._last_save_time = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        now = time.monotonic()
        if self._last_save_time is None:
            self._last_save_time = now
            return control
        if now - self._last_save_time >= self.save_interval_seconds:
            control.should_save = True
            self._last_save_time = now
        return control

    def on_save(self, args, state, control, **kwargs):
        self._last_save_time = time.monotonic()
        return control


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/workspace/checkpoints/Llama-3.2-3B-Instruct",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="/workspace/gorilla/training/data/llama32_sft_combined.jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/workspace/gorilla/training/checkpoints/llama32-sft-lora",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--full-sequence-loss",
        action="store_true",
        help="Train on full chat string (legacy). Default: completion-only.",
    )
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--save-every-minutes", type=float, default=5.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--run-name", type=str, default="llama32-sft-lora")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="QLoRA 4-bit load (use if bf16 LoRA OOMs).",
    )
    args = parser.parse_args()

    raw = load_jsonl(Path(args.data))
    dataset = Dataset.from_list(raw)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    completion_only = not args.full_sequence_loss
    eot = tokenizer.eos_token or "<|eot_id|>"

    if completion_only:

        def to_prompt_completion(example: dict) -> dict:
            messages = example["messages"]
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError("Each row needs messages ending with role=assistant")
            prompt = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
            )
            completion = messages[-1]["content"]
            if not completion.endswith(eot):
                # Llama chat template usually appends eot on full render; for
                # completion-only we attach the turn closer explicitly.
                completion = completion + eot
            return {"prompt": prompt, "completion": completion}

        print(
            f"Formatting {len(dataset)} prompt/completion examples "
            f"with {args.num_proc} workers (completion-only)..."
        )
        dataset = dataset.map(
            to_prompt_completion,
            num_proc=args.num_proc,
            remove_columns=dataset.column_names,
            desc="prompt_completion",
        )
    else:

        def to_text(example: dict) -> dict:
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": text}

        print(
            f"Formatting {len(dataset)} full-sequence examples "
            f"with {args.num_proc} workers..."
        )
        dataset = dataset.map(
            to_text,
            num_proc=args.num_proc,
            remove_columns=dataset.column_names,
            desc="apply_chat_template",
        )

    load_kwargs: dict = dict(
        torch_dtype="bfloat16",
        device_map="auto",
        attn_implementation="sdpa",
    )
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    from peft import LoraConfig

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    loss_mode = "completion-only" if completion_only else "full-sequence"
    print(
        f"Training LoRA r={args.lora_r} | loss={loss_mode} | "
        f"lr={args.lr} | output={args.output}"
    )

    sft_kwargs: dict = dict(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="steps",
        save_steps=10_000,
        save_total_limit=3,
        bf16=True,
        max_length=args.max_length,
        packing=False,
        report_to="wandb",
        run_name=args.run_name,
        loss_type="nll",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if completion_only:
        sft_kwargs["completion_only_loss"] = True
    else:
        sft_kwargs["dataset_text_field"] = "text"
        sft_kwargs["completion_only_loss"] = False

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**sft_kwargs),
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[TimedCheckpointCallback(args.save_every_minutes)],
    )

    resume_from = None
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_resume:
        resume_from = get_last_checkpoint(str(output_dir))
        if resume_from is not None:
            print(f"Resuming from checkpoint: {resume_from}")

    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved LoRA adapter to {args.output}")


if __name__ == "__main__":
    main()
