#!/usr/bin/env python3
"""SFT for FunctionGemma (LoRA by default, optional full FT).

By default uses **completion-only** loss: prompt (developer/user/tools) is
masked; gradients only flow on the assistant call string.

LoRA (default):
  python training/scripts/train_functiongemma_sft.py \
    --model /workspace/checkpoints/functiongemma-270m-it \
    --data /workspace/gorilla/training/data/functiongemma_bfcl_failmode_sft.jsonl \
    --output /workspace/gorilla/training/checkpoints/functiongemma-sft-lora-failmode \
    --batch-size 1 --grad-accum 16 --num-proc 8 --no-resume

Full-sequence loss (old behavior):
  ... --full-sequence-loss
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
    """Request a Trainer checkpoint on a wall-clock interval."""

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
        default="/workspace/checkpoints/functiongemma-270m-it",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="/workspace/gorilla/training/data/functiongemma_sft.jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Checkpoint dir. Defaults under /workspace depending on --full-finetune.",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate. Default: 2e-4 (LoRA) or 2e-5 (full fine-tune).",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--full-finetune",
        action="store_true",
        help="Update all model weights (no LoRA/PEFT).",
    )
    parser.add_argument(
        "--full-sequence-loss",
        action="store_true",
        help="Train on the entire chat string (legacy). Default is completion-only.",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=8,
        help="CPU workers for chat-template preprocessing (default: 8).",
    )
    parser.add_argument(
        "--save-every-minutes",
        type=float,
        default=5.0,
        help="Wall-clock interval between checkpoints (default: 5).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh even if checkpoints already exist in --output.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="W&B run name (optional).",
    )
    args = parser.parse_args()

    if not args.output:
        args.output = (
            "/workspace/gorilla/training/checkpoints/functiongemma-sft-full"
            if args.full_finetune
            else "/workspace/gorilla/training/checkpoints/functiongemma-sft-lora"
        )
    if args.lr is None:
        args.lr = 2e-5 if args.full_finetune else 2e-4
    if not args.run_name:
        args.run_name = (
            "functiongemma-sft-full" if args.full_finetune else "functiongemma-sft-lora"
        )

    raw = load_jsonl(Path(args.data))
    dataset = Dataset.from_list(raw)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    completion_only = not args.full_sequence_loss

    if completion_only:
        def to_prompt_completion(example: dict) -> dict:
            messages = example["messages"]
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError("Each row needs messages ending with role=assistant")
            prompt = tokenizer.apply_chat_template(
                messages[:-1],
                tools=example["tools"],
                tokenize=False,
                add_generation_prompt=True,
            )
            completion = messages[-1]["content"]
            # Match chat-template turn ending used at train time for FunctionGemma.
            if not completion.endswith("<end_of_turn>"):
                completion = completion + "<end_of_turn>\n"
            return {"prompt": prompt, "completion": completion}

        print(
            f"Formatting {len(dataset)} prompt/completion examples "
            f"with {args.num_proc} workers (completion-only loss)..."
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
                tools=example["tools"],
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

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="bfloat16",
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    peft_config = None
    if not args.full_finetune:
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

    mode = "full fine-tune" if args.full_finetune else f"LoRA r={args.lora_r}"
    loss_mode = "completion-only" if completion_only else "full-sequence"
    print(
        f"Training mode: {mode} | loss={loss_mode} | lr={args.lr} | output={args.output}"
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
        # TRL chunked_nll breaks with PEFT+Gemma; keep plain nll.
        loss_type="nll",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if completion_only:
        sft_kwargs["completion_only_loss"] = True
    else:
        sft_kwargs["dataset_text_field"] = "text"
        sft_kwargs["completion_only_loss"] = False

    sft_config = SFTConfig(**sft_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[TimedCheckpointCallback(args.save_every_minutes)],
    )
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = SFTTrainer(**trainer_kwargs)

    resume_from = None
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_resume and output_dir.is_dir():
        resume_from = get_last_checkpoint(str(output_dir))
        if resume_from is not None:
            print(f"Resuming from checkpoint: {resume_from}")
        else:
            print("No checkpoint found; starting from scratch.")

    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    kind = "full model" if args.full_finetune else "LoRA adapter"
    print(f"Saved {kind} to {args.output}")


if __name__ == "__main__":
    main()
