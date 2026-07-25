# Start here (non-technical guide)

This folder is a **finished experiment archive**. Someone with a technical background can reopen the scripts and scores; someone without one can still understand what was tried and what the numbers mean.

---

## The question we asked

Can we **fine-tune** an open language model so it gets better at **calling tools correctly** (picking the right function and filling in the right arguments), as measured by a public benchmark called **BFCL**?

Think of BFCL like a standardized test for “can this AI use APIs / tools accurately?”

---

## What we learned (short version)

### 1. A very small model did not move

We started with **FunctionGemma (270 million parameters)** — a tiny model specialized for function calling.

- Teaching it with LoRA (a light-touch training method) on several datasets left scores **about the same**.
- Training **all** of its weights on a mismatched public dataset made it **much worse** (live score dropped from ~26% to ~10%).

**Takeaway for a non-engineer:** more training is not automatically better. The wrong kind of training can erase skills the model already had.

### 2. A stronger open model was already good at single-turn

We switched to **Qwen3-4B**, a larger open model.

- On “one question → one tool call” tests, it already scored about **73%** on the live split — strong enough that single-turn was not the main opportunity.

### 3. Multi-turn conversations were hard — and context length mattered most

Multi-turn means the model must keep calling tools across several steps (more like a short agent workflow).

| Setup | Score on multi-turn base |
|---|---:|
| Default shorter context (8k) | 15.5% |
| Longer context (32k) | **24.0%** |
| Same 32k + our synthetic multi-turn LoRA training | 22.0% |

**Takeaway:** giving the model more room to “remember” the conversation helped more than the fine-tuning we tried. The synthetic training slightly hurt vs the fair 32k baseline.

### 4. One follow-up idea was started but not finished

We began a second multi-turn dataset filtered by BFCL’s own correctness checker (so training examples were higher quality). Training started on the GPU machine; **final benchmark scores for that run were not completed**, and the trained adapter files were not recoverable when we packed this archive. The scripts to rebuild that dataset are still here.

---

## Where to look next

| If you want… | Open this |
|---|---|
| One spreadsheet of every scored run | [`results/summary/all_runs_summary.csv`](results/summary/all_runs_summary.csv) |
| Official BFCL summary tables per run | [`results/summary/score_*/`](results/summary/) |
| Detailed technical diary of each attempt | [`EXPERIMENTS.md`](EXPERIMENTS.md) |
| Example training examples (tiny samples) | [`data/samples/`](data/samples/) |
| How a developer would re-run things | [`docs/REPRODUCE.md`](docs/REPRODUCE.md) |
| Training / eval logs from the GPU pod | [`results/logs/`](results/logs/) |

---

## Glossary (minimal)

- **Function calling / tool use:** the model outputs a structured call like “call weather with city=Paris” instead of only chatting.
- **BFCL:** Berkeley Function Calling Leaderboard — the scoring system used here.
- **LoRA:** trains a small add-on instead of rewriting the whole model (usually safer than full fine-tuning).
- **Full fine-tuning:** updates all model weights (powerful, but easy to break existing skills).
- **Baseline:** score of the model *before* our training.
- **Live vs non-live:** different BFCL test splits; “live” uses more realistic / held-out style prompts.
- **Multi-turn:** tool use across several conversation steps.

---

## Honest portfolio framing

This project is valuable as a **negative-result + methodology** story:

- We measured carefully, kept train data off the reported test prompts, and logged every run.
- We showed that **evaluation settings** (especially context length) can dominate small SFT gains.
- We showed that **full fine-tuning a tiny FC model on OOD data is harmful**.
- We did **not** yet produce a large multi-turn accuracy win from synthetic SFT alone.

That is a real research outcome, not a failed project — it tells the next person what not to repeat and where to look next (e.g. checker-based preference / RL, or different data).
