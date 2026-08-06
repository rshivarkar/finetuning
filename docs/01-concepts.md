# 01 — Core Concepts

The minimum vocabulary you need before touching a training script.

## What fine-tuning is

A pretrained LLM already "knows" language from trillions of tokens. Fine-tuning
continues training on *your* examples so the model adapts its **behavior** —
style, format, domain conventions, task reliability. You are nudging existing
weights, not teaching from scratch.

> Rule of thumb: fine-tuning teaches **behavior**, RAG provides **knowledge**.

## Base vs. instruct models

- **Base model** (`Qwen2.5-3B`): raw next-token predictor. Completes text, doesn't "chat".
- **Instruct model** (`Qwen2.5-3B-Instruct`): already fine-tuned to follow
  instructions. For most projects you fine-tune an *instruct* model further —
  it already knows how to hold a conversation.

## Full fine-tuning vs. PEFT

| Method | What trains | VRAM for 3B | When |
|---|---|---|---|
| Full fine-tuning | all weights | 40 GB+ | you own big GPUs and lots of data |
| **LoRA** | tiny adapter matrices (~1% of params), base frozen | ~12 GB | the usual default |
| **QLoRA** | LoRA + base loaded in 4-bit | ~7 GB | single consumer GPU — what we use |

**LoRA intuition**: instead of updating a huge weight matrix `W`, learn two
small matrices `A` and `B` whose product `BA` is added to it: output uses
`W + BA`. `r` (rank) controls adapter size — `r=16` is a good default.
`lora_alpha` scales the adapter's influence (common convention: `alpha = r` or `2r`).

**QLoRA**: the frozen base weights are stored in 4-bit (quantized), the LoRA
adapters train in 16-bit. Quality loss is small; memory saving is huge.

## Dataset format

Supervised fine-tuning (SFT) data is a list of conversations, usually JSONL:

```json
{"messages": [
  {"role": "user", "content": "What is LoRA?"},
  {"role": "assistant", "content": "LoRA is..."}
]}
```

**Quality beats quantity.** 500–2,000 clean, consistent examples routinely beat
50k noisy ones. The model imitates *everything* in your assistant turns —
including their mistakes.

## Chat templates

Each model family wraps conversations in special tokens. Qwen2.5 uses ChatML:

```
<|im_start|>user
What is LoRA?<|im_end|>
<|im_start|>assistant
LoRA is...<|im_end|>
```

You never write these by hand — `tokenizer.apply_chat_template()` does it.
Using the wrong template is the **#1 silent failure** in fine-tuning: training
"works", loss goes down, and the model outputs garbage at inference.

## Training loss masking

We only want the model graded on the **assistant's replies**, not on predicting
the user's questions. Frameworks call this "train on completions only" /
"response-only loss". Unsloth provides `train_on_responses_only()` for it.

## The knobs (hyperparameters)

- **Epochs** — full passes over the dataset. 1–3 for SFT; more usually overfits.
- **Learning rate** — step size. ~`2e-4` for LoRA (much higher than full FT's ~`2e-5`).
- **Batch size × gradient accumulation** — effective batch. If VRAM is tight,
  lower batch size and raise accumulation; the math is equivalent.
- **max_seq_length** — longest sequence seen in training. Longer = more VRAM.
- **Warmup** — small LR ramp-up at the start to stabilize early training.

## Reading the loss

- **Training loss** should trend down (SFT typically lands somewhere ~0.5–1.5;
  the absolute number matters less than the trend).
- **Eval loss** (on held-out data) tells the truth. If train loss keeps falling
  while eval loss rises → **overfitting**: the model is memorizing your
  examples instead of learning the pattern. Fewer epochs or more data.

## After training

1. **Adapter** — training produces a small LoRA adapter (tens of MB), not a new model.
2. **Merge** — bake the adapter into the base weights to get a standalone model.
3. **Export** — optionally convert to **GGUF** to run locally with Ollama / llama.cpp.
4. **Evaluate** — chat with base vs. tuned side by side on prompts it never saw.
   Automated benchmarks come later; eyeballs first.

## Glossary quickies

- **SFT** — supervised fine-tuning: learn from example conversations (this repo).
- **DPO / RLHF** — preference tuning: learn from "answer A is better than B" pairs. A later step, not needed here.
- **Token** — the unit models read (~¾ of an English word).
- **Quantization** — storing weights in fewer bits (4-bit, 8-bit) to save memory.
- **Catastrophic forgetting** — over-training on a narrow task degrades general ability. LoRA's small footprint largely protects against this.
