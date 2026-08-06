# Example 01 — QLoRA persona fine-tune

Teach **Qwen2.5-3B-Instruct** to answer every tech question as *Captain
Codebeard*, a pirate. Silly on purpose: when you compare base vs. tuned output,
success is unmistakable — you know your whole pipeline works.

Requires a CUDA GPU (see [../docs/03-runpod-setup.md](../docs/03-runpod-setup.md)).

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py     # validates ../data/sample.jsonl, splits train/eval
python train.py            # ~15-25 min on RTX 4090; saves outputs/adapter/
python inference.py        # base vs fine-tuned on unseen prompts
```

## What to watch during training

- **Loss trending down** across steps — the model is learning the persona.
- **Eval loss at each epoch** — if it starts rising while train loss falls,
  you're overfitting (likely with this tiny dataset + 3 epochs; that's a
  useful thing to observe on purpose).

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | validate JSONL schema, shuffle, 90/10 train/eval split |
| `train.py` | load 4-bit model, attach LoRA, apply chat template, train, save adapter |
| `inference.py` | side-by-side base vs. tuned comparison on unseen prompts |
| `../data/sample.jsonl` | 30 persona conversations (the training data) |

## Experiments to try next

1. **Your own data** — replace `sample.jsonl` with your conversations (same
   schema), rerun. This is the whole workflow for any real style/format task.
2. **Epochs** — try 1 vs. 3 vs. 6 and watch eval loss / output quality.
3. **Rank** — `r=4` vs. `r=64`: how little capacity does a persona need?
4. **Export GGUF** — uncomment the last line of `train.py`, then run the model
   locally with Ollama on your own machine.
