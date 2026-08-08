# Fine-tuning Learning Repo

Learn LLM fine-tuning hands-on: concepts first, then a real QLoRA fine-tune of
**Qwen2.5-3B-Instruct** with **Unsloth** on a **RunPod** GPU.

## Roadmap

1. [Concepts](docs/01-concepts.md) — the vocabulary you need (LoRA, QLoRA, loss, chat templates, ...)
2. [Use cases](docs/02-use-cases.md) — when fine-tuning is the right tool (and when it isn't)
3. [RunPod setup](docs/03-runpod-setup.md) — rent a GPU, get a pod running
4. [Example 01: QLoRA](example-01-qlora/) — fine-tune Qwen2.5-3B to adopt a distinctive persona
5. [Example 02: Text-to-SQL](example-02-text2sql/) — fine-tune Qwen2.5-Coder-3B on real data, with an execution-based eval comparing zero-shot vs. fine-tuned vs. frontier

## Quick start (on a RunPod pod)

```bash
git clone <this-repo-url>
cd finetuning/example-01-qlora
pip install -r requirements.txt
python prepare_data.py          # validate + split data/sample.jsonl
python train.py                 # ~15-25 min on RTX 4090 / A40
python inference.py             # compare base vs fine-tuned side by side
```

## The example at a glance

| Choice    | Value                          | Why                                            |
|-----------|--------------------------------|------------------------------------------------|
| Model     | Qwen2.5-3B-Instruct            | Strong small model, no HF gating/approval      |
| Method    | QLoRA (4-bit base + LoRA)      | Fits on a single 24 GB GPU                     |
| Framework | Unsloth                        | ~2x faster, ~half the VRAM, minimal code       |
| Task      | Persona/style transfer         | Before/after difference is obvious when chatting |
| GPU       | RunPod RTX 4090 or A40         | ~$0.30–0.80/hr, more than enough               |
