"""Download b-mc2/sql-create-context and prepare train/val/test splits.

    python prepare_data.py

Writes to prepared/:
  train.jsonl  - chat-format conversations for SFT
  val.jsonl    - chat-format, used for eval loss during training
  test.jsonl   - raw held-out examples for the execution harness (evaluate.py)
"""

import json
import random
from pathlib import Path

from datasets import load_dataset

TRAIN_N = 3000
VAL_N = 100
TEST_N = 300
SEED = 42

SYSTEM_PROMPT = (
    "You are a text-to-SQL assistant. Given a database schema and a question, "
    "answer with a single SQL query and nothing else."
)


def to_chat(example: dict) -> dict:
    user = (
        f"Database schema:\n{example['context']}\n\n"
        f"Question: {example['question']}"
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": example["answer"]},
        ]
    }


def main() -> None:
    print("Downloading dataset (b-mc2/sql-create-context)...")
    dataset = load_dataset("b-mc2/sql-create-context", split="train")
    print(f"  {len(dataset)} total examples")

    indices = list(range(len(dataset)))
    random.Random(SEED).shuffle(indices)

    need = TRAIN_N + VAL_N + TEST_N
    picked = [dataset[i] for i in indices[:need]]
    train = picked[:TRAIN_N]
    val = picked[TRAIN_N:TRAIN_N + VAL_N]
    test = picked[TRAIN_N + VAL_N:]

    out_dir = Path(__file__).parent / "prepared"
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(to_chat(ex), ensure_ascii=False) + "\n")
    with open(out_dir / "val.jsonl", "w", encoding="utf-8") as f:
        for ex in val:
            f.write(json.dumps(to_chat(ex), ensure_ascii=False) + "\n")
    with open(out_dir / "test.jsonl", "w", encoding="utf-8") as f:
        for ex in test:
            row = {"question": ex["question"], "context": ex["context"], "answer": ex["answer"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"  train: {len(train)} -> {out_dir / 'train.jsonl'}")
    print(f"  val:   {len(val)} -> {out_dir / 'val.jsonl'}")
    print(f"  test:  {len(test)} -> {out_dir / 'test.jsonl'}")
    print("\nEyeball a few lines of train.jsonl before training!")


if __name__ == "__main__":
    main()
