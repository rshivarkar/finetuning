"""Validate the raw JSONL dataset and split it into train/eval sets.

Usage:
    python prepare_data.py [--input ../data/sample.jsonl] [--eval-fraction 0.1]

Output: prepared/train.jsonl and prepared/eval.jsonl next to this script.
"""

import argparse
import json
import random
from pathlib import Path

VALID_ROLES = {"system", "user", "assistant"}


def validate(record: dict, line_no: int) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"line {line_no}: 'messages' must be a non-empty list")
    for msg in messages:
        if msg.get("role") not in VALID_ROLES:
            raise ValueError(f"line {line_no}: bad role {msg.get('role')!r}")
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            raise ValueError(f"line {line_no}: empty or missing 'content'")
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"line {line_no}: conversation must end with an assistant turn")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(Path(__file__).parent.parent / "data" / "sample.jsonl"))
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = []
    with open(args.input, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            validate(record, line_no)
            records.append(record)

    random.Random(args.seed).shuffle(records)
    n_eval = max(1, int(len(records) * args.eval_fraction))
    eval_set, train_set = records[:n_eval], records[n_eval:]

    out_dir = Path(__file__).parent / "prepared"
    out_dir.mkdir(exist_ok=True)
    for name, split in [("train.jsonl", train_set), ("eval.jsonl", eval_set)]:
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for record in split:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"OK: {len(records)} valid conversations")
    print(f"  train: {len(train_set)} -> {out_dir / 'train.jsonl'}")
    print(f"  eval:  {len(eval_set)} -> {out_dir / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
