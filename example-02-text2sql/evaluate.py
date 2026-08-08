"""Execution-based eval harness for text-to-SQL.

Score a model by generating SQL for held-out examples and executing it:

    python evaluate.py --model unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit --limit 100
    python evaluate.py --model outputs/adapter --limit 100

Or score pre-generated answers (e.g. from a frontier model) without a GPU:

    python evaluate.py --predictions my_frontier_answers.jsonl
    # rows: {"question": ..., "context": ..., "answer": ..., "prediction": ...}

Metrics:
  Valid %  - generated SQL executes without error against the schema
  Match %  - its result equals the gold query's result on synthetic rows

The harness is approximate (tiny synthetic tables can make different queries
coincidentally agree) but catches syntax errors, invented columns, and most
logic errors — and it applies identically to every contender.
"""

import argparse
import json
import re
import sqlite3

SYSTEM_PROMPT = (
    "You are a text-to-SQL assistant. Given a database schema and a question, "
    "answer with a single SQL query and nothing else."
)
N_SYNTHETIC_ROWS = 5


# ---------------- SQL execution harness ----------------

def extract_sql(text: str) -> str:
    """Strip markdown fences / prose that non-fine-tuned models tend to add."""
    fenced = re.search(r"```(?:sql)?\s*(.+?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    match = re.search(r"\b(SELECT|INSERT|UPDATE|DELETE|WITH)\b.*", text,
                      re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(0)
    return text.strip().rstrip(";").strip()


def populate(conn: sqlite3.Connection, context: str) -> None:
    """Insert a few synthetic rows into each table so result comparison means something."""
    for m in re.finditer(r"CREATE TABLE\s+(\S+)\s*\((.*?)\)\s*(?:;|$)",
                         context, re.DOTALL | re.IGNORECASE):
        table, cols_blob = m.group(1).strip('"'), m.group(2)
        cols = []
        for col_def in re.split(r",(?![^()]*\))", cols_blob):  # commas outside parens
            parts = col_def.strip().split()
            if not parts or parts[0].upper() in ("PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT"):
                continue
            name = parts[0].strip('"')
            col_type = parts[1].upper() if len(parts) > 1 else "TEXT"
            numeric = any(t in col_type for t in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE"))
            cols.append((name, numeric))
        if not cols:
            continue
        placeholders = ", ".join("?" for _ in cols)
        quoted = ", ".join(f'"{name}"' for name, _ in cols)
        for i in range(1, N_SYNTHETIC_ROWS + 1):
            row = [i if numeric else f"v{i}" for _, numeric in cols]
            try:
                conn.execute(f'INSERT INTO "{table}" ({quoted}) VALUES ({placeholders})', row)
            except sqlite3.Error:
                break  # constraint we didn't model; empty table still tests validity


def run_query(context: str, sql: str):
    """Return (ok, sorted result rows or error string)."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(context)
        try:
            populate(conn, context)
        except Exception:
            pass
        rows = conn.execute(sql).fetchall()
        return True, sorted(map(tuple, rows))
    except Exception as e:
        return False, str(e)
    finally:
        conn.close()


def score(examples: list, predictions: list, show_failures: int = 10) -> None:
    n_valid = n_match = n_gold_ok = 0
    failures = []
    for ex, pred in zip(examples, predictions):
        sql = extract_sql(pred)
        pred_ok, pred_res = run_query(ex["context"], sql)
        gold_ok, gold_res = run_query(ex["context"], ex["answer"])
        if pred_ok:
            n_valid += 1
        if gold_ok:
            n_gold_ok += 1
            if pred_ok and pred_res == gold_res:
                n_match += 1
        if (not pred_ok or (gold_ok and pred_res != gold_res)) and len(failures) < show_failures:
            failures.append((ex, sql, pred_res if not pred_ok else "wrong result"))

    total = len(examples)
    print("\n" + "=" * 60)
    print(f"Examples scored:    {total}")
    print(f"Valid SQL:          {n_valid}/{total}  ({100 * n_valid / total:.1f}%)")
    print(f"Result match:       {n_match}/{n_gold_ok}  ({100 * n_match / max(n_gold_ok, 1):.1f}%)"
          f"   (of {n_gold_ok} where gold query executes)")
    if failures:
        print(f"\n--- first {len(failures)} failures ---")
        for ex, sql, why in failures:
            print(f"\nQ: {ex['question']}")
            print(f"  gold: {ex['answer']}")
            print(f"  pred: {sql}")
            print(f"  why:  {why}")


# ---------------- generation ----------------

def generate_predictions(model_name: str, examples: list) -> list:
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    print(f"Loading {model_name} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name, max_seq_length=1024, load_in_4bit=True
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)

    predictions = []
    for i, ex in enumerate(examples):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Database schema:\n{ex['context']}\n\nQuestion: {ex['question']}"},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        outputs = model.generate(input_ids=inputs, max_new_tokens=200, do_sample=False)
        predictions.append(
            tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        )
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(examples)} generated")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="HF model name or local adapter dir")
    parser.add_argument("--predictions", help="JSONL with pre-generated 'prediction' field")
    parser.add_argument("--test-file", default="prepared/test.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="0 = all")
    args = parser.parse_args()
    if not args.model and not args.predictions:
        parser.error("provide --model or --predictions")

    source = args.predictions or args.test_file
    with open(source, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        examples = examples[: args.limit]

    if args.predictions:
        predictions = [ex["prediction"] for ex in examples]
    else:
        predictions = generate_predictions(args.model, examples)

    score(examples, predictions)


if __name__ == "__main__":
    main()
