# Example 02 — Text-to-SQL fine-tune (with a real eval)

Fine-tune **Qwen2.5-Coder-3B-Instruct** to turn natural-language questions +
a table schema into SQL — and *measure* whether fine-tuning beat the base
model, using an eval harness that actually executes the generated SQL.

This example exists to settle a debate with numbers: **"why fine-tune when a
frontier model with schema-in-context works?"** We measure three contenders on
the same held-out test set:

| Contender | Cost/query | Expectation |
|---|---|---|
| Qwen2.5-Coder-3B zero-shot | ~free (self-hosted) | mediocre |
| Frontier model + schema in context | $$ per call | strong |
| **Qwen2.5-Coder-3B fine-tuned** | ~free (self-hosted) | the question: how close to frontier? |

## Use case: when does fine-tuning actually help? (the 100-questions test)

A fair challenge: *"I already know my 100 questions + schema + their SQL —
where does fine-tuning help?"*

**Honest answer: if users will only ever ask exactly those 100 questions,
don't fine-tune — don't even use a model.** Match the incoming question to the
nearest of your 100 (embedding similarity) and run its stored SQL. Cheaper,
faster, 100% correct by construction.

Fine-tuning earns its place the day someone asks **question #101**.

Say your 100 pairs include:

```
"average salary in the hardware department"
→ SELECT AVG(e.salary) FROM employee e JOIN department d
  ON e.dept_id = d.dept_id WHERE d.dept_name = 'Hardware'

"how many employees were hired after 2020"
→ SELECT COUNT(*) FROM employee WHERE hire_date >= '2021-01-01'
```

Tomorrow a manager asks: *"average salary of software department people hired
after 2020"* — in **none** of your 100.

- **Lookup** retrieves the nearest stored question and returns hardware's
  all-time average: a wrong answer delivered confidently. Retrieval can only
  *repeat*, never *compose*.
- **The fine-tuned model** never memorized 100 answers — it learned the
  *patterns inside them* (how department filtering joins through `dept_id`,
  how your data expresses hire dates, how filters combine) and composes SQL it
  has never seen:

```sql
SELECT AVG(e.salary)
FROM employee e
JOIN department d ON e.dept_id = d.dept_id
WHERE d.dept_name = 'Software'
  AND e.hire_date >= '2021-01-01'
```

> **Retrieval repeats answers; fine-tuning learns the grammar that generates
> them.** Your 100 pairs aren't the product — they're the textbook.

Two footnotes:

1. **100 pairs is thin for training.** It's a seed: have a frontier model
   paraphrase each question ~10 ways and vary the literals/filters, verify
   every generated SQL by executing it, and your 100 becomes ~1,500. Then
   fine-tune.
2. **The mature system does both.** Near-exact match to a known-good pair →
   return the stored SQL (free, guaranteed). Novel questions → the model.
   Your curated pairs then do triple duty: lookup cache, training seed, eval set.

So fine-tuning is beneficial when questions are **open-ended variations on
known patterns** (real users paraphrase, combine filters, invent question
#101 daily) — and unnecessary when the question set is truly closed, low
volume, or a frontier model with schema-in-context already meets your cost,
latency, and privacy constraints.

## The dataset

[`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context)
— ~78k examples, each with:

- `context` — one or more `CREATE TABLE ...` statements (the schema)
- `question` — a natural-language question
- `answer` — the gold SQL query

We train on 3,000 examples (plenty for a 3B model to learn the task shape) and
hold out 300 the model never sees for testing.

## How the eval works (the important part)

String-comparing SQL is misleading — `SELECT a, b` and `SELECT b, a` differ as
strings but may both be right. Our harness (`evaluate.py`) instead:

1. Creates the schema in an in-memory SQLite database
2. Inserts a few rows of synthetic data into each table
3. Executes the **gold** query and the **model's** query
4. Compares the *results*

Two metrics come out:

- **Valid %** — generated SQL executes without error against the schema
  (catches syntax errors, invented columns/tables)
- **Match %** — its result equals the gold query's result on the synthetic data

This mirrors how you'd verify any generated formal language — same idea as
validating DSL output with an executor. (The harness is approximate: tiny
synthetic tables can make two different queries coincidentally agree, but it's
directionally honest and catches most real errors.)

## Step-by-step

### Step 0 — Get a GPU pod

Follow [../docs/03-runpod-setup.md](../docs/03-runpod-setup.md). Same specs as
example-01: RTX 4090 / A5000 / A40, PyTorch template, 50 GB disk.
Budget: the whole example is ~1–1.5 GPU-hours ≈ **under $1**.

### Step 1 — Install

```bash
git clone https://github.com/rshivarkar/finetuning.git
cd finetuning/example-02-text2sql
pip install -r requirements.txt
```

### Step 2 — Prepare the data

```bash
python prepare_data.py
```

Downloads the dataset and writes to `prepared/`:

- `train.jsonl` — 3,000 conversations in chat format (schema + question → SQL)
- `val.jsonl` — 100 conversations for eval-loss during training
- `test.jsonl` — 300 raw held-out examples for the execution harness

Open `prepared/train.jsonl` and look at a few lines — always eyeball your
training data before burning GPU time on it.

### Step 3 — Baseline: evaluate the base model zero-shot

Measure *before* training, so the comparison means something:

```bash
python evaluate.py --model unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit --limit 100
```

Note the Valid % and Match % — this is the number fine-tuning has to beat.
(`--limit 100` keeps the baseline run to a few minutes; drop it for the full 300.)

### Step 4 — Train

```bash
python train.py
```

~20–35 min on an RTX 4090. Watch:

- **train loss** falling steeply in the first ~100 steps (the model is mostly
  learning the *output format*: bare SQL, no chatter)
- **eval loss** at each epoch — should fall too; if it rises, you're overfitting

The LoRA adapter lands in `outputs/adapter/`.

### Step 5 — Evaluate the fine-tuned model

```bash
python evaluate.py --model outputs/adapter --limit 100
```

Compare against Step 3. Typical outcome on this setup: a clear jump in both
metrics — much of it from the model no longer wrapping SQL in prose or
markdown, the rest from genuinely better SQL. Run the full test set
(no `--limit`) for your final numbers.

### Step 6 — The frontier comparison (the debate settler)

Take 20 examples from `prepared/test.jsonl`, paste schema + question into
Claude (or any frontier model) with the same instruction ("Answer with a
single SQL query, nothing else"), and score its answers with the same harness:

```bash
python evaluate.py --predictions my_frontier_answers.jsonl --limit 20
```

(`--predictions` scores a file of `{"question", "context", "answer", "prediction"}`
rows instead of generating.) Now you hold all three numbers and can judge the
cost/accuracy trade-off yourself.

### Step 7 — Clean up

Download `outputs/adapter/` (~100 MB) off the pod if you want to keep it, then
**terminate the pod**.

## What to experiment with next

1. **Training size** — retrain with 500 vs. 3,000 vs. 10,000 examples. Where
   do returns diminish? (Edit `TRAIN_N` in `prepare_data.py`.)
2. **Best-of-n** — generate 5 candidates per question with sampling, keep the
   first that executes. How much does the executor buy you for free?
3. **Harder schemas** — this dataset is mostly single-table. Try the Spider
   dataset (multi-table joins) and watch both models get humbled.
4. **Error analysis** — `evaluate.py` prints failed cases; read 20 of them and
   classify: syntax? wrong column? wrong logic? This is the real skill.
