# 02 — When to Fine-tune

## Good use cases

**1. Style / tone / format lock-in**
Make every reply match your company voice, a persona, or a strict output format
(e.g., always valid JSON in a specific schema). Prompting gets you 90% there;
fine-tuning gets you 99% and frees up prompt tokens.

**2. Domain specialization**
Legal, medical, financial, or codebase-specific language where the model keeps
using generic phrasing or misreading domain terms despite good prompts.

**3. Distillation (cost cutting)**
Use a big model (GPT-4-class / Claude) to generate high-quality answers for a
*narrow* task, then fine-tune a small 1–8B model on those outputs. The small
model does that one task nearly as well at a fraction of the cost/latency —
and can run on-prem.

**4. Reliable structured behavior**
Classification, extraction, routing, function-call selection. You want boring
consistency, not creativity — exactly what SFT delivers.

**5. Teaching a new skill pattern**
A tool-use convention, a reasoning format, a proprietary DSL — anything where
the *pattern* is learnable from a few hundred examples.

## Bad use cases (reach for something else)

| You want... | Use instead |
|---|---|
| Model to know fresh/private **facts** (docs, wikis, DBs) | RAG — retrieval at inference time |
| Facts that change often | RAG (fine-tunes go stale immediately) |
| A fix that one better prompt would achieve | Prompt engineering (always try first) |
| Broadly "smarter" model | A bigger model — SFT doesn't add IQ |
| Model to cite sources verbatim | RAG |

## The decision ladder

Try in this order — each step is cheaper than the next:

1. **Better prompt** (instructions, examples in-context)
2. **Few-shot examples** in the prompt
3. **RAG** if the gap is missing knowledge
4. **Fine-tune** if the gap is behavior that survives steps 1–3

## Our example's use case

Example 01 is a **style transfer**: teach Qwen2.5-3B a distinctive persona.
It's deliberately simple — the point is that when you chat with base vs. tuned,
the difference is unmistakable, so you *know* your pipeline worked end to end.
