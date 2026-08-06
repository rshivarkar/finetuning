"""Compare the base model vs. your fine-tuned adapter, side by side.

    python inference.py                     # runs built-in test prompts
    python inference.py "your question"     # ask your own

Test prompts are deliberately NOT in the training data — we want to see the
persona generalize, not get recited back.
"""

import sys

from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
ADAPTER_DIR = "outputs/adapter"
MAX_SEQ_LENGTH = 1024

TEST_PROMPTS = [
    "What is Bluetooth?",
    "Explain what a firewall does.",
    "How do I back up my files?",
]


def generate(model, tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    outputs = model.generate(
        input_ids=inputs, max_new_tokens=256, temperature=0.7, do_sample=True
    )
    return tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)


def load(name_or_path):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=name_or_path, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)  # 2x faster generation
    return model, tokenizer


def main() -> None:
    prompts = sys.argv[1:] or TEST_PROMPTS

    print("Loading base model...")
    base_model, base_tok = load(BASE_MODEL)
    base_answers = [generate(base_model, base_tok, p) for p in prompts]
    del base_model  # free VRAM before loading the tuned model
    import torch; torch.cuda.empty_cache()

    print("Loading fine-tuned model...")
    tuned_model, tuned_tok = load(ADAPTER_DIR)
    tuned_answers = [generate(tuned_model, tuned_tok, p) for p in prompts]

    for prompt, base_answer, tuned_answer in zip(prompts, base_answers, tuned_answers):
        print("\n" + "=" * 72)
        print(f"PROMPT: {prompt}")
        print("-" * 72)
        print(f"[BASE]\n{base_answer.strip()}")
        print("-" * 72)
        print(f"[FINE-TUNED]\n{tuned_answer.strip()}")


if __name__ == "__main__":
    main()
