"""QLoRA fine-tune of Qwen2.5-Coder-3B-Instruct for text-to-SQL.

    python prepare_data.py   # first
    python train.py

Saves the LoRA adapter to outputs/adapter/. ~20-35 min on an RTX 4090.
Structure mirrors ../example-01-qlora/train.py — see that file and
../docs/01-concepts.md for what each block means.
"""

from unsloth import FastLanguageModel  # must be imported before transformers/trl
from unsloth.chat_templates import get_chat_template, train_on_responses_only

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 1024
OUTPUT_DIR = "outputs"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

dataset = load_dataset(
    "json",
    data_files={"train": "prepared/train.jsonl", "val": "prepared/val.jsonl"},
)


def to_text(examples):
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in examples["messages"]
    ]
    return {"text": texts}


dataset = dataset.map(to_text, batched=True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["val"],
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,               # 3k examples: 2 epochs is plenty
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,    # effective batch = 16
        learning_rate=2e-4,
        warmup_ratio=0.05,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        seed=42,
        report_to="none",
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

stats = trainer.train()
print(f"\nTraining done in {stats.metrics['train_runtime']:.0f}s, "
      f"final loss {stats.metrics['train_loss']:.4f}")

adapter_dir = f"{OUTPUT_DIR}/adapter"
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"Adapter saved to {adapter_dir}/")
print("Next: python evaluate.py --model outputs/adapter --limit 100")
