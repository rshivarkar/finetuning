"""QLoRA fine-tune of Qwen2.5-3B-Instruct with Unsloth.

Run on a GPU pod (see docs/03-runpod-setup.md):
    python prepare_data.py
    python train.py

Produces outputs/adapter/ — a LoRA adapter you can load with inference.py.
Takes ~15-25 min on an RTX 4090 including the model download.
"""

from unsloth import FastLanguageModel  # must be imported before transformers/trl
from unsloth.chat_templates import get_chat_template, train_on_responses_only

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"  # pre-quantized, fast download
MAX_SEQ_LENGTH = 1024
OUTPUT_DIR = "outputs"

# ---- 1. Load the 4-bit base model and attach LoRA adapters ----------------
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,  # QLoRA: frozen base in 4-bit
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,                      # LoRA rank — adapter capacity
    lora_alpha=16,             # adapter scaling (convention: = r)
    lora_dropout=0,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # attention
        "gate_proj", "up_proj", "down_proj",       # MLP
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",  # big VRAM saver
    random_state=42,
)

# ---- 2. Load data and apply Qwen's ChatML template ------------------------
tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

dataset = load_dataset(
    "json",
    data_files={"train": "prepared/train.jsonl", "eval": "prepared/eval.jsonl"},
)


def to_text(examples):
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in examples["messages"]
    ]
    return {"text": texts}


dataset = dataset.map(to_text, batched=True)

# ---- 3. Configure and run training ----------------------------------------
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["eval"],
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,                # small dataset -> a few epochs is fine
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,     # effective batch = 8
        learning_rate=2e-4,                # LoRA sweet spot
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="no",                # we save the adapter manually below
        seed=42,
        report_to="none",
    ),
)

# Grade the model only on assistant replies, not on predicting user questions.
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

stats = trainer.train()
print(f"\nTraining done in {stats.metrics['train_runtime']:.0f}s, "
      f"final loss {stats.metrics['train_loss']:.4f}")

# ---- 4. Save the LoRA adapter ---------------------------------------------
adapter_dir = f"{OUTPUT_DIR}/adapter"
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print(f"Adapter saved to {adapter_dir}/ — run inference.py to try it.")

# Optional exports (uncomment as needed):
# model.save_pretrained_merged(f"{OUTPUT_DIR}/merged", tokenizer)              # full merged model
# model.save_pretrained_gguf(f"{OUTPUT_DIR}/gguf", tokenizer, quantization_method="q4_k_m")  # for Ollama/llama.cpp
