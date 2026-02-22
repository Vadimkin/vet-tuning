# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trl>=0.12.0",
#     "peft>=0.7.0",
#     "transformers>=4.45.0",
#     "accelerate>=0.24.0",
#     "trackio",
#     "bitsandbytes>=0.43.0",
# ]
# ///

"""
Fine-tune Llama 3.1 8B Instruct on Ukrainian veterinary SOAP notes.
Uses 4-bit quantization (QLoRA) for memory efficiency.

Model: meta-llama/Llama-3.1-8B-Instruct
Dataset: vadymklymenko/vet-soap-notes-ukrainian (500 examples)
Output: vadymklymenko/llama-3.1-8b-vet-soap-ua
"""

import os
import torch
import trackio
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

# Memory optimization settings
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Load dataset
print("Loading dataset...")
dataset = load_dataset("vadymklymenko/vet-soap-notes-ukrainian", data_files="train.jsonl", split="train")
print(f"Dataset loaded: {len(dataset)} examples")

# Create train/eval split (90/10)
print("Creating train/eval split...")
dataset_split = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = dataset_split["train"]
eval_dataset = dataset_split["test"]
print(f"   Train: {len(train_dataset)} examples")
print(f"   Eval: {len(eval_dataset)} examples")

# 4-bit quantization config (QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Load model with quantization
print("Loading model with 4-bit quantization...")
model_name = "meta-llama/Llama-3.1-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Training configuration - optimized for memory
config = SFTConfig(
    # Hub settings - CRITICAL for saving
    output_dir="llama-3.1-8b-vet-soap-ua",
    push_to_hub=True,
    hub_model_id="vadymklymenko/llama-3.1-8b-vet-soap-ua",
    hub_strategy="every_save",
    hub_private_repo=False,

    # Training parameters - reduced for memory
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,  # Effective batch size = 16
    learning_rate=2e-4,  # Higher LR for QLoRA
    max_length=1024,  # Reduced context length

    # Memory optimization
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    bf16=True,
    optim="paged_adamw_8bit",  # 8-bit optimizer

    # Logging & checkpointing
    logging_steps=10,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,

    # Evaluation
    eval_strategy="steps",
    eval_steps=50,

    # Optimization
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    weight_decay=0.01,

    # Monitoring
    report_to="trackio",
    project="vet-soap-finetuning",
    run_name="llama-3.1-8b-vet-soap-ua-v1",
)

# LoRA configuration for efficient 8B model training
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# Initialize trainer
print("Initializing trainer...")
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=config,
    peft_config=peft_config,
)

print("Starting training...")
trainer.train()

print("Pushing to Hub...")
trainer.push_to_hub()

# Finish tracking
trackio.finish()

print("Training complete!")
print("Model: https://huggingface.co/vadymklymenko/llama-3.1-8b-vet-soap-ua")
print("Metrics: https://huggingface.co/spaces/vadymklymenko/trackio")
