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
Fine-tune LAPA v0.1.2 Instruct on Ukrainian veterinary SOAP notes.
Uses 4-bit quantization (QLoRA) for memory efficiency.

Model: lapa-llm/lapa-v0.1.2-instruct
Dataset: vadymklymenko/vet-soap-notes-ukrainian (500 examples)
Output: vadymklymenko/lapa-v0.1.2-vet-soap-ua

LAPA is a Ukrainian language model based on Mistral architecture.
"""

import os

import torch
import trackio
from datasets import load_dataset
from huggingface_hub import login
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# Login to HuggingFace Hub using token from environment
hf_token = os.environ.get("HF_LOGIN_TOKEN")
if hf_token:
    login(token=hf_token)
    print("Logged in to HuggingFace Hub")
else:
    print("Warning: HF_TOKEN not found, Hub operations may fail")

# Memory optimization settings
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# Initialize Trackio for metrics logging
trackio.init(
    project="vet-soap-finetuning",
    space_id="vadymklymenko/trackio",  # Your Trackio Space
)

# Log hyperparameters as config
trackio.log(
    {
        # Training hyperparameters
        "config/num_epochs": 3,
        "config/batch_size": 1,
        "config/gradient_accumulation_steps": 8,
        "config/effective_batch_size": 8,
        "config/learning_rate": 2e-4,
        "config/lr_scheduler": "cosine",
        "config/warmup_ratio": 0.1,
        "config/weight_decay": 0.01,
        "config/max_sequence_length": 512,
        "config/optimizer": "paged_adamw_8bit",
        "config/precision": "bf16",
        # LoRA hyperparameters
        "config/lora_rank": 8,
        "config/lora_alpha": 16,
        "config/lora_dropout": 0.05,
        "config/lora_target_modules": "q,k,v,o_proj",
        # Quantization
        "config/quantization": "4-bit QLoRA (nf4)",
        # Model info
        "config/base_model": "lapa-llm/lapa-v0.1.2-instruct",
        "config/dataset": "vadymklymenko/vet-soap-notes-ukrainian",
    }
)

# Load dataset
print("Loading dataset...")
dataset = load_dataset(
    "vadymklymenko/vet-soap-notes-ukrainian", data_files="train.jsonl", split="train"
)
print(f"Dataset loaded: {len(dataset)} examples")

# Create train/eval split (90/10)
print("Creating train/eval split...")
dataset_split = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = dataset_split["train"]
eval_dataset = dataset_split["test"]
print(f"   Train: {len(train_dataset)} examples")
print(f"   Eval: {len(eval_dataset)} examples")

# Log dataset info
trackio.log(
    {
        "config/train_examples": len(train_dataset),
        "config/eval_examples": len(eval_dataset),
        "config/total_examples": len(dataset),
    }
)

# 4-bit quantization config (QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,  # bf16 - no gradient scaling needed
    bnb_4bit_use_double_quant=True,
)

# Load LAPA model with quantization
print("Loading LAPA model with 4-bit quantization...")
model_name = "lapa-llm/lapa-v0.1.2-instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,  # bf16 - no gradient scaling needed
    trust_remote_code=True,  # LAPA may require this
)
model = prepare_model_for_kbit_training(model)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Training configuration - optimized for memory
config = SFTConfig(
    # Hub settings - CRITICAL for saving
    output_dir="lapa-v0.1.2-vet-soap-ua",
    push_to_hub=True,
    hub_model_id="vadymklymenko/lapa-v0.1.2-vet-soap-ua",
    hub_strategy="every_save",
    hub_private_repo=False,
    # Training parameters - reduced for memory
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,  # Effective batch size = 8
    learning_rate=2e-4,  # Higher LR for QLoRA
    max_length=512,  # Reduced for A10G memory
    # Memory optimization
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    bf16=True,  # bf16 - no gradient scaling, avoids unscale error
    optim="paged_adamw_8bit",  # 8-bit optimizer
    max_grad_norm=0.3,  # Lower grad norm for stability
    per_device_eval_batch_size=1,
    eval_accumulation_steps=4,  # Accumulate eval to save memory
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
    run_name="lapa-v0.1.2-vet-soap-ua-v1",
)

# LoRA configuration for LAPA (Mistral-based architecture)
# Only attention layers to save memory on A10G
peft_config = LoraConfig(
    r=8,  # Reduced rank for memory
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],  # Attention only - skip MLP to save memory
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

# Log trainable parameters count (after LoRA is applied)
if trainer.model is not None:
    trainable_params = sum(
        p.numel() for p in trainer.model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in trainer.model.parameters())
    trackio.log(
        {
            "config/trainable_parameters": trainable_params,
            "config/total_parameters": total_params,
            "config/trainable_percentage": 100 * trainable_params / total_params,
        }
    )
    print(
        f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)"
    )

print("Starting training...")
import gc
import time

# Clear memory before training
gc.collect()
torch.cuda.empty_cache()

start_time = time.time()
train_result = trainer.train()
training_time = time.time() - start_time

# Log final training metrics
trackio.log(
    {
        "final/training_loss": train_result.training_loss,
        "final/training_time_seconds": training_time,
        "final/training_time_minutes": training_time / 60,
        "final/global_step": train_result.global_step,
    }
)

# Run final evaluation
print("Running final evaluation...")
eval_result = trainer.evaluate()

# Log evaluation metrics
trackio.log(
    {
        "final/eval_loss": eval_result.get("eval_loss"),
        "final/eval_runtime": eval_result.get("eval_runtime"),
        "final/eval_samples_per_second": eval_result.get("eval_samples_per_second"),
        "final/eval_steps_per_second": eval_result.get("eval_steps_per_second"),
    }
)

print("Pushing to Hub...")
trainer.push_to_hub()

# Finish tracking
trackio.finish()

print("Training complete!")
print("Model: https://huggingface.co/vadymklymenko/lapa-v0.1.2-vet-soap-ua")
print("Metrics: https://huggingface.co/spaces/vadymklymenko/trackio")
