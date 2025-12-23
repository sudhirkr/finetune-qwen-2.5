# -*- coding: utf-8 -*-
"""NER Fine-tuning with Gemma (Python 3.9 Compatible)

Modified to work with Python 3.9 using standard PEFT instead of Unsloth.
"""

import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import os
import logging
import json
from transformers import TrainerCallback

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training_results.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

os.environ["CUDA_VISIBLE_DEVICES"] = "0" # Force single GPU
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

gpu_count = torch.cuda.device_count()
print("Total GPUs:", gpu_count)

for i in range(gpu_count):
    props = torch.cuda.get_device_properties(i)
    total_gb = props.total_memory / (1024**3)
    print(f"GPU {i}: {props.name} - {total_gb:.2f} GB")

# Load model using standard transformers + PEFT
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

print("Loading model...")

# Option 1: Use a non-gated model (Qwen 2.5 0.5B - small and fast)
model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # Non-gated, publicly available

# Option 2: If you have Hugging Face token for Gemma, uncomment below:
# from huggingface_hub import login
# login(token="your_hf_token_here")  # Get token from https://huggingface.co/settings/tokens
# model_name = "google/gemma-2b-it"

max_seq_length = 2048

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Load model
# Re-enabling fixed device_map for stable single-GPU training.
# Multi-GPU training via DDP currently fails due to NCCL/Kernel incompatibility (5.4.0).
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map={"": 0}, # Fixed to first available GPU
    trust_remote_code=True,
)

print("Model Name:", model.__class__.__name__)
print(f"Model Memory: {model.get_memory_footprint()/1e9:.3f} GB")

# Configure LoRA
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
)

# Apply LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# For gradient checkpointing
model.enable_input_require_grads()
model.config.use_cache = False  # Recommended when using gradient checkpointing
model.gradient_checkpointing_enable()

# Load and prepare dataset
from datasets import load_dataset
import json

print("\nLoading dataset...")
dataset = load_dataset(
    "json",
    data_files="./data/generated_ner_dataset.jsonl",
    split="train"
)

# Shuffle and split
dataset = dataset.shuffle(seed=42)
split_dataset = dataset.train_test_split(test_size=0.2, seed=42)

train_split = split_dataset["train"]
test_split = split_dataset["test"]

print(f"Train examples: {len(train_split)}")
print(f"Test examples: {len(test_split)}")

# Save splits
train_path = "./data/train_8088.jsonl"
test_path = "./data/test_2023.jsonl"

train_split.to_json(train_path, orient="records", lines=True)
test_split.to_json(test_path, orient="records", lines=True)

print("Train and test splits saved successfully!")

# Convert to ChatML format with explicit instructions
def convert_to_chatml(example):
    system_prompt = (
        "You are an expert NER assistant. Identify and extract all entities (names, organizations, emails, nationalities, URLs) "
        "from the text. Output ONLY a JSON list of objects with 'entity_name' and 'entity_value' keys. "
        "If no entities are found, output an empty list []."
    )
    return {
        "conversations": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example["input"]},
            {"role": "assistant", "content": json.dumps(example["expected_output"], ensure_ascii=False)}
        ]
    }

train_ready = train_split.map(convert_to_chatml)
val_ready = test_split.map(convert_to_chatml)

# Format prompts using the model's chat template
def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
    return {"text": texts}

train_ready = train_ready.map(formatting_prompts_func, batched=True)
val_ready = val_ready.map(formatting_prompts_func, batched=True)

# Remove non-text columns
columns_to_remove = [col for col in train_ready.column_names if col != "text"]
train_ready = train_ready.remove_columns(columns_to_remove)
val_ready = val_ready.remove_columns(columns_to_remove)

# Training setup
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling, EarlyStoppingCallback
import numpy as np

checkpoint_dir = "./checkpoints"

class LoggingCallback(TrainerCallback):
    """A custom callback to log training metrics to a file."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            if "loss" in logs:
                logger.info(f"Step {state.global_step}: loss = {logs['loss']:.4f}, lr = {logs.get('learning_rate', 0):.2e}")
            if "eval_loss" in logs:
                logger.info(f"Evaluation at step {state.global_step}: eval_loss = {logs['eval_loss']:.4f}")
            if "train_runtime" in logs:
                logger.info(f"Training complete. Total loss = {logs.get('total_flos', 'N/A')}")

training_args = TrainingArguments(
    output_dir=checkpoint_dir,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8, # Maintain effective batch size of 16
    gradient_checkpointing=True, 
    warmup_steps=5,
    num_train_epochs=5,
    learning_rate=5e-5,
    bf16=True,
    logging_steps=50,
    save_strategy="epoch",
    eval_strategy="epoch",
    save_total_limit=2, # Keep only the best and the latest
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    optim="adamw_torch",
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    seed=3407,
    report_to="none",
    eval_accumulation_steps=1, # Move eval tensors to CPU more frequently to avoid OOM
    ddp_find_unused_parameters=False, # Optimized for DDP
    dataloader_num_workers=4,        # Speed up data loading
)

# Data collator with instruction masking
# This ensures the model only learns to predict the JSON response, not the user instruction.
from trl import DataCollatorForCompletionOnlyLM

response_template = "<|im_start|>assistant\n"
data_collator = DataCollatorForCompletionOnlyLM(
    response_template=response_template,
    tokenizer=tokenizer,
    mlm=False,
)

# Tokenize datasets
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_seq_length,
        padding="max_length",
    )

train_tokenized = train_ready.map(tokenize_function, batched=True, remove_columns=["text"])
val_tokenized = val_ready.map(tokenize_function, batched=True, remove_columns=["text"])

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    data_collator=data_collator,
    compute_metrics=None, # Disabled for now to prevent OOM/Hangs on this kernel
    callbacks=[
        EarlyStoppingCallback(early_stopping_patience=3),
        LoggingCallback()
    ],
)

logger.info("Starting training...")
trainer.train()

# Save model
model_save_path = "./models/finetuned-gemma-3"
model.save_pretrained(model_save_path)
tokenizer.save_pretrained(model_save_path)

print(f"\nModel saved to: {model_save_path}")
print("Training complete!")
