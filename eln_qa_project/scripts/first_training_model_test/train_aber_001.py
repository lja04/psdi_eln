'''
Name: train_aber_001.py
Date: 27th July 2026
Author: Leo Arogundade
Description: 
'''

# Imports
import json
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

# Paths
MODEL_PATH = "/iridisfs/home/la3g22/psdi_eln/models/Qwen3-0.6B"
TRAIN_FILE = "ABER_001_train.json"
OUTPUT_DIR = "ABER_001_qwen3_lora"

# Open training data
with open(TRAIN_FILE, "r", encoding="utf-8") as file:
    train_examples = json.load(file)

training_data = []

# Format training data

for example in train_examples:

    prompt = f"""ELN Entry:
{example["eln_entry"]}

Question:
{example["question"]}
"""

    training_data.append({
        "prompt": prompt,
        "completion": example["target_answer"]
    })

train_dataset = Dataset.from_list(training_data)

print("Training examples:", len(train_dataset))

# Load tokeniser
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    local_files_only=True
)

# LoRA settings
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Training settings
training_config = SFTConfig(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=4,

    learning_rate=1e-4,

    logging_steps=5,

    save_strategy="epoch",

    completion_only_loss=True,

    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    args=training_config,
    train_dataset=train_dataset,
    peft_config=lora_config
)

# Complete training
print("\nStarting training...")

trainer.train()

print("\nTraining finished.")

# Saving new model
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Model saved to:", OUTPUT_DIR)