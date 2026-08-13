"""
Name: train_aber_001.py
Date: 3rd August 2026
Author: Leo Arogundade
Description:
Fine-tunes Gemma 3 12B on the new ABER_001 training dataset
using 4-bit QLoRA supervised fine-tuning.
"""

# Imports
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from trl import SFTConfig, SFTTrainer


# -----------------------------
# PATHS
# -----------------------------

MODEL_PATH = Path(
    "/iridisfs/home/la3g22/psdi_eln/models/Gemma-3-12B-IT"
)

SCRIPT_DIR = Path(__file__).resolve().parent

# New training file created by the train/test split script.
TRAIN_FILE = SCRIPT_DIR / "ABER_001_train.json"

OUTPUT_DIR = SCRIPT_DIR / "ABER_001_gemma3_12b_qlora"


# -----------------------------
# CHECK PATHS
# -----------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model directory was not found: {MODEL_PATH}"
    )

if not (MODEL_PATH / "config.json").exists():
    raise FileNotFoundError(
        f"config.json was not found in: {MODEL_PATH}"
    )

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Training file was not found: {TRAIN_FILE}"
    )


# -----------------------------
# LOAD TRAINING DATA
# -----------------------------

with TRAIN_FILE.open("r", encoding="utf-8") as file:
    train_examples = json.load(file)

print("Loaded training rows:", len(train_examples))


# -----------------------------
# FORMAT TRAINING DATA
# -----------------------------

training_data = []

for example in train_examples:

    # The new training file contains:
    # - question_family
    # - assessment_state
    # - question
    # - answer
    #
    # It does not contain eln_entry or target_answer.

    prompt = f"""You are providing concise feedback about an electronic laboratory notebook.

Question family:
{example["question_family"]}

Assessment state:
{example["assessment_state"]}

Question:
{example["question"]}

Provide one concise feedback response.
"""

    training_data.append({
        "prompt": prompt,
        "completion": example["answer"]
    })


train_dataset = Dataset.from_list(training_data)

print("Formatted training examples:", len(train_dataset))


# Show one example so you can check the format.
print()
print("Example training prompt:")
print(train_dataset[0]["prompt"])

print("Expected completion:")
print(train_dataset[0]["completion"])
print()


# -----------------------------
# LOAD TOKENISER
# -----------------------------

print("Loading tokeniser...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# -----------------------------
# 4-BIT QUANTISATION SETTINGS
# -----------------------------

quantisation_config = BitsAndBytesConfig(
    load_in_4bit=True,

    # NF4 is recommended for training quantised base models.
    bnb_4bit_quant_type="nf4",

    # Quantise the quantisation constants as well.
    bnb_4bit_use_double_quant=True,

    # Perform calculations using bfloat16.
    bnb_4bit_compute_dtype=torch.bfloat16
)


# -----------------------------
# LOAD MODEL IN 4-BIT
# -----------------------------

print("Loading Gemma 3 12B in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=quantisation_config,
    device_map={"": 0},
    local_files_only=True
)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False


# -----------------------------
# PREPARE MODEL FOR TRAINING
# -----------------------------

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)

print("Base model loaded in 4-bit.")


# -----------------------------
# LoRA SETTINGS
# -----------------------------

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]
)


# -----------------------------
# TRAINING SETTINGS
# -----------------------------

training_config = SFTConfig(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=1,

    # Keep the real GPU batch small.
    per_device_train_batch_size=1,

    # Four steps produce an effective batch size of four.
    gradient_accumulation_steps=4,

    learning_rate=1e-4,

    logging_steps=5,

    save_strategy="epoch",

    completion_only_loss=True,

    # Reduce activation memory.
    gradient_checkpointing=True,

    # Gemma 3 supports bfloat16 on the L4.
    bf16=True,

    # Prevent unnecessarily long padded sequences.
    max_length=512,

    optim="paged_adamw_8bit",

    report_to="none"
)


# -----------------------------
# CREATE TRAINER
# -----------------------------

trainer = SFTTrainer(
    model=model,
    args=training_config,
    train_dataset=train_dataset,
    peft_config=lora_config,
    processing_class=tokenizer
)


# -----------------------------
# SHOW TRAINABLE PARAMETERS
# -----------------------------

trainer.model.print_trainable_parameters()


# -----------------------------
# RUN TRAINING
# -----------------------------

print("\nStarting QLoRA training...")

trainer.train()

print("\nTraining finished.")


# -----------------------------
# SAVE LoRA ADAPTER
# -----------------------------

trainer.save_model(str(OUTPUT_DIR))

tokenizer.save_pretrained(str(OUTPUT_DIR))

print("LoRA adapter saved to:", OUTPUT_DIR)