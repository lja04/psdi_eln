"""
Name: run_model_experiment.py
Date: 14th August 2026
Author: Leo Arogundade
Description: Tests a base language model, fine-tunes it using QLoRA, then tests the fine-tuned model on the same test set.
"""

# Imports
import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch

from datasets import Dataset

from peft import (
    LoraConfig,
    PeftModel,
    prepare_model_for_kbit_training
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)

from trl import (
    SFTConfig,
    SFTTrainer
)

# Model names and where they are stored.

MODELS = {
    "llama": {
        "name": "Llama-3.1-8B-Instruct",
        "path": "/iridisfs/home/la3g22/psdi_eln/models/Llama-3.1-8B-Instruct",
        "trust_remote_code": False
    },

    "mistral": {
        "name": "Mistral-7B-Instruct-v0.3",
        "path": "/iridisfs/home/la3g22/psdi_eln/models/Mistral-7B-Instruct-v0.3",
        "trust_remote_code": False
    },

    "qwen3": {
        "name": "Qwen3-8B",
        "path": "/iridisfs/home/la3g22/psdi_eln/models/Qwen3-8B",
        "trust_remote_code": False
    },

    "granite": {
        "name": "Granite-3.3-8B-Instruct",
        "path": "/iridisfs/home/la3g22/psdi_eln/models/Granite-3.3-8B-Instruct",
        "trust_remote_code": False
    },

    "gemma3": {
        "name": "Gemma-3-12B-IT",
        "path": "/iridisfs/home/la3g22/psdi_eln/models/Gemma-3-12B-IT",
        "trust_remote_code": False
    }
}

ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]

MAX_NEW_TOKENS = 150
NUM_EPOCHS = 1
LEARNING_RATE = 1e-4
RANDOM_SEED = 42

# Command Line Arguments

parser = argparse.ArgumentParser()

parser.add_argument("--model", required=True, choices=MODELS.keys())
parser.add_argument("--train-file", required=True)
parser.add_argument("--test-file", required=True)
parser.add_argument("--output-folder", default="results")

args = parser.parse_args()

model_info = MODELS[args.model]

MODEL_NAME = model_info["name"]
MODEL_PATH = Path(model_info["path"])

TRAIN_FILE = Path(args.train_file)
TEST_FILE = Path(args.test_file)

OUTPUT_FOLDER = Path(args.output_folder) / args.model
LORA_FOLDER = OUTPUT_FOLDER / "lora_adapter"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

with TRAIN_FILE.open("r", encoding="utf-8") as file:
    train_examples = json.load(file)

with TEST_FILE.open("r", encoding="utf-8") as file:
    test_examples = json.load(file)

print("Training examples:", len(train_examples))
print("Testing examples:", len(test_examples))


# Prompt

def create_prompt(example):
    """
    Creates the prompt shown to the model.

    The correct assessment state is not included.
    The model has to predict it itself.
    """

    prompt = f"""You are assessing an electronic laboratory notebook entry.

ELN entry:
{example["eln_entry"]}

Question:
{example["question"]}

Classify the entry as one of:

satisfactory
partially_satisfactory
deficient
not_assessable

Then give a short explanation.

Use this format:

ASSESSMENT: <assessment state>
FEEDBACK: <short explanation>
"""

    return prompt


# Expected training answer

def create_target(example):
    """
    Creates the answer used during fine-tuning.

    The correct assessment state comes from the dataset.
    The target_answer is used as the feedback.
    """

    feedback = example.get("target_answer", "")

    target = (
        f"ASSESSMENT: {example['assessment_state']}\n"
        f"FEEDBACK: {feedback}"
    )

    return target


# Tokeniser

def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=model_info["trust_remote_code"]
    )

    # Some models do not have a padding token.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


# 4-bit settings

def get_quantisation_config():
    """
    QLoRA loads the model in 4-bit to reduce GPU memory use.
    """

    quantisation_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    return quantisation_config


# Base model

def load_model():
    print()
    print("Loading model:", MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=get_quantisation_config(),
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=model_info["trust_remote_code"]
    )

    return model


# Prompt for each model

def format_prompt(tokenizer, prompt):
    """
    Each instruction model has its own chat format.

    apply_chat_template() automatically uses the
    correct format for the model.
    """

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Qwen3 has an optional thinking mode.
    if args.model == "qwen3":
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

    else:
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    return formatted_prompt

def get_predicted_state(model_answer):
    """
    Finds the assessment state written by the model.
    """

    answer = model_answer.lower()

    match = re.search(
        r"assessment\s*:\s*"
        r"(satisfactory|"
        r"partially_satisfactory|"
        r"partially satisfactory|"
        r"deficient|"
        r"not_assessable|"
        r"not assessable)",
        answer
    )

    if match is None:
        return None

    state = match.group(1)
    state = state.replace(" ", "_")

    return state


# Test the model

def test_model(model, tokenizer, examples):
    """
    Runs every test example through the model.
    """

    model.eval()

    results = []

    for number, example in enumerate(examples, start=1):

        prompt = create_prompt(example)
        formatted_prompt = format_prompt(tokenizer, prompt)

        # Convert text into tokens.
        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to("cuda:0")

        # Generate the model response.
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        # Remove the original prompt from the output.
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        # Convert tokens back into text.
        model_answer = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        predicted_state = get_predicted_state(model_answer)
        true_state = example["assessment_state"]

        results.append({
            "example_id": example["example_id"],
            "chunk_id": example["chunk_id"],
            "question_family": example["question_family"],
            "true_state": true_state,
            "predicted_state": predicted_state,
            "correct": predicted_state == true_state,
            "question": example["question"],
            "model_answer": model_answer
        })

        print(
            f"{number}/{len(examples)} "
            f"{example['example_id']} "
            f"| True: {true_state} "
            f"| Predicted: {predicted_state}"
        )

    return results


# Accuracy

def calculate_accuracy(results):
    correct = sum(result["correct"] for result in results)

    return correct / len(results)


# Macro f1

def calculate_macro_f1(results):
    """
    Calculates F1 separately for each assessment state
    and then takes the average.
    """

    f1_scores = []

    for state in ASSESSMENT_STATES:

        true_positive = sum(
            1
            for result in results
            if result["true_state"] == state
            and result["predicted_state"] == state
        )

        false_positive = sum(
            1
            for result in results
            if result["true_state"] != state
            and result["predicted_state"] == state
        )

        false_negative = sum(
            1
            for result in results
            if result["true_state"] == state
            and result["predicted_state"] != state
        )

        # Precision
        if true_positive + false_positive == 0:
            precision = 0

        else:
            precision = true_positive / (true_positive + false_positive)

        # Recall
        if true_positive + false_negative == 0:
            recall = 0

        else:
            recall = true_positive / (true_positive + false_negative)

        # F1
        if precision + recall == 0:
            f1 = 0

        else:
            f1 = 2 * precision * recall / (precision + recall)

        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores)


# Save file

def save_json(data, filename):
    with filename.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


# Baseline test

print()
print("=" * 60)
print("BASELINE TEST")
print("=" * 60)

tokenizer = load_tokenizer()
base_model = load_model()

baseline_results = test_model(base_model, tokenizer, test_examples)

baseline_accuracy = calculate_accuracy(baseline_results)
baseline_f1 = calculate_macro_f1(baseline_results)

print()
print("Baseline accuracy:", f"{baseline_accuracy:.3f}")
print("Baseline macro F1:", f"{baseline_f1:.3f}")

save_json(
    baseline_results,
    OUTPUT_FOLDER / "baseline_results.json"
)

del base_model # Remove model from GPU

gc.collect()
torch.cuda.empty_cache()


# Prepare training data

print()
print("=" * 60)
print("PREPARING TRAINING DATA")
print("=" * 60)

training_data = []

for example in train_examples:

    training_data.append({
        "prompt": [
            {
                "role": "user",
                "content": create_prompt(example)
            }
        ],

        "completion": [
            {
                "role": "assistant",
                "content": create_target(example)
            }
        ]
    })

train_dataset = Dataset.from_list(training_data)

print("Training rows:", len(train_dataset))


# QLoRA training

print()
print("=" * 60)
print("QLORA TRAINING")
print("=" * 60)

model = load_model()

# Prepare the 4-bit model for training.
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)


# LoRA settings

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear"
)


# Training settings (could optimise later)

training_config = SFTConfig(
    output_dir=str(LORA_FOLDER),

    num_train_epochs=NUM_EPOCHS,

    per_device_train_batch_size=1,

    gradient_accumulation_steps=4,

    learning_rate=LEARNING_RATE,

    logging_steps=5,

    save_strategy="epoch",

    completion_only_loss=True,

    gradient_checkpointing=True,

    bf16=True,

    max_length=512,

    optim="paged_adamw_8bit",

    report_to="none",

    seed=RANDOM_SEED
)


# Trainer

trainer = SFTTrainer(
    model=model,
    args=training_config,
    train_dataset=train_dataset,
    peft_config=lora_config,
    processing_class=tokenizer
)


# Train model

start_time = time.time()

trainer.train()

training_time = time.time() - start_time


# Save LoRA model

trainer.save_model(str(LORA_FOLDER))
tokenizer.save_pretrained(str(LORA_FOLDER))

print()
print("Training time:", f"{training_time / 60:.2f}", "minutes")

del trainer
del model

gc.collect()
torch.cuda.empty_cache()


# Test LoRA model

print()
print("=" * 60)
print("FINE-TUNED TEST")
print("=" * 60)

# Load the original model again.
base_model = load_model()

# Attach the trained LoRA adapter.
finetuned_model = PeftModel.from_pretrained(
    base_model,
    LORA_FOLDER,
    local_files_only=True
)

finetuned_results = test_model(
    finetuned_model,
    tokenizer,
    test_examples
)

finetuned_accuracy = calculate_accuracy(finetuned_results)
finetuned_f1 = calculate_macro_f1(finetuned_results)

print()
print("Fine-tuned accuracy:", f"{finetuned_accuracy:.3f}")
print("Fine-tuned macro F1:", f"{finetuned_f1:.3f}")

save_json(
    finetuned_results,
    OUTPUT_FOLDER / "finetuned_results.json"
)


# Save summary

summary = {
    "model": MODEL_NAME,

    "training_examples": len(train_examples),

    "testing_examples": len(test_examples),

    "baseline_accuracy": round(
        baseline_accuracy,
        4
    ),

    "baseline_macro_f1": round(
        baseline_f1,
        4
    ),

    "finetuned_accuracy": round(
        finetuned_accuracy,
        4
    ),

    "finetuned_macro_f1": round(
        finetuned_f1,
        4
    ),

    "accuracy_improvement": round(
        finetuned_accuracy - baseline_accuracy,
        4
    ),

    "f1_improvement": round(
        finetuned_f1 - baseline_f1,
        4
    ),

    "training_time_minutes": round(
        training_time / 60,
        2
    )
}

save_json(
    summary,
    OUTPUT_FOLDER / "summary.json"
)


# Final results

print()
print("=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)

print("Model:", MODEL_NAME)

print()

print("Baseline accuracy:", f"{baseline_accuracy:.3f}")
print("Fine-tuned accuracy:", f"{finetuned_accuracy:.3f}")
print("Accuracy change:", f"{finetuned_accuracy - baseline_accuracy:+.3f}")

print()

print("Baseline macro F1:", f"{baseline_f1:.3f}")
print("Fine-tuned macro F1:", f"{finetuned_f1:.3f}")
print("F1 change:", f"{finetuned_f1 - baseline_f1:+.3f}")

print()

print("Training time:", f"{training_time / 60:.2f}", "minutes")
print("Results saved to:", OUTPUT_FOLDER)