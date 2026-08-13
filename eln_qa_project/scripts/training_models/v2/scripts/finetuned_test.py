"""
Name: finetuned_test.py
Date: 3rd August 2026
Author: Leo Arogundade
Description:
Loads the Gemma 3 12B base model in 4-bit, attaches the trained
ABER_001 QLoRA adapter, runs the held-out test examples and saves
the generated answers for evaluation.
"""

# Imports
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)


# PATHS

MODEL_PATH = Path(
    "/iridisfs/home/la3g22/psdi_eln/models/Gemma-3-12B-IT"
)

LORA_PATH = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/"
    "second_training_model_test/scripts/"
    "ABER_001_gemma3_12b_qlora"
)

SCRIPT_DIR = Path(__file__).resolve().parent

TEST_FILE = SCRIPT_DIR / "ABER_001_test.json"

OUTPUT_FILE = (
    SCRIPT_DIR
    / "ABER_001_gemma3_12b_finetuned_results.json"
)


# GENERATION SETTINGS

MAX_NEW_TOKENS = 100


# CHECK REQUIRED FILES

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Base model directory was not found: {MODEL_PATH}"
    )

if not (MODEL_PATH / "config.json").exists():
    raise FileNotFoundError(
        f"config.json was not found in: {MODEL_PATH}"
    )

if not LORA_PATH.exists():
    raise FileNotFoundError(
        f"LoRA adapter directory was not found: {LORA_PATH}"
    )

if not (LORA_PATH / "adapter_config.json").exists():
    raise FileNotFoundError(
        "The LoRA directory does not contain adapter_config.json: "
        f"{LORA_PATH}"
    )

if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Test file was not found: {TEST_FILE}"
    )


# LOAD TOKENISER

print("Loading tokeniser...")

tokenizer = AutoTokenizer.from_pretrained(
    LORA_PATH,
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# CONFIGURE 4-BIT LOADING

quantisation_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)


# LOAD ORIGINAL BASE MODEL

print("Loading Gemma 3 12B base model in 4-bit...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=quantisation_config,
    device_map={"": 0},
    local_files_only=True
)

base_model.config.pad_token_id = tokenizer.pad_token_id
base_model.config.use_cache = True


# ATTACH TRAINED LoRA ADAPTER

print("Loading trained LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    LORA_PATH,
    local_files_only=True
)

model.eval()

print("Fine-tuned model loaded successfully.")
print("Base model:", MODEL_PATH)
print("LoRA adapter:", LORA_PATH)


# LOAD TEST DATA

with TEST_FILE.open("r", encoding="utf-8") as file:
    test_examples = json.load(file)

print("Loaded test examples:", len(test_examples))


# STORE TEST RESULTS

results = []


# RUN EACH TEST EXAMPLE

for i, example in enumerate(test_examples, start=1):

    # This prompt matches the prompt used during training.
    prompt = f"""You are providing concise feedback about an electronic laboratory notebook.

Question family:
{example["question_family"]}

Assessment state:
{example["assessment_state"]}

Question:
{example["question"]}

Provide one concise feedback response.
"""

    # Convert the prompt into tokens.
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to("cuda:0")

    # Generate the model response.
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # Remove the original prompt tokens.
    generated_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    # Convert generated token IDs into text.
    model_answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    # Save the result.
    results.append({
        "example_id": example["example_id"],
        "chunk_id": example["chunk_id"],
        "question_id": example["question_id"],
        "question_family": example["question_family"],
        "assessment_state": example["assessment_state"],
        "question": example["question"],
        "prompt": prompt,
        "reference_answers": example["reference_answers"],
        "model_answer": model_answer,
        "base_model": str(MODEL_PATH),
        "lora_adapter": str(LORA_PATH)
    })

    print(
        f"Completed {i}/{len(test_examples)} "
        f"- {example['example_id']}"
    )


# SAVE RESULTS

with OUTPUT_FILE.open(
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        results,
        file,
        indent=2,
        ensure_ascii=False
    )


print()
print("Fine-tuned test complete.")
print(f"Examples tested: {len(results)}")
print(f"Results saved to: {OUTPUT_FILE}")