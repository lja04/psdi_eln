"""
Name: baseline_gemma_test_local.py
Date: 3rd August 2026
Author: Leo Arogundade
Description:
Run the local Gemma-3-12B-IT model on the new test.json file.
"""

import json
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


# -----------------------------
# SETTINGS
# -----------------------------

MODEL_PATH = "/home/la3g22/psdi_eln/models/Gemma-3-12B-IT"

SCRIPT_DIR = Path(__file__).resolve().parent

TEST_FILE = SCRIPT_DIR / "ABER_001_test.json"

OUTPUT_FILE = SCRIPT_DIR / "ABER_001_baseline_gemma_results.json"

MAX_NEW_TOKENS = 100


# -----------------------------
# CHECK FILES
# -----------------------------

if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Test file was not found: {TEST_FILE}"
    )

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(
        f"Model folder was not found: {MODEL_PATH}"
    )


# -----------------------------
# LOAD TOKENIZER
# -----------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)


# -----------------------------
# LOAD MODEL
# -----------------------------

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    local_files_only=True
)

model.eval()

print("Model loaded.")
print(f"Model path: {MODEL_PATH}")
print(f"Model device: {model.device}")


# -----------------------------
# LOAD TEST DATA
# -----------------------------

with TEST_FILE.open("r", encoding="utf-8") as file:
    test_examples = json.load(file)

print(f"Loaded test examples: {len(test_examples)}")


# -----------------------------
# STORE RESULTS
# -----------------------------

results = []


# -----------------------------
# TEST EACH EXAMPLE
# -----------------------------

for number, example in enumerate(test_examples, start=1):

    prompt = f"""You are providing concise feedback about an electronic laboratory notebook.

Question family:
{example["question_family"]}

Assessment state:
{example["assessment_state"]}

Question:
{example["question"]}

Provide one concise feedback response.
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Convert the chat messages into Gemma's expected prompt format.
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Convert the prompt into tokens.
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt"
    ).to(model.device)

    # Generate Gemma's answer.
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False
        )

    # Remove the original prompt tokens.
    generated_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    # Convert generated tokens back into text.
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
        "model_path": MODEL_PATH
    })

    print(
        f"Completed {number}/{len(test_examples)} "
        f"- {example['example_id']}"
    )


# -----------------------------
# SAVE RESULTS
# -----------------------------

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        results,
        file,
        indent=2,
        ensure_ascii=False
    )


print()
print("Baseline test complete.")
print(f"Examples tested: {len(results)}")
print(f"Results saved to: {OUTPUT_FILE}")