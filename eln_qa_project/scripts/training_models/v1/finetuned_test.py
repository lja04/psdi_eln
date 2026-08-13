'''
Name: finetuned_test.py
Date: 27th July 2026
Author: Leo Arogundade
Description: 
'''

# Imports
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Paths
MODEL_PATH = "/iridisfs/home/la3g22/psdi_eln/models/Qwen3-0.6B"
LORA_PATH = "ABER_001_qwen3_lora"
TEST_FILE = "ABER_001_test.json"


# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# Load the original base Qwen model
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    local_files_only=True
)

# Add your trained LoRA adapter
model = PeftModel.from_pretrained(
    base_model,
    LORA_PATH
)

model.eval()

print("Fine-tuned model loaded.")


# Load testing data
with open(TEST_FILE, "r", encoding="utf-8") as file:
    test_examples = json.load(file)


results = []

for i, example in enumerate(test_examples, start=1):

    prompt = f"""ELN Entry:
{example["eln_entry"]}

Question:
{example["question"]}
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    model_answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    results.append({
        "example_id": example["example_id"],
        "question_id": example["question_id"],
        "assessment_state": example["assessment_state"],
        "prompt": prompt,
        "expected_answer": example["target_answer"],
        "model_answer": model_answer
    })

    print(f"Completed {i}/{len(test_examples)}")


with open(
    "ABER_001_finetuned_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=2)


print("\nFine-tuned test complete.")