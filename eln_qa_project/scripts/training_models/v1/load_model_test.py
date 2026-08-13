'''
Name: load_model_test.py
Date: 24th July 2026
Author: Leo Arogundade
Description: 
'''

# Imports
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/iridisfs/home/la3g22/psdi_eln/models/Qwen3-0.6B"

# Loading Tokeniser
print("Loading tokeniser...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# Loading the model
print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    local_files_only=True
)

print("Model loaded successfully.")
print("Model device:", model.device)

# Created a testing prompt to analyse performance of the base model (Used co-pilot)
test_prompt = """ELN Entry:
08:27 Prepared digest solutions for ICP-MS analysis. 08:49 Calibration drift detected and documented. 09:03 Corrective action entered before the analytical run finished.

Question:
Does the record show evidence that the entry was written while the experiment was being conducted?
"""

messages = [
    {
        "role": "user",
        "content": test_prompt
    }
]

# Converts the list of chat messages into the text format expected by the model
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

# Converts the formatted text into numerical tokens that the model can process.
inputs = tokenizer(
    text,
    return_tensors="pt"
).to(model.device)

# Generates a response from the model using the tokenised input.
outputs = model.generate(
    **inputs,
    max_new_tokens=100 # Limits the model to generating at most 100 new tokens
)

# Slicing off the original prompt so that only the model's new response remains.
generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

# Converts the generated token IDs back into readable text.
answer = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

# Prints the reponse back to the user
print("\nBASE MODEL RESPONSE:\n")
print(answer)