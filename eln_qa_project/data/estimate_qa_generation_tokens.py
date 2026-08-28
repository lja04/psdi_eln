"""
Name: estimate_qa_generation_tokens.py
Date: 25th August 2026
Author: Leo Arogundade
Description:
Estimates the number of tokens required to regenerate the full Q&A dataset.
"""

# Imports
import json
from pathlib import Path
from transformers import AutoTokenizer


# Paths
CHUNKS_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/data/processed"
)

QAS_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/with_examples"
)

MODEL_PATH = Path(
    "/home/la3g22/psdi_eln/models/Gemma-3-12B-IT"
)

BUFFER = 0.25


# Load tokenizer
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)


# Fixed generation instructions
PROMPT_TEMPLATE = """
You are helping to build a dataset for an AI assistant that assesses the
quality of scientific laboratory notebook entries.

You will receive one guidance chunk describing a principle of good scientific
record keeping.

Your task is to convert that guidance into a structured set of questions and
answers for assessing laboratory notebook entries.

The generated questions must inspect the quality of an experimental record
and remain grounded in the supplied guidance.

ORIGINAL GUIDANCE CHUNK:

{chunk_text}
"""


# Count input tokens
input_tokens = 0
chunk_count = 0

for file_path in CHUNKS_FOLDER.glob("*.json"):

    with open(file_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    for chunk in chunks:

        # Skip chunks marked as not assessable
        if chunk.get("llm_assessability") == "No":
            continue

        chunk_text = json.dumps(
            chunk,
            indent=2,
            ensure_ascii=False
        )

        prompt = PROMPT_TEMPLATE.format(
            chunk_text=chunk_text
        )

        tokens = tokenizer.encode(
            prompt,
            add_special_tokens=False
        )

        input_tokens += len(tokens)
        chunk_count += 1


# Count output tokens
output_tokens = 0
qa_file_count = 0

for file_path in QAS_FOLDER.rglob("*.json"):

    with open(file_path, "r", encoding="utf-8") as file:
        qa_data = json.load(file)

    qa_text = json.dumps(
        qa_data,
        ensure_ascii=False
    )

    tokens = tokenizer.encode(
        qa_text,
        add_special_tokens=False
    )

    output_tokens += len(tokens)
    qa_file_count += 1


# Calculate totals
total_tokens = input_tokens + output_tokens

buffer_tokens = int(total_tokens * BUFFER)

recommended_tokens = total_tokens + buffer_tokens


# Summary
print()
print("TOKEN ESTIMATE COMPLETE")
print()

print(f"Processed chunks:         {chunk_count:,}")
print(f"QA files:                 {qa_file_count:,}")

print()
print(f"Estimated input tokens:   {input_tokens:,}")
print(f"Estimated output tokens:  {output_tokens:,}")
print(f"Estimated total tokens:   {total_tokens:,}")

print()
print(f"25% buffer:               {buffer_tokens:,}")
print(f"Recommended request:      {recommended_tokens:,}")