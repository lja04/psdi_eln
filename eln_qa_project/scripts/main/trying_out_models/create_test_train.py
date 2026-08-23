"""
Name: create_train_test.py
Date: 14th August 2026
Author: Leo Arogundade
Description: Combines all Aberystwyth generated example files into one dataset, then randomly splits the dataset into training and testing sets at the chunk level.
"""

import json
import random
from pathlib import Path

INPUT_FOLDER = Path("/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/with_examples/aberystwyth")

OUTPUT_FOLDER = Path("/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_models/test_train")

# 80% Train 20% Test

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

chunk_folders = sorted(
    folder
    for folder in INPUT_FOLDER.iterdir()
    if folder.is_dir() and folder.name.startswith("ABER_")
)

# Load all examples

all_examples = []

# Store examples separately by chunk.
examples_by_chunk = {}

for chunk_folder in chunk_folders:

    chunk_id = chunk_folder.name
    json_files = list(
        chunk_folder.glob("*_with_examples.json")
    )

    if len(json_files) == 0:
        print(f"WARNING: No JSON file found for {chunk_id}")
        continue

    if len(json_files) > 1:
        print(
            f"WARNING: Multiple JSON files found for {chunk_id}. "
            f"Using {json_files[0].name}"
        )

    json_file = json_files[0]

    # Load the examples.
    with open(json_file, "r", encoding="utf-8") as file:
        examples = json.load(file)

    if not isinstance(examples, list):
        print("WARNING: {json_file} does not contain a JSON list, Skipping.")
        continue

    examples_by_chunk[chunk_id] = examples
    all_examples.extend(examples)


combined_file = OUTPUT_FOLDER / "aberystwyth_all.json"

with open(combined_file, "w", encoding="utf-8") as file:
    json.dump(
        all_examples,
        file,
        indent=2,
        ensure_ascii=False
    )

print()
print(f"Total examples: {len(all_examples)}")
print(f"Combined dataset saved to:")
print(combined_file)


# Random train/test split

chunk_ids = list(examples_by_chunk.keys())
random.seed(RANDOM_SEED)
random.shuffle(chunk_ids)

train_count = int(len(chunk_ids) * TRAIN_RATIO)

train_chunk_ids = chunk_ids[:train_count]
test_chunk_ids = chunk_ids[train_count:]


# Build training set

train_examples = []

for chunk_id in train_chunk_ids:
    train_examples.extend(examples_by_chunk[chunk_id])


# Build test set

test_examples = []

for chunk_id in test_chunk_ids:
    test_examples.extend(examples_by_chunk[chunk_id])


# Save train/test data

train_file = OUTPUT_FOLDER / "train.json"
test_file = OUTPUT_FOLDER / "test.json"


with open(train_file, "w", encoding="utf-8") as file:
    json.dump(
        train_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


with open(test_file, "w", encoding="utf-8") as file:
    json.dump(
        test_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


# Information

split_info = {
    "random_seed": RANDOM_SEED,
    "train_ratio": TRAIN_RATIO,
    "total_chunks": len(chunk_ids),
    "train_chunks": train_chunk_ids,
    "test_chunks": test_chunk_ids,
    "total_examples": len(all_examples),
    "train_examples": len(train_examples),
    "test_examples": len(test_examples)
}

split_file = OUTPUT_FOLDER / "split_info.json"

with open(split_file, "w", encoding="utf-8") as file:
    json.dump(
        split_info,
        file,
        indent=2,
        ensure_ascii=False
    )


# Summary

print()
print("----------------------------------------")
print("TRAIN / TEST SPLIT COMPLETE")
print("----------------------------------------")

print(f"Total chunks:    {len(chunk_ids)}")
print(f"Training chunks: {len(train_chunk_ids)}")
print(f"Testing chunks:  {len(test_chunk_ids)}")

print()

print(f"Total examples:    {len(all_examples)}")
print(f"Training examples: {len(train_examples)}")
print(f"Testing examples:  {len(test_examples)}")

print()

print("Training chunks:")
print(", ".join(train_chunk_ids))

print()

print("Testing chunks:")
print(", ".join(test_chunk_ids))

print()

print("Files created:")
print(f"  {combined_file}")
print(f"  {train_file}")
print(f"  {test_file}")
print(f"  {split_file}")