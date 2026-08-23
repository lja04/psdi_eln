"""
Name: combine_and_split_without_not_assessable.py
Date: 23rd August 2026
Author: Leo Arogundade
Description:
Combines all validated Q&A JSON files into one dataset, ignoring the
validation lists folder and excluding all not_assessable examples.

The remaining examples are then split into train, validation and test
datasets by chunk_id.
"""

# Imports

import json
import random
from collections import Counter
from pathlib import Path


# Settings

INPUT_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set_validated"
)

OUTPUT_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/"
    "training/dataset_split_no_not_assessable"
)

COMBINED_FILE = OUTPUT_FOLDER / "full_validated_dataset_no_not_assessable.json"
TRAIN_FILE = OUTPUT_FOLDER / "train.json"
VAL_FILE = OUTPUT_FOLDER / "val.json"
TEST_FILE = OUTPUT_FOLDER / "test.json"

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

RANDOM_SEED = 42


# Create output folder

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# Find JSON files

json_files = []

for json_file in INPUT_FOLDER.rglob("*.json"):

    relative_path = json_file.relative_to(INPUT_FOLDER)

    # Ignore validation lists.
    if "lists" in relative_path.parts:
        continue

    # Ignore previous dataset split folders.
    if "dataset_split" in relative_path.parts:
        continue

    if "dataset_split_no_not_assessable" in relative_path.parts:
        continue

    json_files.append(json_file)


json_files = sorted(json_files)

print("JSON files found:", len(json_files))


# Combine all files

combined_examples = []

removed_count = 0


for json_file in json_files:

    with open(
        json_file,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)


    if not isinstance(data, list):

        print(
            "WARNING: Skipping non-list file:",
            json_file
        )

        continue


    kept_examples = []

    for example in data:

        if example["assessment_state"] == "not_assessable":

            removed_count += 1

            continue

        kept_examples.append(example)


    combined_examples.extend(
        kept_examples
    )


    print(
        "Added:",
        json_file.name,
        "| Kept:",
        len(kept_examples)
    )


print()
print(
    "Removed not_assessable examples:",
    removed_count
)

print(
    "Total remaining examples:",
    len(combined_examples)
)


# Save combined dataset

with open(
    COMBINED_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        combined_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


print(
    "Combined dataset saved:",
    COMBINED_FILE
)


# Group examples by chunk

chunks = {}

for example in combined_examples:

    chunk_id = example["chunk_id"]

    if chunk_id not in chunks:
        chunks[chunk_id] = []

    chunks[chunk_id].append(example)


print(
    "Total chunks:",
    len(chunks)
)


# Shuffle chunks

random.seed(
    RANDOM_SEED
)

chunk_ids = list(
    chunks.keys()
)

random.shuffle(
    chunk_ids
)


# Split chunks

total_chunks = len(
    chunk_ids
)

train_end = int(
    total_chunks
    * TRAIN_RATIO
)

val_end = (
    train_end
    + int(
        total_chunks
        * VAL_RATIO
    )
)


train_chunks = chunk_ids[
    :train_end
]

val_chunks = chunk_ids[
    train_end:val_end
]

test_chunks = chunk_ids[
    val_end:
]


# Create datasets

train_examples = []
val_examples = []
test_examples = []


for chunk_id in train_chunks:

    train_examples.extend(
        chunks[chunk_id]
    )


for chunk_id in val_chunks:

    val_examples.extend(
        chunks[chunk_id]
    )


for chunk_id in test_chunks:

    test_examples.extend(
        chunks[chunk_id]
    )


# Shuffle examples

random.shuffle(
    train_examples
)

random.shuffle(
    val_examples
)

random.shuffle(
    test_examples
)


# Save datasets

with open(
    TRAIN_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        train_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


with open(
    VAL_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        val_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


with open(
    TEST_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        test_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


# Print class counts

def print_counts(
    name,
    examples
):

    counts = Counter(
        example["assessment_state"]
        for example in examples
    )

    print()
    print(name)

    for state in [
        "satisfactory",
        "partially_satisfactory",
        "deficient"
    ]:

        count = counts[state]

        percentage = (
            count
            / len(examples)
        ) * 100

        print(
            f"{state}: "
            f"{count} "
            f"({percentage:.2f}%)"
        )

    print(
        "Total:",
        len(examples)
    )


# Summary

print()
print(
    "Dataset split complete"
)

print()
print(
    "Training chunks:",
    len(train_chunks)
)

print(
    "Validation chunks:",
    len(val_chunks)
)

print(
    "Testing chunks:",
    len(test_chunks)
)


print_counts(
    "TRAINING DATA",
    train_examples
)

print_counts(
    "VALIDATION DATA",
    val_examples
)

print_counts(
    "TESTING DATA",
    test_examples
)


print()
print(
    "Removed not_assessable:",
    removed_count
)

print(
    "Combined:",
    COMBINED_FILE
)

print(
    "Train:",
    TRAIN_FILE
)

print(
    "Validation:",
    VAL_FILE
)

print(
    "Test:",
    TEST_FILE
)