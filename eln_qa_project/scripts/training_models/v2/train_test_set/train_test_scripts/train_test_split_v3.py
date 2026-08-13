"""
Name: split_aber_001_examples.py
Date: 3rd August 2026
Author: Leo Arogundade
Description:
Splits the grounded ABER_001 examples into balanced
training and testing datasets.
"""

import json
import random
from collections import Counter
from pathlib import Path


# SETTINGS

INPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/examples/"
    "ABER_001_examples.json"
)

OUTPUT_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/"
    "second_training_model_test/scripts/data"
)

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]


# CHECK INPUT FILE

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Examples file was not found: {INPUT_FILE}"
    )


# LOAD EXAMPLES

with INPUT_FILE.open("r", encoding="utf-8") as file:
    examples = json.load(file)

if not isinstance(examples, list):
    raise ValueError(
        "The examples file must contain a JSON list."
    )

print("Loaded examples:", len(examples))


# CHECK REQUIRED FIELDS

required_fields = [
    "example_id",
    "scenario_id",
    "question_id",
    "question_family",
    "assessment_state",
    "eln_entry",
    "question",
    "target_answer"
]

for example in examples:
    for field in required_fields:
        if field not in example:
            raise ValueError(
                f"{example.get('example_id', 'Unknown example')} "
                f"is missing the field: {field}"
            )


# CHECK FOR DUPLICATE IDS

example_ids = [
    example["example_id"]
    for example in examples
]

scenario_ids = [
    example["scenario_id"]
    for example in examples
]

question_ids = [
    example["question_id"]
    for example in examples
]

if len(example_ids) != len(set(example_ids)):
    raise ValueError(
        "Duplicate example IDs were found."
    )

if len(scenario_ids) != len(set(scenario_ids)):
    raise ValueError(
        "Duplicate scenario IDs were found."
    )

if len(question_ids) != len(set(question_ids)):
    raise ValueError(
        "Duplicate question IDs were found."
    )


# GROUP EXAMPLES BY ASSESSMENT STATE

examples_by_state = {
    state: []
    for state in ASSESSMENT_STATES
}

for example in examples:
    state = example["assessment_state"]

    if state not in examples_by_state:
        raise ValueError(
            f"Unknown assessment state: {state}"
        )

    examples_by_state[state].append(example)


# SPLIT EACH ASSESSMENT STATE

random.seed(RANDOM_SEED)

train_examples = []
test_examples = []

for state in ASSESSMENT_STATES:
    state_examples = examples_by_state[state].copy()

    random.shuffle(state_examples)

    split_position = int(
        len(state_examples) * TRAIN_RATIO
    )

    train_state_examples = (
        state_examples[:split_position]
    )

    test_state_examples = (
        state_examples[split_position:]
    )

    train_examples.extend(
        train_state_examples
    )

    test_examples.extend(
        test_state_examples
    )

    print(
        f"{state}: "
        f"{len(train_state_examples)} train, "
        f"{len(test_state_examples)} test"
    )


# SHUFFLE FINAL DATASETS

random.shuffle(train_examples)
random.shuffle(test_examples)


# CHECK FOR LEAKAGE

train_scenario_ids = {
    example["scenario_id"]
    for example in train_examples
}

test_scenario_ids = {
    example["scenario_id"]
    for example in test_examples
}

scenario_overlap = train_scenario_ids.intersection(
    test_scenario_ids
)

train_question_ids = {
    example["question_id"]
    for example in train_examples
}

test_question_ids = {
    example["question_id"]
    for example in test_examples
}

question_overlap = train_question_ids.intersection(
    test_question_ids
)

if scenario_overlap:
    raise ValueError(
        "Some scenarios appear in both train and test: "
        f"{scenario_overlap}"
    )

if question_overlap:
    raise ValueError(
        "Some questions appear in both train and test: "
        f"{question_overlap}"
    )

print("No scenario or question leakage found.")


# CREATE OUTPUT FOLDER

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# SAVE TRAINING DATA

TRAIN_FILE = OUTPUT_FOLDER / "ABER_001_train.json"

with TRAIN_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        train_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


# SAVE TEST DATA

TEST_FILE = OUTPUT_FOLDER / "ABER_001_test.json"

with TEST_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        test_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


# PRINT SUMMARY

train_state_counts = Counter(
    example["assessment_state"]
    for example in train_examples
)

test_state_counts = Counter(
    example["assessment_state"]
    for example in test_examples
)

print()
print("Split complete.")
print("Training examples:", len(train_examples))
print("Testing examples:", len(test_examples))
print("Training state counts:", dict(train_state_counts))
print("Testing state counts:", dict(test_state_counts))
print("Training file:", TRAIN_FILE)
print("Testing file:", TEST_FILE)