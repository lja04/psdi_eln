"""
Name: create_human_review_sample.py
Date: 21st August 2026
Author: Leo Arogundade
Description: Creates a stratified random sample of generated Qwen3 feedback for manual quality assessment. 60 examples are sampled from each assessment state.
"""

# Imports

import csv
import json
import random
from pathlib import Path


# Settings

INPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3/test_generated_feedback_scored.json"
)

OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3/human_review_sample.csv"
)

SAMPLES_PER_STATE = 60

RANDOM_SEED = 42

ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]


# Load results

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    results = json.load(file)


print("Examples loaded:", len(results))


# Group by assessment state

groups = {
    state: []
    for state in ASSESSMENT_STATES
}


for example in results:

    state = example[
        "assessment_state"
    ]

    if state in groups:

        groups[state].append(
            example
        )


# Sample examples

random.seed(
    RANDOM_SEED
)

sample = []


for state in ASSESSMENT_STATES:

    examples = groups[state]

    number_to_sample = min(
        SAMPLES_PER_STATE,
        len(examples)
    )

    selected = random.sample(
        examples,
        number_to_sample
    )

    sample.extend(
        selected
    )

    print(
        state,
        ":",
        number_to_sample
    )


# Shuffle final sample

random.shuffle(
    sample
)


# Save review spreadsheet

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "example_id",
        "chunk_id",
        "assessment_state",
        "question",
        "eln_entry",
        "target_answer",
        "generated_feedback",
        "semantic_similarity",

        "groundedness_1_to_5",
        "relevance_1_to_5",
        "correctness_1_to_5",
        "usefulness_1_to_5",
        "specificity_1_to_5",
        "no_unwanted_rewriting_1_to_5",
        "overall_quality_1_to_5",

        "notes"
    ])


    for example in sample:

        writer.writerow([
            example.get(
                "example_id"
            ),

            example.get(
                "chunk_id"
            ),

            example.get(
                "assessment_state"
            ),

            example.get(
                "question"
            ),

            example.get(
                "eln_entry"
            ),

            example.get(
                "target_answer"
            ),

            example.get(
                "generated_feedback"
            ),

            example.get(
                "semantic_similarity"
            ),

            "",
            "",
            "",
            "",
            "",
            "",
            "",
            ""
        ])


# Summary

print()
print(
    "Human review sample created."
)

print(
    "Total examples:",
    len(sample)
)

print(
    "Saved:",
    OUTPUT_FILE
)