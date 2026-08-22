"""
Name: quality_check_sample.py
Date: 14th August 2026
Author: Leo Arogundade

Description: Randomly selects 500 examples from the full Q&A dataset for manual quality checking. The sample contains 125 examples from each of the four assessment states.
"""

import json
import csv
import random
from pathlib import Path


# Settings

INPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/full_qas.json"
)

OUTPUT_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/quality_check"
)

SAMPLE_FILE = OUTPUT_FOLDER / "quality_check_sample.json"

REVIEW_FILE = OUTPUT_FOLDER / "quality_check_review.csv"

ANSWER_KEY_FILE = OUTPUT_FOLDER / "quality_check_answer_key.csv"


SAMPLES_PER_STATE = 125

RANDOM_SEED = 42


ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]

with INPUT_FILE.open("r", encoding="utf-8") as file:
    data = json.load(file)

print(f"Total examples: {len(data)}")

random.seed(RANDOM_SEED)

sample = []

for state in ASSESSMENT_STATES:

    state_examples = [
        example
        for example in data
        if example.get("assessment_state") == state
    ]

    print(
        f"{state}: {len(state_examples)} examples available"
    )


    if len(state_examples) < SAMPLES_PER_STATE:

        raise ValueError(
            f"Not enough examples for {state}"
        )


    selected = random.sample(
        state_examples,
        SAMPLES_PER_STATE
    )


    sample.extend(selected)

random.shuffle(sample)

print(f"\nSelected examples: {len(sample)}")

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

with SAMPLE_FILE.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        sample,
        file,
        indent=2,
        ensure_ascii=False
    )

review_fields = [
    "review_id",
    "chunk_id",
    "source_id",
    "question_id",
    "question_family",
    "assessment_criterion",
    "source_evidence",
    "question",
    "eln_entry",

    # Fill these in manually
    "reviewer_state",
    "source_grounding",
    "question_quality",
    "eln_realism",
    "overall_quality",
    "notes"
]

with REVIEW_FILE.open("w", encoding="utf-8", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=review_fields)

    writer.writeheader()


    for number, example in enumerate(
        sample,
        start=1
    ):

        writer.writerow({

            "review_id":
                f"QC_{number:03d}",

            "chunk_id":
                example.get("chunk_id", ""),

            "source_id":
                example.get("source_id", ""),

            "question_id":
                example.get("question_id", ""),

            "question_family":
                example.get("question_family", ""),

            "assessment_criterion":
                example.get("assessment_criterion", ""),

            "source_evidence":
                example.get("source_evidence", ""),

            "question":
                example.get("question", ""),

            "eln_entry":
                example.get("eln_entry", ""),

            "reviewer_state":
                "",

            "source_grounding":
                "",

            "question_quality":
                "",

            "eln_realism":
                "",

            "overall_quality":
                "",

            "notes":
                ""
        })

# Answer key
answer_fields = [
    "review_id",
    "example_id",
    "chunk_id",
    "question_id",
    "assessment_state",
    "target_answer"
]


with ANSWER_KEY_FILE.open(
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=answer_fields
    )

    writer.writeheader()


    for number, example in enumerate(
        sample,
        start=1
    ):

        writer.writerow({

            "review_id":
                f"QC_{number:03d}",

            "example_id":
                example.get("example_id", ""),

            "chunk_id":
                example.get("chunk_id", ""),

            "question_id":
                example.get("question_id", ""),

            "assessment_state":
                example.get("assessment_state", ""),

            "target_answer":
                example.get("target_answer", "")
        })


# Summary

print("\nQuality check sample created.")

print(f"\nSample JSON:")
print(SAMPLE_FILE)

print(f"\nReview CSV:")
print(REVIEW_FILE)

print(f"\nAnswer key:")
print(ANSWER_KEY_FILE)