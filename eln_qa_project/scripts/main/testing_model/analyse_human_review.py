"""
Name: analyse_human_review.py
Date: 21st August 2026
Author: Leo Arogundade
Description: Analyses the manually scored Qwen3 ELN feedback sample. Reports average quality scores overall and by assessment state.
"""

# Imports

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# Settings

INPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3/human_review_sample.csv"
)

OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3/human_review_metrics.json"
)


CRITERIA = [
    "groundedness_1_to_5",
    "relevance_1_to_5",
    "correctness_1_to_5",
    "usefulness_1_to_5",
    "specificity_1_to_5",
    "no_unwanted_rewriting_1_to_5",
    "overall_quality_1_to_5"
]


# Load review data

rows = []


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(
        file
    )

    for row in reader:

        rows.append(
            row
        )


print(
    "Review examples loaded:",
    len(rows)
)


# Check scores

valid_rows = []


for row in rows:

    complete = True

    for criterion in CRITERIA:

        try:

            score = float(
                row[criterion]
            )

            if (
                score < 1
                or score > 5
            ):

                complete = False

        except (
            ValueError,
            TypeError
        ):

            complete = False


    if complete:

        valid_rows.append(
            row
        )


print(
    "Fully scored examples:",
    len(valid_rows)
)


if not valid_rows:

    raise ValueError(
        "No fully scored examples were found."
    )


# Overall scores

overall_metrics = {}


for criterion in CRITERIA:

    scores = [
        float(
            row[criterion]
        )
        for row in valid_rows
    ]

    overall_metrics[
        criterion
    ] = {
        "mean": float(
            np.mean(scores)
        ),
        "median": float(
            np.median(scores)
        ),
        "standard_deviation": float(
            np.std(scores)
        )
    }


# Scores by assessment state

rows_by_state = defaultdict(
    list
)


for row in valid_rows:

    rows_by_state[
        row["assessment_state"]
    ].append(
        row
    )


state_metrics = {}


for state, state_rows in rows_by_state.items():

    state_metrics[state] = {
        "examples": len(
            state_rows
        )
    }


    for criterion in CRITERIA:

        scores = [
            float(
                row[criterion]
            )
            for row in state_rows
        ]

        state_metrics[
            state
        ][criterion] = float(
            np.mean(scores)
        )


# Find weakest criterion

criterion_means = {
    criterion:
        overall_metrics[
            criterion
        ]["mean"]

    for criterion in CRITERIA
}


weakest_criterion = min(
    criterion_means,
    key=criterion_means.get
)


# Find worst assessment state

state_overall_scores = {
    state:
        metrics[
            "overall_quality_1_to_5"
        ]

    for state, metrics
    in state_metrics.items()
}


worst_state = min(
    state_overall_scores,
    key=state_overall_scores.get
)


# Semantic similarity vs human quality

semantic_scores = []
human_scores = []


for row in valid_rows:

    try:

        semantic_scores.append(
            float(
                row[
                    "semantic_similarity"
                ]
            )
        )

        human_scores.append(
            float(
                row[
                    "overall_quality_1_to_5"
                ]
            )
        )

    except (
        ValueError,
        TypeError
    ):

        pass


if len(
    semantic_scores
) > 1:

    correlation = float(
        np.corrcoef(
            semantic_scores,
            human_scores
        )[0, 1]
    )

else:

    correlation = None


# Save results

results = {
    "reviewed_examples":
        len(valid_rows),

    "overall_metrics":
        overall_metrics,

    "by_assessment_state":
        state_metrics,

    "weakest_quality_criterion":
        weakest_criterion,

    "worst_assessment_state":
        worst_state,

    "semantic_similarity_vs_human_quality_correlation":
        correlation
}


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=2
    )


# Summary

print()
print("HUMAN REVIEW RESULTS")
print()

for criterion in CRITERIA:

    print(
        criterion,
        ":",
        f"{overall_metrics[criterion]['mean']:.2f}/5"
    )


print()
print(
    "Weakest criterion:",
    weakest_criterion
)

print(
    "Worst assessment state:",
    worst_state
)


if correlation is not None:

    print(
        "Semantic similarity vs human score correlation:",
        f"{correlation:.3f}"
    )


print()
print(
    "Saved:",
    OUTPUT_FILE
)