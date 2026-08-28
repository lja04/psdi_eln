"""
Name: review_generated_feedback.py
Date: 25th August 2026
Author: Leo Arogundade
Description: Creates a stratified random sample of generated Qwen3 feedback and allows fast manual review of how closely each generated answer 
matches the meaning of the target answer.

Scoring:
1 = Poor match
2 = Partial match
3 = Good match
"""

# Imports

import json
import math
import random
from collections import defaultdict
from pathlib import Path


# Settings

GENERATED_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_model/qwen3_without_not_assessable/test_generated_feedback_scroed.json"
)

SAMPLE_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3_without_not_assessable/human_similarity_sample.json"
)

RESULTS_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3_without_not_assessable/human_similarity_results.json"
)

SAMPLE_SIZE = 200
RANDOM_SEED = 42


# Load generated feedback

with open(
    GENERATED_FILE,
    "r",
    encoding="utf-8"
) as file:

    generated_examples = json.load(file)


print(
    "Total generated examples:",
    len(generated_examples)
)


# Group by assessment state

groups = defaultdict(list)

for example in generated_examples:

    state = example[
        "assessment_state"
    ]

    groups[state].append(
        example
    )


print()
print("Assessment-state groups:")

for state, examples in sorted(
    groups.items()
):

    print(
        state,
        ":",
        len(examples)
    )


# Create stratified sample

if not SAMPLE_FILE.exists():

    random.seed(
        RANDOM_SEED
    )

    sampled_examples = []

    sample_counts = {}

    group_names = list(
        groups.keys()
    )


    for state, examples in groups.items():

        proportion = (
            len(examples)
            / len(generated_examples)
        )

        group_sample_size = round(
            proportion
            * SAMPLE_SIZE
        )

        group_sample_size = max(
            1,
            group_sample_size
        )

        group_sample_size = min(
            group_sample_size,
            len(examples)
        )

        sample_counts[
            state
        ] = group_sample_size


    current_total = sum(
        sample_counts.values()
    )


    # Too many

    while current_total > SAMPLE_SIZE:

        largest_group = max(
            sample_counts,
            key=sample_counts.get
        )

        if sample_counts[
            largest_group
        ] > 1:

            sample_counts[
                largest_group
            ] -= 1

        current_total = sum(
            sample_counts.values()
        )


    # Too few

    while current_total < SAMPLE_SIZE:

        for state in group_names:

            if (
                sample_counts[state]
                < len(groups[state])
            ):

                sample_counts[
                    state
                ] += 1

                current_total += 1

                if current_total == SAMPLE_SIZE:
                    break


    # Random sample

    for state, examples in groups.items():

        selected = random.sample(
            examples,
            sample_counts[state]
        )

        sampled_examples.extend(
            selected
        )


    random.shuffle(
        sampled_examples
    )


    with open(
        SAMPLE_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            sampled_examples,
            file,
            indent=2,
            ensure_ascii=False
        )


    print()
    print(
        "New stratified sample created."
    )

    print(
        "Sample size:",
        len(sampled_examples)
    )

    print()
    print(
        "Sample by assessment state:"
    )

    for state in sorted(
        sample_counts
    ):

        print(
            state,
            ":",
            sample_counts[state]
        )


else:

    with open(
        SAMPLE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        sampled_examples = json.load(
            file
        )


    print()
    print(
        "Existing review sample loaded."
    )

    print(
        "Sample size:",
        len(sampled_examples)
    )


# Load previous results

if RESULTS_FILE.exists():

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        review_results = json.load(
            file
        )

else:

    review_results = []


reviewed_ids = {
    result["example_id"]
    for result in review_results
}


print(
    "Already reviewed:",
    len(reviewed_ids)
)

print()


# Score helper

def get_match_score():

    while True:

        answer = input(
            "Match score "
            "(1 = poor, 2 = partial, 3 = good): "
        ).strip()

        try:

            score = int(
                answer
            )

            if score in [
                1,
                2,
                3
            ]:

                return score

        except ValueError:
            pass

        print(
            "Please enter 1, 2 or 3."
        )


# Manual review

for number, example in enumerate(
    sampled_examples,
    start=1
):

    example_id = example[
        "example_id"
    ]


    if example_id in reviewed_ids:
        continue


    print()
    print("=" * 80)

    print(
        "EXAMPLE",
        number,
        "OF",
        len(sampled_examples)
    )

    print("=" * 80)


    print()
    print(
        "Example ID:",
        example_id
    )


    print()
    print(
        "Assessment state:"
    )

    print(
        example[
            "assessment_state"
        ]
    )


    print()
    print(
        "QUESTION:"
    )

    print(
        example[
            "question"
        ]
    )


    print()
    print(
        "TARGET ANSWER:"
    )

    print(
        example[
            "target_answer"
        ]
    )


    print()
    print(
        "GENERATED ANSWER:"
    )

    print(
        example[
            "generated_feedback"
        ]
    )


    print()
    print(
        "SEMANTIC SIMILARITY:"
    )

    print(
        example.get(
            "semantic_similarity",
            ""
        )
    )


    print()
    print("-" * 80)

    print(
        "How well does the generated answer match the meaning "
        "of the target answer?"
    )

    print()
    print(
        "1 = Poor match"
    )

    print(
        "2 = Partial match"
    )

    print(
        "3 = Good match"
    )

    print()


    match_score = get_match_score()


    notes = input(
        "Optional notes "
        "(press Enter to skip): "
    ).strip()


    # Save result

    review_results.append({
        "example_id":
            example_id,

        "assessment_state":
            example[
                "assessment_state"
            ],

        "semantic_similarity":
            example.get(
                "semantic_similarity"
            ),

        "match_score":
            match_score,

        "notes":
            notes
    })


    # Save after every example

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            review_results,
            file,
            indent=2,
            ensure_ascii=False
        )


    print(
        "Review saved."
    )


# Final results

total_reviewed = len(
    review_results
)


if total_reviewed == 0:

    print()
    print(
        "No examples reviewed."
    )

    raise SystemExit


scores = [
    result[
        "match_score"
    ]
    for result in review_results
]


mean_score = (
    sum(scores)
    / total_reviewed
)


poor_count = sum(
    1
    for score in scores
    if score == 1
)

partial_count = sum(
    1
    for score in scores
    if score == 2
)

good_count = sum(
    1
    for score in scores
    if score == 3
)


# 95% confidence interval for mean score

if total_reviewed > 1:

    variance = sum(
        (
            score
            - mean_score
        ) ** 2
        for score in scores
    ) / (
        total_reviewed - 1
    )

    standard_deviation = math.sqrt(
        variance
    )

    standard_error = (
        standard_deviation
        / math.sqrt(
            total_reviewed
        )
    )

    margin = (
        1.96
        * standard_error
    )

    lower_ci = (
        mean_score
        - margin
    )

    upper_ci = (
        mean_score
        + margin
    )

else:

    lower_ci = mean_score
    upper_ci = mean_score


# Results by assessment state

group_results = defaultdict(
    list
)


for result in review_results:

    group_results[
        result[
            "assessment_state"
        ]
    ].append(
        result
    )


# Find worst assessment state

state_mean_scores = {}


for state, results in group_results.items():

    state_mean_scores[
        state
    ] = sum(
        result[
            "match_score"
        ]
        for result in results
    ) / len(results)


worst_state = min(
    state_mean_scores,
    key=state_mean_scores.get
)


# Semantic similarity correlation

semantic_scores = []
human_scores = []


for result in review_results:

    similarity = result.get(
        "semantic_similarity"
    )

    if similarity is not None:

        semantic_scores.append(
            similarity
        )

        human_scores.append(
            result[
                "match_score"
            ]
        )


if len(
    semantic_scores
) > 1:

    mean_semantic = (
        sum(semantic_scores)
        / len(semantic_scores)
    )

    mean_human = (
        sum(human_scores)
        / len(human_scores)
    )


    numerator = sum(
        (
            semantic
            - mean_semantic
        )
        * (
            human
            - mean_human
        )

        for semantic, human
        in zip(
            semantic_scores,
            human_scores
        )
    )


    semantic_variance = sum(
        (
            semantic
            - mean_semantic
        ) ** 2

        for semantic
        in semantic_scores
    )


    human_variance = sum(
        (
            human
            - mean_human
        ) ** 2

        for human
        in human_scores
    )


    denominator = math.sqrt(
        semantic_variance
        * human_variance
    )


    if denominator > 0:

        correlation = (
            numerator
            / denominator
        )

    else:

        correlation = None

else:

    correlation = None


# Summary

print()
print("=" * 80)
print("REVIEW COMPLETE")
print("=" * 80)


print()
print(
    "Total reviewed:",
    total_reviewed
)


print()
print(
    "Mean match score:",
    f"{mean_score:.2f}/3"
)

print(
    "95% confidence interval:",
    f"{lower_ci:.2f}",
    "to",
    f"{upper_ci:.2f}"
)


print()
print(
    "Poor matches:",
    f"{poor_count}/{total_reviewed}",
    f"({poor_count / total_reviewed:.1%})"
)

print(
    "Partial matches:",
    f"{partial_count}/{total_reviewed}",
    f"({partial_count / total_reviewed:.1%})"
)

print(
    "Good matches:",
    f"{good_count}/{total_reviewed}",
    f"({good_count / total_reviewed:.1%})"
)


print()
print(
    "RESULTS BY ASSESSMENT STATE"
)

print("-" * 80)


for state, results in sorted(
    group_results.items()
):

    group_total = len(
        results
    )


    group_mean = sum(
        result[
            "match_score"
        ]
        for result in results
    ) / group_total


    group_good = sum(
        1
        for result in results
        if result[
            "match_score"
        ] == 3
    )


    print(
        state,
        "| Reviewed:",
        group_total,
        "| Mean:",
        f"{group_mean:.2f}/3",
        "| Good matches:",
        f"{group_good / group_total:.1%}"
    )


print()
print(
    "Worst assessment state:",
    worst_state
)

print(
    "Mean score:",
    f"{state_mean_scores[worst_state]:.2f}/3"
)


if correlation is not None:

    print()
    print(
        "Semantic similarity vs human score correlation:",
        f"{correlation:.3f}"
    )


print()
print(
    "Review results saved to:",
    RESULTS_FILE
)