"""
Name: review_relabels.py
Date: 18th August 2026
Author: Leo Arogundade
Description: Creates a stratified random sample of relabelled examples and allows manual review of whether each proposed relabel is correct.
"""

# Imports
import json
import math
import random
from collections import defaultdict
from pathlib import Path

RELABEL_FILE = Path("/home/la3g22/psdi_eln/eln_qa_project/qas/validated/split/relabel_examples.json")

SAMPLE_FILE = Path("/home/la3g22/psdi_eln/eln_qa_project/qas/validated/samples/relabel_review_sample.json")

RESULTS_FILE = Path("/home/la3g22/psdi_eln/eln_qa_project/qas/validated/samples/relabel_review_results.json")

SAMPLE_SIZE = 140
RANDOM_SEED = 42

with open(RELABEL_FILE, "r", encoding="utf-8") as file:
    relabel_examples = json.load(file)

print("Total relabelled examples:", len(relabel_examples))


# Group examples by relabels

groups = defaultdict(list)

for example in relabel_examples:

    original_state = example["original_assessment_state"]
    new_state = example["assessment_state"]

    relabel_type = f"{original_state} -> {new_state}"

    groups[relabel_type].append(example)


print()
print("Relabel groups:")

for relabel_type, examples in sorted(groups.items()):
    print(relabel_type, ":", len(examples))


# Stratified sampling

# Only create the sample if one does not already exist.
# This means the same sample is kept if the script is restarted.

if not SAMPLE_FILE.exists():

    random.seed(RANDOM_SEED)

    sampled_examples = []

    group_names = list(groups.keys())

    sample_counts = {}

    for relabel_type, examples in groups.items():

        proportion = len(examples) / len(relabel_examples)

        group_sample_size = round(proportion * SAMPLE_SIZE)

        # Make sure every relabel type gets at least one example.
        group_sample_size = max(1,group_sample_size)

        # Cannot sample more examples than exist.
        group_sample_size = min(group_sample_size, len(examples))

        sample_counts[relabel_type] = group_sample_size


    # Sample size = 140

    current_total = sum(sample_counts.values())

    # Too many examples.
    while current_total > SAMPLE_SIZE:

        largest_group = max(sample_counts, key=sample_counts.get)

        if sample_counts[largest_group] > 1:
            sample_counts[largest_group] -= 1

        current_total = sum(sample_counts.values())


    # Too few examples.
    while current_total < SAMPLE_SIZE:

        for relabel_type in group_names:

            if sample_counts[relabel_type] < len(groups[relabel_type]):

                sample_counts[relabel_type] += 1
                current_total += 1

                if current_total == SAMPLE_SIZE:
                    break


    # Randomly sample

    for relabel_type, examples in groups.items():

        selected = random.sample(
            examples,
            sample_counts[relabel_type]
        )

        for example in selected:

            example_copy = example.copy()

            example_copy["relabel_type"] = relabel_type

            sampled_examples.append(example_copy)


    # Shuffle the complete sample.
    random.shuffle(sampled_examples)


    # Save the sample.
    with open(SAMPLE_FILE, "w", encoding="utf-8") as file:
        json.dump(
            sampled_examples,
            file,
            indent=2,
            ensure_ascii=False
        )


    print()
    print("New stratified sample created.")
    print("Sample size:", len(sampled_examples))


else:

    with open(SAMPLE_FILE, "r", encoding="utf-8") as file:
        sampled_examples = json.load(file)

    print()
    print("Existing review sample loaded.")
    print("Sample size:", len(sampled_examples))

if RESULTS_FILE.exists():

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        review_results = json.load(file)

else:

    review_results = []


# IDs that have already been reviewed.

reviewed_ids = {
    result["example_id"]
    for result in review_results
}


print("Already reviewed:", len(reviewed_ids))
print()


# Manual review

for number, example in enumerate(sampled_examples, start=1):

    example_id = example["example_id"]

    # Skip examples already reviewed.
    if example_id in reviewed_ids:
        continue


    print()
    print("=" * 80)
    print("EXAMPLE", number, "OF", len(sampled_examples))
    print("=" * 80)

    print()
    print("Example ID:", example_id)

    print()
    print("Relabel type:")
    print(example["relabel_type"])

    print()
    print("Question family:")
    print(example["question_family"])

    print()
    print("ELN ENTRY:")
    print(example["eln_entry"])

    print()
    print("QUESTION:")
    print(example["question"])

    print()
    print("TARGET ANSWER:")
    print(example.get("target_answer", ""))

    print()
    print("ORIGINAL STATE:")
    print(example["original_assessment_state"])

    print()
    print("PROPOSED NEW STATE:")
    print(example["assessment_state"])

    print()
    print("VALIDATOR PREDICTIONS:")
    print("Llama:", example.get("llama_prediction", ""))
    print("Mistral:", example.get("mistral_prediction", ""))
    print("Granite:", example.get("granite_prediction", ""))

    print()

    while True:

        answer = input(
            "Do you agree with the proposed relabel? "
            "(y = agree, n = disagree): "
        ).strip().lower()

        if answer in ["y", "n"]:
            break

        print("Please enter y or n.")


    if answer == "y":
        agree = True

    else:
        agree = False


    # Save result

    review_results.append({
        "example_id": example_id,
        "relabel_type": example["relabel_type"],
        "original_state": example["original_assessment_state"],
        "proposed_state": example["assessment_state"],
        "agree": agree
    })


    # Save after every example.
    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            review_results,
            file,
            indent=2,
            ensure_ascii=False
        )


    print("Review saved.")


# Final results

total_reviewed = len(review_results)

agreed = sum(
    1
    for result in review_results
    if result["agree"]
)

disagreed = total_reviewed - agreed

agreement_rate = agreed / total_reviewed


# 95% confidence interval

# Wilson confidence interval for a proportion.

z = 1.96

denominator = 1 + (z ** 2 / total_reviewed)

centre = (
    agreement_rate
    + (z ** 2 / (2 * total_reviewed))
) / denominator

margin = (
    z
    * math.sqrt(
        (
            agreement_rate * (1 - agreement_rate)
            + z ** 2 / (4 * total_reviewed)
        )
        / total_reviewed
    )
    / denominator
)

lower_ci = centre - margin
upper_ci = centre + margin

group_results = defaultdict(list)

for result in review_results:
    group_results[result["relabel_type"]].append(result)


# Summary

print()
print("=" * 80)
print("REVIEW COMPLETE")
print("=" * 80)

print()
print("Total reviewed:", total_reviewed)
print("Agreed:", agreed)
print("Disagreed:", disagreed)

print()
print("Agreement rate:", f"{agreement_rate:.1%}")
print(
    "95% confidence interval:",
    f"{lower_ci:.1%}",
    "to",
    f"{upper_ci:.1%}"
)


print()
print("RESULTS BY RELABEL TYPE")
print("-" * 80)

for relabel_type, results in sorted(group_results.items()):

    group_total = len(results)

    group_agreed = sum(
        1
        for result in results
        if result["agree"]
    )

    group_rate = group_agreed / group_total

    print(
        relabel_type,
        "| Reviewed:",
        group_total,
        "| Agreed:",
        group_agreed,
        "| Agreement:",
        f"{group_rate:.1%}"
    )


print()
print("Review results saved to:", RESULTS_FILE)