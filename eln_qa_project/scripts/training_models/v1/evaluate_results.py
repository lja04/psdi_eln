"""
Name: evaluate_models.py
Date: 27th July 2026
Author: Leo Arogundade
Description: Compare the baseline Qwen model with the LoRA fine-tuned model using the same held-out ABER_001 test examples.

Metrics:
1. Assessment correctness (manual: 0 or 1)
2. Concept/keyword coverage (automatic)
3. Overall answer quality (manual: 0 to 4)

The script saves the individual results and prints a final summary.
"""

# Imports

import csv
import json
import re
from statistics import mean

# Paths
BASELINE_FILE = "ABER_001_baseline_results.json"
FINETUNED_FILE = "ABER_001_finetuned_results.json"
CSV_OUTPUT = "ABER_001_model_comparison.csv"
JSON_OUTPUT = "ABER_001_model_comparison.json"

# Words that are not very useful for concept comparison

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because",
    "been", "but", "by", "for", "from", "had", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "there", "they", "this", "to", "was", "were",
    "which", "while", "with"
}

# Load JSON files

with open(BASELINE_FILE, "r", encoding="utf-8") as file:
    baseline_results = json.load(file)

with open(FINETUNED_FILE, "r", encoding="utf-8") as file:
    finetuned_results = json.load(file)

print(f"Loaded {len(baseline_results)} baseline results.")
print(f"Loaded {len(finetuned_results)} fine-tuned results.\n")


# Extracting important words

def extract_concepts(text):
    # Convert everything to lowercase.
    text = text.lower()

    # Extract words only.
    words = re.findall(r"\b[a-zA-Z][a-zA-Z_-]*\b", text)

    # Remove common English words.
    concepts = {
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 2
    }

    return concepts

# Calculate concept coverage
def concept_coverage(expected_answer, model_answer):

    expected_concepts = extract_concepts(expected_answer)
    model_concepts = extract_concepts(model_answer)

    if not expected_concepts:
        return 0.0

    matched_concepts = expected_concepts.intersection(model_concepts)

    score = len(matched_concepts) / len(expected_concepts)

    return score

# Function: ask for a valid integer

def get_score(message, minimum, maximum):
    
    while True:

        try:
            score = int(input(message))

            if minimum <= score <= maximum:
                return score

            print(f"Please enter a value from {minimum} to {maximum}.")

        except ValueError:
            print("Please enter a whole number.")

# Evaluation

comparison_results = []

print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(
    "\nQuality score:\n"
    "0 = Completely incorrect / unusable\n"
    "1 = Major problems\n"
    "2 = Partially useful but significant problems\n"
    "3 = Mostly correct and useful\n"
    "4 = Fully correct, grounded and useful\n"
)

for number, (baseline, finetuned) in enumerate(
    zip(baseline_results, finetuned_results),
    start=1
):

    print("\n" + "=" * 70)
    print(f"EXAMPLE {number}/{len(baseline_results)}")
    print("=" * 70)

    # Display basic information

    print("\nExample ID:")
    print(baseline["example_id"])

    print("\nCorrect assessment state:")
    print(baseline["assessment_state"])

    print("\nPROMPT:")
    print(baseline["prompt"])

    print("\nEXPECTED ANSWER:")
    print(baseline["expected_answer"])

    # Baseline answer

    print("\n--- BASE MODEL ANSWER ---")
    print(baseline["model_answer"])

    baseline_correct = get_score(
        "\nIs the BASE model's overall assessment correct? (0 = No, 1 = Yes): ",
        0,
        1
    )

    baseline_quality = get_score(
        "Overall BASE answer quality (0-4): ",
        0,
        4
    )

    # Fine-tuned answer

    print("\n--- FINE-TUNED MODEL ANSWER ---")
    print(finetuned["model_answer"])

    finetuned_correct = get_score(
        "\nIs the FINE-TUNED model's overall assessment correct? (0 = No, 1 = Yes): ",
        0,
        1
    )

    finetuned_quality = get_score(
        "Overall FINE-TUNED answer quality (0-4): ",
        0,
        4
    )

    # Automatic concept coverage

    baseline_concept_score = concept_coverage(
        baseline["expected_answer"],
        baseline["model_answer"]
    )

    finetuned_concept_score = concept_coverage(
        baseline["expected_answer"],
        finetuned["model_answer"]
    )

    # Store all results for this example

    comparison_results.append({
        "example_id": baseline["example_id"],
        "question_id": baseline["question_id"],
        "assessment_state": baseline["assessment_state"],

        "expected_answer": baseline["expected_answer"],

        "baseline_answer": baseline["model_answer"],
        "finetuned_answer": finetuned["model_answer"],

        "baseline_correct": baseline_correct,
        "finetuned_correct": finetuned_correct,

        "baseline_concept_coverage": round(
            baseline_concept_score,
            3
        ),

        "finetuned_concept_coverage": round(
            finetuned_concept_score,
            3
        ),

        "baseline_quality": baseline_quality,
        "finetuned_quality": finetuned_quality
    })

# Calculate final metrics

baseline_accuracy = mean(
    result["baseline_correct"]
    for result in comparison_results
)

finetuned_accuracy = mean(
    result["finetuned_correct"]
    for result in comparison_results
)


baseline_concept_average = mean(
    result["baseline_concept_coverage"]
    for result in comparison_results
)

finetuned_concept_average = mean(
    result["finetuned_concept_coverage"]
    for result in comparison_results
)


baseline_quality_average = mean(
    result["baseline_quality"]
    for result in comparison_results
)

finetuned_quality_average = mean(
    result["finetuned_quality"]
    for result in comparison_results
)

# Display final comparison

print("\n")
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print("\nAssessment accuracy:")
print(f"Base model:       {baseline_accuracy:.1%}")
print(f"Fine-tuned model: {finetuned_accuracy:.1%}")

print("\nMean concept coverage:")
print(f"Base model:       {baseline_concept_average:.3f}")
print(f"Fine-tuned model: {finetuned_concept_average:.3f}")

print("\nMean answer quality:")
print(f"Base model:       {baseline_quality_average:.2f} / 4")
print(f"Fine-tuned model: {finetuned_quality_average:.2f} / 4")

# Accuracy broken down by assessment state

print("\nAccuracy by assessment state:")

states = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]

for state in states:

    state_results = [
        result
        for result in comparison_results
        if result["assessment_state"] == state
    ]

    if not state_results:
        continue

    base_state_accuracy = mean(
        result["baseline_correct"]
        for result in state_results
    )

    tuned_state_accuracy = mean(
        result["finetuned_correct"]
        for result in state_results
    )

    print(f"\n{state}:")
    print(f"  Base:       {base_state_accuracy:.1%}")
    print(f"  Fine-tuned: {tuned_state_accuracy:.1%}")

# Save results as JSON

with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
    json.dump(
        comparison_results,
        file,
        indent=2
    )

# Save results as CSV

fieldnames = [
    "example_id",
    "question_id",
    "assessment_state",
    "expected_answer",
    "baseline_answer",
    "finetuned_answer",
    "baseline_correct",
    "finetuned_correct",
    "baseline_concept_coverage",
    "finetuned_concept_coverage",
    "baseline_quality",
    "finetuned_quality"
]

with open(
    CSV_OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(comparison_results)


print("\n" + "=" * 70)

print("Evaluation complete.")

print(f"\nSaved CSV results to:")
print(CSV_OUTPUT)

print(f"\nSaved JSON results to:")
print(JSON_OUTPUT)