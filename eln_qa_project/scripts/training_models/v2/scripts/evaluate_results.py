"""
Name: evaluate_models.py
Date: 3rd August 2026
Author: Leo Arogundade
Description:
Compare the baseline Gemma model with the LoRA fine-tuned Gemma
model using the same held-out ABER_001 test examples.

Metrics:
1. Response correctness or suitability (manual: 0 or 1)
2. Concept coverage against multiple reference answers (automatic)
3. Overall answer quality (manual: 0 to 4)

The script saves the individual results and prints a final summary.
"""

# Imports
import csv
import json
import re
from pathlib import Path
from statistics import mean


# PATHS

SCRIPT_DIR = Path(__file__).resolve().parent

BASELINE_FILE = (
    SCRIPT_DIR
    / "ABER_001_baseline_gemma_results.json"
)

FINETUNED_FILE = (
    SCRIPT_DIR
    / "ABER_001_gemma3_12b_finetuned_results.json"
)

CSV_OUTPUT = (
    SCRIPT_DIR
    / "ABER_001_model_comparison.csv"
)

JSON_OUTPUT = (
    SCRIPT_DIR
    / "ABER_001_model_comparison.json"
)


# STOP WORDS

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because",
    "been", "but", "by", "for", "from", "had", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "there", "they", "this", "to", "was", "were",
    "which", "while", "with"
}


# CHECK THAT FILES EXIST

if not BASELINE_FILE.exists():
    raise FileNotFoundError(
        f"Baseline results file was not found: {BASELINE_FILE}"
    )

if not FINETUNED_FILE.exists():
    raise FileNotFoundError(
        f"Fine-tuned results file was not found: {FINETUNED_FILE}"
    )


# LOAD RESULT FILES

with BASELINE_FILE.open("r", encoding="utf-8") as file:
    baseline_results = json.load(file)

with FINETUNED_FILE.open("r", encoding="utf-8") as file:
    finetuned_results = json.load(file)


print(
    f"Loaded {len(baseline_results)} baseline results."
)

print(
    f"Loaded {len(finetuned_results)} fine-tuned results."
)


# CHECK RESULT COUNTS

if len(baseline_results) != len(finetuned_results):
    raise ValueError(
        "The baseline and fine-tuned result files contain "
        "different numbers of examples."
    )


# MATCH RESULTS USING EXAMPLE ID

baseline_by_id = {
    result["example_id"]: result
    for result in baseline_results
}

finetuned_by_id = {
    result["example_id"]: result
    for result in finetuned_results
}


baseline_ids = set(baseline_by_id)
finetuned_ids = set(finetuned_by_id)


if baseline_ids != finetuned_ids:

    missing_from_finetuned = (
        baseline_ids - finetuned_ids
    )

    missing_from_baseline = (
        finetuned_ids - baseline_ids
    )

    raise ValueError(
        "The baseline and fine-tuned files do not contain "
        "the same example IDs.\n"
        f"Missing from fine-tuned: {missing_from_finetuned}\n"
        f"Missing from baseline: {missing_from_baseline}"
    )


# EXTRACT IMPORTANT WORDS

def extract_concepts(text):

    # Convert everything to lowercase.
    text = text.lower()

    # Extract words only.
    words = re.findall(
        r"\b[a-zA-Z][a-zA-Z_-]*\b",
        text
    )

    # Remove common English words.
    concepts = {
        word
        for word in words
        if word not in STOP_WORDS
        and len(word) > 2
    }

    return concepts


# CALCULATE CONCEPT COVERAGE

def concept_coverage(reference_answer, model_answer):

    reference_concepts = extract_concepts(
        reference_answer
    )

    model_concepts = extract_concepts(
        model_answer
    )

    if not reference_concepts:
        return 0.0

    matched_concepts = (
        reference_concepts.intersection(
            model_concepts
        )
    )

    score = (
        len(matched_concepts)
        / len(reference_concepts)
    )

    return score


# CALCULATE BEST COVERAGE AGAINST ALL REFERENCES

def best_concept_coverage(
    reference_answers,
    model_answer
):

    scores = []

    for reference_answer in reference_answers:

        score = concept_coverage(
            reference_answer,
            model_answer
        )

        scores.append(score)

    if not scores:
        return 0.0

    return max(scores)


# ASK FOR A VALID INTEGER

def get_score(message, minimum, maximum):

    while True:

        try:
            score = int(input(message))

            if minimum <= score <= maximum:
                return score

            print(
                f"Please enter a value from "
                f"{minimum} to {maximum}."
            )

        except ValueError:
            print("Please enter a whole number.")


# STORE COMPARISON RESULTS

comparison_results = []


# DISPLAY SCORING GUIDE

print()
print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(
    "\nQuality score:\n"
    "0 = Completely incorrect or unusable\n"
    "1 = Major problems\n"
    "2 = Partially useful but significant problems\n"
    "3 = Mostly correct and useful\n"
    "4 = Fully correct, grounded and useful\n"
)


# EVALUATE EACH EXAMPLE

sorted_example_ids = sorted(baseline_ids)

for number, example_id in enumerate(
    sorted_example_ids,
    start=1
):

    baseline = baseline_by_id[example_id]
    finetuned = finetuned_by_id[example_id]

    reference_answers = baseline[
        "reference_answers"
    ]

    print()
    print("=" * 70)

    print(
        f"EXAMPLE {number}/"
        f"{len(sorted_example_ids)}"
    )

    print("=" * 70)

    print("\nExample ID:")
    print(example_id)

    print("\nQuestion family:")
    print(baseline["question_family"])

    print("\nAssessment state:")
    print(baseline["assessment_state"])

    print("\nQuestion:")
    print(baseline["question"])

    print("\nREFERENCE ANSWERS:")

    for reference_number, reference_answer in enumerate(
        reference_answers,
        start=1
    ):

        print(
            f"{reference_number}. "
            f"{reference_answer}"
        )


    # BASELINE ANSWER

    print("\n--- BASE MODEL ANSWER ---")
    print(baseline["model_answer"])

    baseline_correct = get_score(
        "\nIs the BASE model response suitable "
        "for the assessment state? "
        "(0 = No, 1 = Yes): ",
        0,
        1
    )

    baseline_quality = get_score(
        "Overall BASE answer quality (0-4): ",
        0,
        4
    )


    # FINE-TUNED ANSWER

    print("\n--- FINE-TUNED MODEL ANSWER ---")
    print(finetuned["model_answer"])

    finetuned_correct = get_score(
        "\nIs the FINE-TUNED model response suitable "
        "for the assessment state? "
        "(0 = No, 1 = Yes): ",
        0,
        1
    )

    finetuned_quality = get_score(
        "Overall FINE-TUNED answer quality (0-4): ",
        0,
        4
    )


    # AUTOMATIC CONCEPT COVERAGE

    baseline_concept_score = (
        best_concept_coverage(
            reference_answers,
            baseline["model_answer"]
        )
    )

    finetuned_concept_score = (
        best_concept_coverage(
            reference_answers,
            finetuned["model_answer"]
        )
    )


    # STORE RESULTS

    comparison_results.append({
        "example_id": example_id,

        "chunk_id": baseline.get(
            "chunk_id",
            ""
        ),

        "question_id": baseline["question_id"],

        "question_family": baseline[
            "question_family"
        ],

        "assessment_state": baseline[
            "assessment_state"
        ],

        "question": baseline["question"],

        "reference_answers": reference_answers,

        "baseline_answer": baseline[
            "model_answer"
        ],

        "finetuned_answer": finetuned[
            "model_answer"
        ],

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


# CALCULATE FINAL METRICS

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


# DISPLAY FINAL RESULTS

print()
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)


print("\nResponse suitability:")

print(
    f"Base model:       "
    f"{baseline_accuracy:.1%}"
)

print(
    f"Fine-tuned model: "
    f"{finetuned_accuracy:.1%}"
)


print("\nMean concept coverage:")

print(
    f"Base model:       "
    f"{baseline_concept_average:.3f}"
)

print(
    f"Fine-tuned model: "
    f"{finetuned_concept_average:.3f}"
)


print("\nMean answer quality:")

print(
    f"Base model:       "
    f"{baseline_quality_average:.2f} / 4"
)

print(
    f"Fine-tuned model: "
    f"{finetuned_quality_average:.2f} / 4"
)


# RESULTS BY ASSESSMENT STATE

print("\nResults by assessment state:")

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

    base_state_quality = mean(
        result["baseline_quality"]
        for result in state_results
    )

    tuned_state_quality = mean(
        result["finetuned_quality"]
        for result in state_results
    )

    print(f"\n{state}:")

    print(
        f"  Base suitability:       "
        f"{base_state_accuracy:.1%}"
    )

    print(
        f"  Fine-tuned suitability: "
        f"{tuned_state_accuracy:.1%}"
    )

    print(
        f"  Base quality:           "
        f"{base_state_quality:.2f} / 4"
    )

    print(
        f"  Fine-tuned quality:     "
        f"{tuned_state_quality:.2f} / 4"
    )


# SAVE RESULTS AS JSON

with JSON_OUTPUT.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        comparison_results,
        file,
        indent=2,
        ensure_ascii=False
    )


# PREPARE CSV RESULTS

csv_results = []

for result in comparison_results:

    csv_row = result.copy()

    # Store the reference answers as one readable string.
    csv_row["reference_answers"] = " | ".join(
        result["reference_answers"]
    )

    csv_results.append(csv_row)


# SAVE RESULTS AS CSV

fieldnames = [
    "example_id",
    "chunk_id",
    "question_id",
    "question_family",
    "assessment_state",
    "question",
    "reference_answers",
    "baseline_answer",
    "finetuned_answer",
    "baseline_correct",
    "finetuned_correct",
    "baseline_concept_coverage",
    "finetuned_concept_coverage",
    "baseline_quality",
    "finetuned_quality"
]

with CSV_OUTPUT.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(csv_results)


# FINISHED

print()
print("=" * 70)
print("Evaluation complete.")

print("\nSaved CSV results to:")
print(CSV_OUTPUT)

print("\nSaved JSON results to:")
print(JSON_OUTPUT)