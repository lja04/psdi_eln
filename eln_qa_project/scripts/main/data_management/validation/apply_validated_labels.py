"""
Name: apply_validated_labels.py
Date: 18th August 2026
Author: Leo Arogundade
Description: Creates a new full Aberystwyth dataset where all examples marked RELABEL have their assessment_state replaced with the validated state.
"""

# Imports
import json
from pathlib import Path


# Settings

ORIGINAL_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_models/"
    "test_train/aberystwyth_all.json"
)

VALIDATION_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/validated/"
    "validation_results.json"
)

OUTPUT_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_models/"
    "test_train/validated_full_set"
)

OUTPUT_FILE = OUTPUT_FOLDER / "aberystwyth_all_validated.json"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

with open(ORIGINAL_FILE, "r", encoding="utf-8") as file:
    examples = json.load(file)

with open(VALIDATION_FILE, "r", encoding="utf-8") as file:
    validation_results = json.load(file)

print("Original examples:", len(examples))
print("Validation results:", len(validation_results))

validation_by_id = {}

for result in validation_results:
    validation_by_id[result["example_id"]] = result


# Apply relabels

updated_examples = []

relabelled_count = 0
unchanged_count = 0


for example in examples:

    example_id = example["example_id"]

    updated_example = example.copy()

    if example_id not in validation_by_id:
        print("WARNING: No validation result for:", example_id)
        updated_examples.append(updated_example)
        continue

    validation = validation_by_id[example_id]


    # Change the assessment state only for RELABEL examples.

    if validation["action"] == "RELABEL":

        old_state = example["assessment_state"]
        new_state = validation["suggested_state"]

        # Keep the original state for traceability.
        updated_example["original_assessment_state"] = old_state

        # Replace with the validated state.
        updated_example["assessment_state"] = new_state

        relabelled_count += 1

    else:

        unchanged_count += 1


    updated_examples.append(updated_example)


# Save updated 

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        updated_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


# Summary
    
print()
print("=" * 60)
print("VALIDATED DATASET CREATED")
print("=" * 60)

print("Total examples:", len(updated_examples))
print("Relabelled:", relabelled_count)
print("Unchanged:", unchanged_count)

print()
print("Saved to:", OUTPUT_FILE)