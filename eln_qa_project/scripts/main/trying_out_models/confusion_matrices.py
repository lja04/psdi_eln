"""
Name: create_confusion_matrices.py
Date: 14th August 2026
Author: Leo Arogundade
Description: Creates confusion matrices for the baseline and fine-tuned results of a model.
"""

# Imports
import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


# Settings

MODEL = "qwen3"

RESULTS_FOLDER = Path("/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_models/results") / MODEL

BASELINE_FILE = RESULTS_FOLDER / "baseline_results.json"
FINETUNED_FILE = RESULTS_FOLDER / "finetuned_results.json"

BASELINE_OUTPUT = RESULTS_FOLDER / f"{MODEL}_baseline_confusion_matrix.png"
FINETUNED_OUTPUT = RESULTS_FOLDER / f"{MODEL}_finetuned_confusion_matrix.png"


# The four possible assessment states.

ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]


# Results

with open(BASELINE_FILE, "r", encoding="utf-8") as file:
    baseline_results = json.load(file)

with open(FINETUNED_FILE, "r", encoding="utf-8") as file:
    finetuned_results = json.load(file)


# Confusion Matrix

def create_confusion_matrix(results, title, output_file):

    # Get the correct assessment states.
    true_states = [result["true_state"] for result in results]

    # Get the model's predicted assessment states.
    predicted_states = [result["predicted_state"] for result in results]

    # Create the confusion matrix.
    matrix = confusion_matrix(true_states, predicted_states, labels=ASSESSMENT_STATES)

    # Display the confusion matrix.
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=ASSESSMENT_STATES)

    display.plot()

    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Save the confusion matrix.
    plt.savefig(output_file, dpi=300)
    plt.close()

    print("Saved:", output_file)


# Baseline confusion matrix

create_confusion_matrix(
    baseline_results,
    f"{MODEL} Baseline Confusion Matrix",
    BASELINE_OUTPUT
)


# Fine-tuned confusion matrix

create_confusion_matrix(
    finetuned_results,
    f"{MODEL} Fine-Tuned Confusion Matrix",
    FINETUNED_OUTPUT
)


print()
print("Confusion matrices complete.")