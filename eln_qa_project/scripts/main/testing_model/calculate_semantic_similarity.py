"""
Name: calculate_semantic_similarity.py
Date: 21st August 2026
Author: Leo Arogundade
Description: Calculates semantic similarity between the target feedback and generated Qwen3 feedback for every test example.
"""

# Imports

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# Settings

INPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_model/qwen3_without_not_assessable/test_generated_feedback.json"
)

OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_model/qwen3_without_not_assessable/test_generated_feedback_scroed.json"
)

SUMMARY_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/main/"
    "testing_model/qwen3/semantic_similarity_metrics.json"
)

EMBEDDING_MODEL = (
    "/home/la3g22/psdi_eln/models/all-MiniLM-L6-v2"
)

BATCH_SIZE = 64


# Load results

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    results = json.load(file)


print("Examples loaded:", len(results))


# Load embedding model

print()
print("Loading embedding model...")

model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cuda",
    local_files_only=True
)

print("Embedding model loaded.")


# Collect texts

targets = [
    example["target_answer"]
    for example in results
]

generated = [
    example["generated_feedback"]
    for example in results
]


# Create embeddings

print()
print("Creating target embeddings...")

target_embeddings = model.encode(
    targets,
    batch_size=BATCH_SIZE,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


print()
print("Creating generated feedback embeddings...")

generated_embeddings = model.encode(
    generated,
    batch_size=BATCH_SIZE,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


# Calculate cosine similarity

# Embeddings are already normalised, so the dot product
# is equivalent to cosine similarity.

similarities = np.sum(
    target_embeddings
    * generated_embeddings,
    axis=1
)


# Add scores to results

for example, similarity in zip(
    results,
    similarities
):

    example["semantic_similarity"] = float(
        similarity
    )


# Save scored examples

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=2,
        ensure_ascii=False
    )


# Calculate overall statistics

overall_mean = float(
    np.mean(similarities)
)

overall_median = float(
    np.median(similarities)
)

overall_std = float(
    np.std(similarities)
)


# Calculate scores by assessment state

scores_by_state = defaultdict(
    list
)


for example in results:

    scores_by_state[
        example["assessment_state"]
    ].append(
        example["semantic_similarity"]
    )


state_metrics = {}


for state, scores in scores_by_state.items():

    state_metrics[state] = {
        "examples": len(scores),
        "mean_similarity": float(
            np.mean(scores)
        ),
        "median_similarity": float(
            np.median(scores)
        ),
        "standard_deviation": float(
            np.std(scores)
        )
    }


# Save summary

summary = {
    "examples": len(results),
    "mean_semantic_similarity": overall_mean,
    "median_semantic_similarity": overall_median,
    "standard_deviation": overall_std,
    "by_assessment_state": state_metrics
}


with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=2
    )


# Summary

print()
print("SEMANTIC SIMILARITY RESULTS")
print()

print(
    "Mean similarity:",
    f"{overall_mean:.4f}"
)

print(
    "Median similarity:",
    f"{overall_median:.4f}"
)

print()
print("BY ASSESSMENT STATE")

for state, values in state_metrics.items():

    print(
        f"{state}: "
        f"{values['mean_similarity']:.4f}"
    )

print()
print("Scored examples:", OUTPUT_FILE)
print("Summary:", SUMMARY_FILE)