# Train/Test Set Scripts

This directory contains the scripts used to convert the generated ELN examples into training and testing datasets for the V2 model experiment.

The purpose of these scripts was to create a reproducible train/test split while maintaining representation of the different ELN assessment states.

---

## Assessment States

Generated examples were assigned one of four assessment states:

```text
satisfactory
partially_satisfactory
deficient
not_assessable
```

These states represent different levels of quality within an ELN entry.

---

## Scripts

### `train_test_split.py`

Initial implementation of the train/test splitting procedure.

This script was used to experiment with converting the generated examples into separate training and testing datasets.

---

### `train_test_split_v2.py`

Second version of the train/test splitting procedure.

Changes were made to improve how examples were organised and divided between the training and testing sets.

---

### `train_test_split_v3.py`

Final version of the train/test splitting procedure used for the V2 experiment.

The script creates separate training and testing datasets while maintaining representation of the four assessment states.

A fixed random seed is used so that the split can be reproduced.

---

## Purpose

The train/test split is necessary to ensure that the model is evaluated using examples that were not used during fine-tuning.

The resulting workflow is:

```text
Generated ELN examples
        ↓
Train/test splitting
        ↓
Training set ──────→ QLoRA fine-tuning
        ↓
Testing set ───────→ Baseline evaluation
        │
        └──────────→ Fine-tuned evaluation
```

Using the same held-out test set for both the baseline and fine-tuned models allows their performance to be compared directly.