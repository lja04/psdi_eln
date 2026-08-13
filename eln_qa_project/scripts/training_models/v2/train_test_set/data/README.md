# Training and Testing Data

This directory contains the prepared training and testing datasets used for the V2 ELN LLM fine-tuning experiment.

The data originates from Q&A pairs generated from ELN guidance material and synthetic ELN examples created from those Q&A pairs.

---

## Data Structure

The dataset is divided into:

```text
train.json
test.json
```

The exact filenames may vary between different versions of the experiment.

### Training Set

The training dataset contains examples used during QLoRA fine-tuning.

Each example provides the model with an ELN-related question or assessment task together with the expected response.

### Testing Set

The testing dataset contains held-out examples that are not provided to the model during fine-tuning.

These examples are used to evaluate:

1. the original base model;
2. the fine-tuned model.

This allows the effect of fine-tuning to be measured.

---

## Assessment States

Examples were generated around four ELN assessment states:

```text
satisfactory
partially_satisfactory
deficient
not_assessable
```

These allow the training data to represent ELN entries of different levels of quality rather than only showing the model examples of ideal laboratory documentation.

---

## Dataset Versions

Where present, directories such as:

```text
v1/
v2/
```

contain different versions of the prepared train/test dataset.

These were retained during development so that changes to the data preparation and splitting procedure could be compared.

---

## Important

The test dataset should remain separate from the training dataset.

Examples from the test set should not be introduced into the model during fine-tuning, as this would make the final evaluation unreliable.