# First Training Model Test

This folder contains the scripts used for the first proof-of-concept training experiment for the ELN assessment project.

The aim of this experiment was to test whether a small open-source language model could be fine-tuned to assess unseen Electronic Lab Notebook (ELN) entries against a single assessment criterion.

The base model used was **Qwen3-0.6B**, with **LoRA (Low-Rank Adaptation)** used for fine-tuning.

The experiment used the `ABER_001` criterion and contained:

- 113 total synthetic examples
- 88 training examples
- 25 held-out test examples
- 4 assessment states:
  - `satisfactory`
  - `partially_satisfactory`
  - `deficient`
  - `not_assessable`

---

## Script Order

The scripts were run in the following order:

```text
check_training_data.py
        ↓
load_model_test.py
        ↓
baseline_test.py
        ↓
train_aber_001.py
        ↓
finetuned_test.py
        ↓
evaluate_results.py
```

---

### check_training_data.py

Checks the synthetic dataset, validates fields and labels, checks for duplicate IDs, and creates the train/test split.

### load_model_test.py

Loads Qwen3-0.6B and checks that the model can successfully generate a response.

### baseline_test.py

Runs the unmodified base model on the 25 held-out test examples and saves its responses for comparison.

### train_aber_001.py

Fine-tunes Qwen3-0.6B on the 88 training examples using LoRA and saves the trained LoRA adapter.

### finetuned_test.py

Loads the base model with the trained LoRA adapter and evaluates it on the same 25 held-out test examples.

### evaluate_results.py

Compares the baseline and fine-tuned model using assessment accuracy, human-rated answer quality, concept coverage, and accuracy by assessment state.

The final model is saved in the folder `ABER_001_qwen3_lora`.