# V2 Model Training Scripts

This directory contains the main scripts used to test, fine-tune, and evaluate the V2 ELN language model.

The primary model used for this experiment was:

```text
Gemma 3 12B IT
```

Fine-tuning was performed using **QLoRA**.

---

## Overall Workflow

The main model training and evaluation workflow was:

```text
Prepared training/test data
        ↓
Load model test
        ↓
Baseline evaluation
        ↓
QLoRA fine-tuning
        ↓
Fine-tuned model evaluation
        ↓
Baseline vs fine-tuned comparison
```

---

## `load_model_test.py`

Used to confirm that the local Hugging Face model and tokenizer could be loaded correctly on the HPC system before attempting training.

This helped verify:

- model paths;
- tokenizer loading;
- GPU availability;
- CUDA compatibility;
- required Python libraries.

---

## `baseline_gemma_test.py`

Runs the original **Gemma 3 12B** model against the held-out test dataset before any fine-tuning is performed.

This establishes the model's baseline performance.

The baseline results can then be compared with the results from the fine-tuned model.

---

## `train_aber_001_gemma.py`

Performs QLoRA fine-tuning of Gemma 3 12B using the prepared ABER_001 training dataset.

The training pipeline uses libraries including:

```text
torch
transformers
datasets
trl
peft
bitsandbytes
```

QLoRA allows the model to be fine-tuned using substantially less GPU memory than full parameter fine-tuning.

The base model is loaded using low-bit quantisation and a relatively small set of LoRA parameters is trained.

---

## `finetuned_test.py`

Loads the base Gemma 3 12B model together with the trained LoRA adapter.

The fine-tuned model is then evaluated using the same held-out test examples used during baseline testing.

This produces a direct comparison between the model before and after fine-tuning.

---

## `evaluate_results.py`

Compares the outputs produced by the baseline and fine-tuned models.

The evaluation considers areas such as:

- assessment correctness;
- expected concept coverage;
- answer relevance;
- overall answer quality.

The purpose of this stage is to determine whether fine-tuning improved the model's ability to critically assess ELN entries.

---

## `creating_examples.py`

Used to convert the structured Q&A dataset into synthetic ELN examples suitable for model training.

Examples are generated around four assessment states:

```text
satisfactory
partially_satisfactory
deficient
not_assessable
```

Each training example ultimately provides a single expected response for the model.

---

## Training Output

Files such as:

```text
training_output.txt
```

contain console output from training runs.

These logs can be used to inspect:

- training progress;
- loss;
- token accuracy;
- epochs;
- warnings;
- training configuration.

---

## Result Files

Files such as:

```text
ABER_001_baseline_gemma_results.json
ABER_001_gemma3_12b_finetuned_results.json
```

contain the outputs generated during model evaluation.

The first contains responses from the original model and the second contains responses from the fine-tuned model.

These can be passed to the evaluation script to compare model performance.