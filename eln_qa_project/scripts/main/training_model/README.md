# Model Training

Scripts for preparing the validated dataset and fine-tuning Qwen3 using QLoRA.

## Workflow

Full dataset:

```text
combine_and_split_dataset.py
          ↓
     train_qwen3.py
          ↓
 Fine-tuned Qwen3
```

Dataset without `not_assessable`:

```text
combine_and_split_dataset_without_not_assessable.py
          ↓
train_qwen3_without_not_assessable.py
          ↓
 Fine-tuned Qwen3
```

## Scripts

| Script | Purpose |
|---|---|
| `combine_and_split_dataset.py` | Combines the validated Q&A data and creates the training, validation and testing datasets. |
| `combine_and_split_dataset_without_not_assessable.py` | Creates the dataset split after removing `not_assessable` examples. |
| `train_qwen3.py` | Fine-tunes Qwen3 on the full validated dataset using QLoRA. |
| `train_qwen3_without_not_assessable.py` | Fine-tunes Qwen3 using only `satisfactory`, `partially_satisfactory` and `deficient` examples. |
| `train_qwen3_without_not_assessable.slurm` | SLURM script for running the three-class Qwen3 training on the HPC cluster. |

## Output

The training produces a QLoRA adapter and associated model files, which can then be evaluated using the held-out test dataset.