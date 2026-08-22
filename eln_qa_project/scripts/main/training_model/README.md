# Model Training

Scripts for preparing the validated dataset and fine-tuning Qwen3 using QLoRA.

## Workflow

```text
combine_and_split_dataset.py
          ↓
     train_qwen3.py
          ↓
 Fine-tuned Qwen3
```

## Scripts

| Script | Purpose |
|---|---|
| `combine_and_split_dataset.py` | Combines the validated Q&A data and creates the training and testing datasets. |
| `train_qwen3.py` | Fine-tunes Qwen3 on the training dataset using QLoRA. |
| `train_qwen3.slurm` | SLURM script for running QLoRA training on the HPC cluster. |

## Output

The training produces a QLoRA adapter for Qwen3, which can then be evaluated using the held-out test dataset.