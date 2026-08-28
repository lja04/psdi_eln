# Qwen3-8B Training Results

Two Qwen3-8B models were fine-tuned using QLoRA. The first model used the full validated dataset with all four assessment states. The second model was trained after removing `not_assessable` examples.

## Training Setup

| Setting | Full Dataset | Without `not_assessable` |
|---|---:|---:|
| Training examples | 17,720 | 14,721 |
| Validation examples | 2,222 | 1,831 |
| Assessment classes | 4 | 3 |
| Epochs | 3 | 3 |
| Batch size | 2 | 2 |
| Gradient accumulation | 8 | 8 |
| Effective batch size | 16 | 16 |
| Learning rate | 0.0002 | 0.0002 |
| Auxiliary loss weight | 0.2 | 0.2 |
| Cost loss weight | 0.25 | 0.25 |
| Trainable parameters | 43,646,976 | 43,646,976 |
| Training time | 11 h 25 min 53 s | 9 h 26 min 44 s |

## Validation Results

| Metric | Full Dataset | Without `not_assessable` |
|---|---:|---:|
| Best feedback loss | **1.1382** | 1.1480 |
| Final feedback loss | 1.2203 | **1.2200** |
| Final state accuracy | 57.47% | **67.39%** |
| Final state macro F1 | 0.5503 | **0.6634** |
| Final cost loss | 0.4854 | **0.3775** |

## Full Dataset Model

The full model was trained to predict four assessment states:

- `satisfactory`
- `partially_satisfactory`
- `deficient`
- `not_assessable`

The final validation state accuracy was **57.47%**, with a macro F1 score of **0.5503**. The best validation feedback loss reached **1.1382** during training.

## Model Without `not_assessable`

The second model was trained using only:

- `satisfactory`
- `partially_satisfactory`
- `deficient`

The final validation state accuracy increased to **67.39%**, with a macro F1 score of **0.6634**. The final cost loss also decreased from **0.4854** to **0.3775**.

## Conclusion

Removing the `not_assessable` class resulted in better assessment-state classification performance, with higher accuracy and macro F1 and a lower cost loss. Feedback-generation performance remained very similar between the two models.

The classification results should not be compared as a completely like-for-like improvement because the second model predicts three classes rather than four. However, the results suggest that removing the difficult `not_assessable` category allows the model to distinguish the remaining assessment states more reliably.