# Model Testing

Scripts used to test, fine-tune, and compare different language models using QLoRA.

## Workflow

```text
create_test_train.py
        ↓
run_model_experiment.py
        ↓
confusion_matrices.py
        ↓
summarise_label_performance.py
```

## Scripts

| File | Purpose |
|---|---|
| `create_test_train.py` | Creates the training and testing datasets. |
| `run_model_experiment.py` | Runs baseline testing, QLoRA fine-tuning, and fine-tuned testing. |
| `confusion_matrices.py` | Creates confusion matrices from model predictions. |
| `create_validated_qwen_results.py` | Re-evaluates Qwen3 using the validated dataset labels. |
| `create_validated_qwen_confusion_matrix.py` | Creates a confusion matrix for the validated Qwen3 results. |
| `sample_qwen_errors.py` | Samples incorrect Qwen3 predictions for error analysis. |
| `summarise_label_performance.py` | Summarises model performance across the assessment states. |

## Model Selection

The models were selected to provide a fair comparison across different model families and sizes.

- Different model families were tested to avoid bias towards a single developer or architecture.
- Model sizes range from approximately 3.8B to 12B parameters, allowing performance to be compared against computational cost.
- All models support local fine-tuning using QLoRA and are suitable for the available GPU resources.
- All models are open-weight, making them suitable for research and potential local deployment.
- Strong instruction-following models were selected because the final task involves assessing ELN entries and providing feedback.

## Model Comparison

All models use the same training and testing datasets to ensure a fair comparison.

The experiments compare:

- Baseline performance before fine-tuning.
- Performance after QLoRA fine-tuning.
- Training and inference time.
- GPU requirements and computational cost.
- Performance across the individual assessment states.

The aim is to select the model that provides the best balance between predictive performance and computational efficiency for full-scale training.