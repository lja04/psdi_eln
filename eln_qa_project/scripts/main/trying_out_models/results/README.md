# Model Results

Results from baseline testing and QLoRA fine-tuning of the different language models.

## Testing Results

| Model | Baseline Acc. | Fine-tuned Acc. | Fine-tuned F1 | F1 Improvement | Training |
|---|---:|---:|---:|---:|---:|
| Qwen3 8B | 29.40% | 43.13% | **0.4162** | **+0.2138** | 36.39 min |
| Mistral 7B | 29.81% | 42.58% | 0.3968 | +0.2085 | **35.54 min** |
| Gemma 3 12B | 29.40% | **43.27%** | 0.3949 | +0.1865 | 59.59 min |
| Granite 3.3 8B | **30.22%** | 41.48% | 0.3936 | +0.1933 | 47.30 min |
| Llama 3.1 8B | 29.40% | 41.48% | 0.3863 | +0.1875 | 37.04 min |

## Results Structure

Each model has its own directory containing:

| File | Purpose |
|---|---|
| `baseline_results.json` | Predictions before fine-tuning. |
| `finetuned_results.json` | Predictions after QLoRA fine-tuning. |
| `summary.json` | Summary of model performance and training. |
| `*_baseline_confusion_matrix.png` | Baseline confusion matrix. |
| `*_finetuned_confusion_matrix.png` | Fine-tuned confusion matrix. |
| `lora_adapter/` | Saved QLoRA adapter and training checkpoint. |

## Additional Analysis

`label_performance_summary.csv` compares performance across the four assessment states.

The Qwen3 directory also contains additional results from testing against the validated dataset and an error sample for further analysis.