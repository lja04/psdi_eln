# Data Management

Scripts for combining, quality checking, and validating the generated Q&A dataset.

## Workflow

```text
merge_jsons.py
      ↓
quality_check.py
      ↓
validate_full_dataset.py
      ↓
validation/
```

## Scripts

| Script | Purpose |
|---|---|
| `merge_jsons.py` | Merges generated Q&A files into a single dataset. |
| `quality_check.py` | Samples the merged dataset for manual quality checking. |
| `validate_full_dataset.py` | Runs model-based validation across the full dataset. |

## Validation

The `validation/` directory contains scripts used to process the model validation results.

```text
validate_assessment_states.py
          ↓
split_validation_results.py
          ↓
review_relabels.py
          ↓
apply_validated_labels.py
```

| Script | Purpose |
|---|---|
| `validate_assessment_states.py` | Compares assessment-state labels using independent LLMs. |
| `split_validation_results.py` | Separates validation results based on model agreement. |
| `review_relabels.py` | Reviews examples where the models suggest a different label. |
| `apply_validated_labels.py` | Applies the accepted label changes to create the validated dataset. |

## Output

The final result is a cleaned and validated Q&A dataset ready for train/test splitting and model training.