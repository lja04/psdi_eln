# Feedback Quality Comparison

## Overall Comparison

| Metric | With `not_assessable` | Without `not_assessable` | Difference |
|---|---:|---:|---:|
| Total reviewed | 200 | 200 | — |
| Mean match score | **2.53 / 3** | 2.41 / 3 | **-0.12** |
| 95% confidence interval | **2.44–2.62** | 2.31–2.51 | — |
| Poor matches | **10.0%** | 15.0% | +5.0 pp |
| Partial matches | **27.0%** | 29.0% | +2.0 pp |
| Good matches | **63.0%** | 56.0% | -7.0 pp |
| Semantic similarity correlation | 0.407 | 0.407 | 0.000 |

## Comparison by Assessment State

| Assessment State | With `not_assessable` Mean | Without `not_assessable` Mean | With `not_assessable` Good | Without `not_assessable` Good |
|---|---:|---:|---:|---:|
| `satisfactory` | **2.65 / 3** | 2.54 / 3 | **75.0%** | 70.1% |
| `deficient` | **2.61 / 3** | 2.35 / 3 | **70.7%** | 51.5% |
| `partially_satisfactory` | **2.43 / 3** | 2.34 / 3 | **53.2%** | 46.3% |
| `not_assessable` | 2.50 / 3 | — | 58.8% | — |

## Key Findings

The model trained **with `not_assessable` included produced better generated feedback overall**.

Its mean human match score was **2.53 / 3**, compared with **2.41 / 3** for the model trained without `not_assessable`.

The proportion of responses rated as good matches also decreased from **63.0% to 56.0%** when `not_assessable` was removed, while poor matches increased from **10.0% to 15.0%**.

The largest difference was seen for `deficient` examples:

- With `not_assessable`: **2.61 / 3**, with **70.7%** good matches
- Without `not_assessable`: **2.35 / 3**, with **51.5%** good matches

`partially_satisfactory` remained the weakest assessment state for both models.

## Conclusion

Removing `not_assessable` improved the model's assessment-state classification performance in earlier testing, but it did **not** improve the quality of the generated feedback.

Instead, the four-state model produced feedback that matched the reference answers more closely, with a higher mean human score, more good matches, and fewer poor matches.

This suggests a trade-off between the two models: removing `not_assessable` improved classification performance, while retaining it appeared to support better feedback generation.