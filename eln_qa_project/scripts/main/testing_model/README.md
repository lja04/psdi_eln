## Effect of Removing `not_assessable`

Qwen3-8B was trained and tested both with and without the `not_assessable` assessment state.

| Metric | With `not_assessable` | Without `not_assessable` |
|---|---:|---:|
| Number of classes | 4 | 3 |
| Test examples | 2,338 | 1,943 |
| Accuracy | 59.97% | **68.81%** |
| Macro F1 | 0.5688 | **0.6871** |
| Satisfactory F1 | 0.7281 | **0.7511** |
| Partially satisfactory F1 | 0.6215 | **0.6723** |
| Deficient F1 | 0.5753 | **0.6379** |
| Feedback loss | **1.1399** | 1.1440 |
| Testing time | 84.99 min | **69.69 min** |

## Conclusion

Removing `not_assessable` improved assessment-state prediction, increasing accuracy from **59.97% to 68.81%** and macro F1 from **0.5688 to 0.6871**. Performance also improved individually across all three remaining assessment states.

The `not_assessable` state was the weakest class in the original model, with an F1 score of only **0.3505**. Removing this class therefore produced a simpler three-class task and allowed the model to better distinguish between `satisfactory`, `partially_satisfactory`, and `deficient` entries.

Feedback loss remained almost unchanged (1.1399 vs 1.1440), suggesting that removing `not_assessable` improved classification performance without negatively affecting the model's ability to generate feedback.