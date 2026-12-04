# Model Evaluation Notes

## Exported held-out predictions

Metrics recalculated from `data/processed/bert_original_test_predictions.csv` (199 rows):

- **Accuracy:** 87.94%
- **Macro F1:** 0.522
- **Weighted F1:** 0.854

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.550 | 0.688 | 0.611 | 16 |
| Neutral | 0.000 | 0.000 | 0.000 | 15 |
| Positive | 0.932 | 0.976 | 0.953 | 168 |

Confusion matrix (rows = true label; columns = predicted label; order = negative, neutral, positive):

```text
[[ 11   2   3]
 [  6   0   9]
 [  3   1 164]]
```

## Why accuracy is not enough

The held-out set contains 168 positive, 16 negative, and 15 neutral examples. The exported model predictions correctly classify 164 positive examples, 11 negative examples, and **0 neutral examples**. Thus neutral recall and F1 are both zero. The 87.9% accuracy should not be described as balanced or production-ready performance.

## Mismatch in supplied experiment artifacts

The final evaluation output stored in `Jordan_Tourism_Data_Preprocessing + Models.ipynb` reports:

- Accuracy: **86.93%**
- Macro F1: **0.482**
- Weighted F1: **0.838**

The saved prediction CSV recalculates to **87.94%** accuracy and **0.522** macro F1. The artefacts therefore do not represent exactly the same recorded result, or the exported predictions were generated from a different model/run. Do not report one canonical score until the notebook is rerun and the CSV is exported from that same checkpoint and test split.

## Recommended next evaluation steps

1. Recreate the split with a recorded seed and save the exact test row IDs.
2. Save the fine-tuned model checkpoint and the tokenizer.
3. Generate a fresh prediction CSV from that checkpoint and the exact same test rows.
4. Report per-class precision, recall, F1, macro F1, weighted F1, and the confusion matrix alongside accuracy.
5. Add a manually reviewed, balanced evaluation sample that is independent of the rating-derived labels.
6. Investigate neutral examples and rating-derived label noise before making a deployment claim.
