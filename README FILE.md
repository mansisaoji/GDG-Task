# Overtone — multi-label emotion classification

TF-IDF(1,2) + 27 independent balanced logistic-regression classifiers,
per-label thresholds tuned by grid search and validated for honesty via a
half-split check and 5-fold OOF. See `REPORT.md` for the write-up.

## Files

- `Code_fixed.ipynb` — the full pipeline: load data → TF-IDF → fit 27
  classifiers → tune thresholds → validate honesty → error analysis →
  write submissions.
- `REPORT.md` — approach, ablation, thresholds, rare labels, error
  analysis, baseline defects, weaknesses, tool disclosure.
- `predictions.jsonl` — test-set predictions, same-set tuned thresholds.
- `predictions_fold.jsonl` — test-set predictions, 5-fold-averaged
  thresholds (more conservative, less overfit to val).

## How to reproduce

1. Create a folder named `overtone_data` in the same directory as
   `Code_fixed.ipynb`, and put `labels.txt`, `train.jsonl`, `val.jsonl`,
   `test.jsonl` inside it. No Kaggle or Colab account needed — this is a
   plain local path.
2. Open `Code_fixed.ipynb` and Run All. Runtime is a couple of minutes on
   a laptop CPU (no GPU needed — TF-IDF + logistic regression only).
   - If you'd rather keep the data elsewhere, either set an
     `OVERTONE_DATA_PATH` environment variable to that folder before
     launching Jupyter, or edit `DATA_PATH` directly in the second code
     cell.
3. Outputs land in the working directory as `predictions.jsonl` and
   `predictions_fold.jsonl`. Score with the provided script:
   ```
   python score.py --predictions predictions.jsonl --truth val_predictions.jsonl
   ```
   (swap in whichever of the two prediction files you want to check, and
   the truth file that matches — `val.jsonl` if scoring the validation
   split rather than test.)

Verified: all 23 code cells run start-to-finish against data placed only
in `./overtone_data` — no Kaggle path, no Colab mount/upload step, no
manual edits required.

## Environment / package versions

Developed on Kaggle's standard Python notebook image. Only these matter:

```
python >= 3.10
numpy
pandas
scikit-learn >= 1.0   (TfidfVectorizer, LogisticRegression, f1_score, KFold)
```

`xgboost` is imported in the first cell but never used anywhere in the
pipeline — safe to delete that import, it's not a real dependency. No
GPU, no deep learning framework, no internet access needed at run time.

## Notes on reproducibility

- The vectorizer is fit on `train_texts` only (not val/test) — see
  Baseline Defects in `REPORT.md` for why this matters.
- Thresholds are grid-searched on `val.jsonl`; the notebook includes an
  explicit honesty check (half-split + 5-fold OOF) because same-set
  tuning inflates the reported macro-F1 by roughly +0.02–0.04.
- Two submission files are produced because the same-set-tuned
  thresholds and the fold-averaged thresholds make slightly different
  bias/variance trade-offs — both are legitimate; `predictions.jsonl` is
  the primary submission.
