# Overtone — Report

## 1. Approach

Overtone is a **multi-label emotion classification** task: a comment can have multiple emotions or no emotion. I use a one-vs-rest approach with **27 independent binary Logistic Regression classifiers**, one per emotion.

**Pipeline:** Comment → TF-IDF → 27 binary classifiers → 27 probabilities → per-label thresholds → predicted emotion set.

TF-IDF uses:
- `ngram_range=(1,2)` (unigrams + bigrams)
- `min_df=2`
- `max_features=100000`
- `sublinear_tf=True`
- `lowercase=True`

The vectorizer is fitted **only on training text**, avoiding test-set leakage.

Each classifier uses `class_weight="balanced"` to give greater importance to minority emotions. This matters because emotion frequencies are highly imbalanced.

The original baseline trained only on single-label examples. I instead trained on **all training examples**. This improved validation macro-F1 from **0.4200 to 0.4452**. Multi-label examples remain useful because each contained emotion is a positive example for its corresponding classifier, while empty-label examples provide negative examples.

## 2. Thresholding

Each classifier outputs a probability, which must be converted into a binary decision. Rather than using 0.5 for every emotion, I search thresholds from **0.05–0.95 in steps of 0.01** and select the threshold with the highest per-label F1.

Different thresholds are useful because emotions have different frequencies and probability distributions. Lower thresholds generally increase recall at the cost of precision; higher thresholds generally do the opposite.

A key limitation is that tuning and evaluating thresholds on the same validation set is optimistic. I measured:

| Evaluation | Macro-F1 |
|---|---:|
| Threshold tuned + evaluated on same validation set | 0.4550 |
| Tune A / score untouched B | 0.4341 |
| 5-fold pooled OOF threshold estimate | 0.4324 |

Repeating the half-split over 30 seeds gave a mean optimism gap of **0.0380 (std 0.0165)**. The effect was much larger for very low-support labels, e.g. `grief` and `pride`. Therefore, very low-support F1 values should be treated as noisy estimates.

## 3. Experiments / Ablation

| Experiment | Validation Macro-F1 |
|---|---:|
| Single-label training only | 0.4200 |
| All training examples | **0.4452** |
| Per-label thresholds, same-set evaluation | **~0.4550** |
| `(1,3)` TF-IDF in one run | **0.4567** |

### What did not help

- **`lowercase=False`:** increased vocabulary size but reduced F1. Keeping `LOVE`, `Love`, and `love` as separate features appears to add feature fragmentation without enough useful information.
- **`sublinear_tf=False`:** reduced F1. Logarithmic TF scaling, which gives diminishing importance to repeated words, was retained.
- **Larger n-grams:** `(1,3)` and `(2,3)` were tested. Higher-order n-grams can create sparse/noisy features and did not give a consistent improvement over `(1,2)`. `(1,3)` reached 0.4567 in one run, only slightly above an earlier 0.4549, so I did not treat this small difference as strong evidence.
- **XGBoost:** tested as an alternative to Logistic Regression but did not improve validation performance.
- **TF-IDF fitted on train + test:** removed because it leaks test-text information into the learned vocabulary/IDF statistics.

## 4. Rare Labels

Four emotions have fewer than 200 positive training examples:

| Emotion | Train support | Same-set F1 | 5-fold OOF F1 |
|---|---:|---:|---:|
| nervousness | 131 | 0.216 | 0.131 |
| relief | 107 | 0.286 | 0.280 |
| pride | 95 | 0.353 | 0.303 |
| grief | 65 | 0.308 | 0.222 |

`class_weight="balanced"` was the only minority-label mitigation implemented. Balanced weights help because macro-F1 gives every emotion equal importance, but they cannot create new information. The poor OOF results suggest that limited positive examples make it difficult for TF-IDF to learn stable vocabulary signals. Oversampling was considered but not tested.

Importantly, low F1 was **not limited to rare labels**. `disappointment`, `realization`, `annoyance`, and `approval` also performed poorly despite having substantially more examples, suggesting semantic overlap is another major problem.

## 5. Error Analysis

1. **Negation/sarcasm:** “As much as I'd love [NAME] to be gone, i know they never would” was predicted as `love` instead of `annoyance`. TF-IDF reacts to the strong lexical cue but has limited understanding of negation and sarcastic structure.

2. **Missing context:** “Yes!!!!!!!!!!” was predicted as `approval`, while the gold label was `[]`. “Yes” is a strong approval cue, but an isolated reply depends on previous conversational context unavailable to the model.

3. **Overlapping positive emotions:** “I'm glad :)” was predicted as `gratitude, joy, relief` but labelled `joy`. Independent classifiers can all fire on shared positive-affect vocabulary.

4. **Rare-label miss:** “I have vision issues already and I kind of freak out without sound...” was predicted as `[]` instead of `approval, nervousness`; nervousness probability was only 0.011. This illustrates the difficulty of learning rare-label vocabulary.

5. **Ambiguous short text:** “My bad.” was predicted as `disappointment, embarrassment, remorse, sadness` instead of `sadness`. The model recognizes the general emotional register but cannot reliably disambiguate related emotions without more context.

## 6. Baseline Defects

**Single-label training:** The baseline discards ~30% empty-label and ~13% multi-label examples. This removes useful negative examples and multi-label positive examples. My experiment supports using all training data: **0.4200 → 0.4452**.

**TF-IDF train + test fitting:** The baseline fits the vectorizer using test text. This leaks information from the held-out test distribution and is inconsistent because validation text is not included.

**Same-set threshold evaluation:** Selecting thresholds on validation and reporting performance on those same rows inflates the score. My OOF estimate (0.4324) was substantially below the same-set score (~0.4550).

## 7. Weaknesses & Future Work

The main weaknesses are limited semantic/contextual understanding, difficulty with sarcasm and negation, overlap between similar emotions, and unstable learning for rare labels. Potential future work includes **character n-grams, pretrained embeddings/transformers, and rare-label methods such as oversampling or focal loss**. These were not fully tested.

## 8. Difficulties Faced

The main difficulties were understanding multi-label classification, handling strong class imbalance, selecting per-label thresholds, distinguishing semantically similar emotions, interpreting optimistic validation scores, and performing meaningful error analysis rather than relying only on overall F1.

## 9. Tool Disclosure

**Claude (Anthropic)** was used for assistance during development and analysis.
