# Frozen-model synthetic holdout

This follow-up is an independent template/topic holdout for the existing six-class Vietnamese document classifier. It is not a real-world scanned-page validation set.

## Reproduce

In the same directory as pilot.py and improved.py, with Python 3, NumPy, scikit-learn 1.8.0 and joblib:

```sh
sha256sum -c blind-freeze.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python blind_eval.py
```

The evaluator checks the frozen file hashes, reproduces both existing estimators deterministically from their original training data and uses the previously selected thresholds unchanged. No hyperparameter or model selection is performed in this evaluator. It writes blind-results.json. Latency varies by CPU, and measurements here are warm, single-page inference.

### Files
- blind_corpus.py: freshly authored original synthetic Vietnamese templates. This is independent of the training code.
- blind_eval.py: frozen-model evaluation, leakage assertions, metrics and latency.
- blind-freeze.sha256: corpus, original pipeline source and original selection-result hashes taken before fitting/evaluation against the new holdout.
- blind-results.json: observed results, per-class reports and confusion matrices.
- pilot.py, results.json: original lexical baseline and its selected threshold.
- improved.py, improved-results.json: original open-set follow-up and selected confidence/unknown margin.

A pre-evaluation exact-duplicate assertion found repeated generated sentences inside the holdout. Those duplicates were removed, the revised corpus hash was frozen, and the evaluator was then run. No model predictions had been obtained during the correction. Assertions verify distinct topic names and no exact-text overlap with prior known or training/validation unknown sets. Mixed pages contain two different known classes separated by ordinary line breaks, without an inserted class label. Unknown families cover independent logs, recipes, advertising, fragmented text and incomplete notes. There are 888 known pages from 24 grammar families and 8 held-out topics, 88 unknown pages, and 120 mixed pages. The paired stress set uses the original accent deletion/character noise/header removal method with new deterministic seeds.

## Results

| Metric | Frozen lexical baseline | Frozen lexical + structure + unknown |
|---|---:|---:|
| Clean forced-six-class macro-F1 | 0.75571 | 0.60844 |
| Clean accepted coverage | 88.06% | 28.83% |
| Clean accepted accuracy | 82.74% | 84.38% |
| Clean accepted-and-correct / all | 72.86% | 24.32% |
| Stressed forced macro-F1 | 0.68903 | 0.58048 |
| Stressed accepted coverage | 90.54% | 34.46% |
| Stressed accepted accuracy | 75.00% | 77.45% |
| Stressed accepted-and-correct / all | 67.91% | 26.69% |
| Unknown rejection | 19.32% | 54.55% |
| Stressed unknown rejection | 37.50% | 54.55% |
| Mixed rejection | 10.00% | 100.00% |
| Stressed mixed rejection | 13.33% | 97.50% |
| Warm p50 inference | 0.95 ms | 2.40 ms |
| Warm p95 inference | 1.27 ms | 3.72 ms |

Frozen thresholds: lexical confidence 0.27154625922205583, margin 0; improved confidence 0.50, margin 0.45, with unknown-class winner rejected. Structural features and unknown class improve rejection but do not improve document classification on these new families. In particular, improved lecture F1 is only 0.256 (baseline 0.674). The improved classifier routes correctly only about one quarter of all clean known pages: that sacrifice is not acceptable for automatic ingestion. Deployment is not recommended.

Do not sweep thresholds on this holdout. It is now disclosed. Before the next model revision, create a new lockbox and source-independent set of properly licensed, human-labeled actual OCR pages. The next research step should compare a frozen multilingual E5 classification head and supervised multilingual DistilBERT last-layer tuning, against the lexical baseline; use independent validation and balance classwise known coverage with unknown rejection. Report errors on exam-versus-answer-key, lecture-versus-prose, and table-versus-form confusions. Actual OCR structure and confidence metadata may be useful; these experiments only have text-derived structural features.

All documents here were freshly authored in this research pilot. These are synthetic examples, not actual V-SAT papers, student records, or third-party source text. No external data was retrieved, GPU provisioned or public upload performed.
