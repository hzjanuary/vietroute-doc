# VietRoute Doc: CPU data/architecture revision (v2)

**Research result, not production-ready.** This revision addresses exam vs answer key and lecture vs prose confusion through independently authored document-function examples, not another GPU run.

## Definitions
- exam: asks recipients to answer, calculate, select or justify; even if it has answer blanks or a table, its primary function is assessment of the examinee.
- answer_key: provides correct choices, solutions or scoring instructions, not a question to answer.
- lecture: teaches or summarizes concepts, methods and learning objectives, often with examples; not merely reporting events.
- form: collects/requests information or confirmation into fields/checkboxes.
- table: structured data records or measurements; a rubric table remains answer_key if its main function is grading.
- prose: narrative, report, observation or descriptive article rather than instructional material.
- unknown: ambiguous, mixed-function, incomplete, or outside these categories; assistive routing must never silently discard content.

## Data and protocol
All text is original, synthetic, independently authored here. The new training grammar has 60 function-specific families (10/class), 12 topics crossed with each label, neutral headers and distracting document-related mentions across *all* classes. The new validation has 18 separate template families and six distinct topics. The new lockbox has 24 independently authored templates and eight different topics; 1,793 duplicate-free known pages, 250 mixed-function pages (ordinary concatenation without a class-tag separator), and 135 true-OOD pages from separate families. The generator does not import private user data or OCR benchmark rows. The original synthetic data generators, authored templates and generated text are released under the repository's MIT license. No third-party corpus redistribution is involved.

Training combined 5,621 new known examples with the original 2,700 training examples (8,321 total) and 1,790 synthetic mixed/unknown examples for the independent gate. Original test/validation rows were excluded from fitting. One third of training inputs receive deterministic simulated OCR-like character corruption. The new validation (1,274 known and 334 mixed/unknown) alone selects the architecture/threshold. It currently evaluates stressed known validation; this is a deliberate scope limitation discovered by the clean holdout result. No holdout tuning was performed, and all authored data/code hashes were frozen before obtaining predictions. Exact overlap and topic separation assertions passed. Near-duplicates in authored grammar policy are a limitation; this is synthetic template generalization, not real document validation.

## Model
A six-way known-class LogisticRegression model is separated from a binary known-vs-mixed/unknown LogisticRegression gate. This avoids the seventh unknown class taking probability mass away from the six-way decision. Both use character n-grams (2–5) and word n-grams (1–3). The second candidate adds explicit generic document structure and intent cues; validation-only utility selected lexical_dual. The chosen score thresholds were maximum known-class confidence >=0.35, top-two margin >=0.10, and unknown probability <=0.55. Both variants were fitted before selection; only the selected candidate was evaluated on the new holdout. No pickle for v2 was produced: reproduce with code. The original baseline used its original training recipe and threshold.

## Reproduce
Python 3, NumPy 2.3.5, scikit-learn 1.8.0, joblib. In the original experiment folder:

```sh
sha256sum -c route-v2-freeze.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python route_v2_eval.py
```

Files: route_v2_corpus.py (training/validation), route_v2_lockbox.py (fresh authored holdout), route_v2_eval.py (fixed pipeline, thresholds and metrics), route-v2-selection.json (saved validation decision before holdout import), route-v2-results.json (full per-class reports and confusion matrices). SHA file records corpus + lockbox + evaluation code. Run duration 45.1 seconds on cloud CPU; whole process peak RSS ~441 MiB, includes both trained variants.

## Measured results

| Measure | Old lexical | v2 lexical dual-head |
|---|---:|---:|
| Clean forced macro-F1 | 70.64% | 95.47% |
| Stress forced macro-F1 | 70.44% | 95.40% |
| Clean accepted coverage | 96.77% | 56.61% |
| Clean accepted accuracy | 76.37% | 99.01% |
| Clean accepted-and-correct / all | 73.90% | 56.05% |
| Stressed accepted coverage | 94.87% | 84.50% |
| Stressed accepted accuracy | 77.66% | 98.94% |
| Stressed accepted-and-correct / all | 73.68% | 83.60% |
| Mixed rejection | 1.60% | 95.20% |
| Stressed mixed rejection | 2.40% | 90.80% |
| Other OOD rejection | 30.37% | 28.15% |
| Stressed other OOD rejection | 27.41% | 56.30% |
| Warm CPU p50 | 1.00 ms | 4.86 ms |
| Warm CPU p95 | 1.32 ms | 6.31 ms |

Validation-only selected candidate reached 97.41% known coverage, 100% accepted accuracy, 92.73% mixed rejection, and 64.04% other OOD rejection, meeting declared validation floors. This was not reproduced on clean holdout coverage or true OOD rejection. Known classification gains are substantial: answer_key F1 .986 versus .0248, lecture 1.0 versus .6679. Exam .8571 and form .8849 remain confused, while prose and table both scored 1.0 on this synthetic data. All results must be kept, including regressions.

## Conclusion and next step
A richer function-based corpus improves the CPU known-class head considerably, with excellent stressed and clean synthetic F1. The unknown gate still fails too often on non-document snippets and over-rejects clean known pages. Do not describe v2 as a reliable autonomous model, or silently use the forced prediction as a routing decision when the gate abstains. The appropriate interim use is a review-assist interface exposing the suggested class and uncertainty; it must not discard documents or grade student work.

Do not adjust thresholds against the now-disclosed lockbox. Next, separately model mixed detection and unrelated unknown detection; jointly constrain clean and stressed validation coverage, and use short-text/OOD rules to abstain where evidence is insufficient. Test that policy on a new independently authored locked dataset. A human-labeled actual-OCR benchmark with verified data rights, explicit page-level dominant/mixed labels and image-layout features remains essential. The strong simple known classifier suggests deferring further GPU usage until that gap is addressed; any transformer should have to beat this CPU baseline on an independent benchmark. No GPU was used for this experiment.

## Portable, non-executable inference artifact

The frozen selected lexical heads were reproduced and exported to route-v2-portable/metadata.json (2,461,749 bytes) and route-v2-portable/weights.npz (3,546,645 bytes; approximately 5.73 MiB combined). The loader portable_route_v2.py needs only NumPy and Python, reconstructs the two TF-IDF transforms and linear outputs, and uses `np.load(..., allow_pickle=False)`. It returns a suggested label and explicit acceptance flag, confidence, margin, unknown probability and the six known-class probabilities. **The confidence value is a classifier score, not a guarantee of calibrated correctness.**

```sh
python portable_route_v2.py route-v2-portable 'Văn bản tiếng Việt cần phân loại'
```

To regenerate the artifact in a clean directory where route-v2-portable does not contain existing metadata or weights:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python export_route_v2.py
```

Parity was verified against the original sklearn implementation on 224 independent validation and disclosed lockbox known/mixed/unknown/perturbed inputs, plus empty/whitespace/Unicode edge cases. Decision parity 100%, maximum absolute probability error 5.8842e-15. Results and artifact SHA-256 values are saved in route-v2-portable/parity.json. This was an inference-portability check only, not new tuning or a new classification benchmark. The artifact retains the same rejection and clean coverage limitations above. It has no pickle/joblib serialization; only load artifacts from trusted releases and verify checksums.
