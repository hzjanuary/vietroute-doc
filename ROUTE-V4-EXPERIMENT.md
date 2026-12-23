# VietRoute Doc V4: segmentation and matched answer-key contrasts

**Research only.** A bounded CPU iteration targeted answer-key versus exam confusion and mixed-function abstention. V4 improves those areas and unrelated-OOD rejection on a new synthetic lockbox, but clean coverage and accepted-correct/all are lower than V3. Maintain V3 as the high-coverage option; V4 is the conservative review-assist option, not an autonomous production router.

## Design
- Original matched exam/answer-key contrasts share identical topic, header, numeric values, answer options, and layout; only the function-bearing words differ (request a response vs state a correct answer/scoring criterion). Ten new training topics and five distinct validation topics. No prior test examples or user-private papers.
- Keep earlier V3 training data; add matched examples and one-third deterministic synthetic OCR variants. A new six-class lexical TF-IDF logistic regression head is fitted CPU-only. Retain V3 mixed and unrelated-OOD predictor weights, verifying artifact SHA-256; do not retrain those gates.
- Add a segment disagreement detector using natural line boundaries and odd/even lines for interleaved cases. For plausible segments of at least 45 characters each, compute six-class probabilities on each side. Score the maximum weaker confidence of differently predicted labels. Limit split pairs deterministically to seven. No special separator or class metadata is used.
- Independent validation mixes include contiguous and interleaved pairs; jointly calibrate clean/stressed coverage >=85%, accepted accuracy >=92%, worst-case mixed rejection >=80% and unrelated OOD >=85%. Persist the selected parameters before importing fresh lockbox. Strict validation criteria were met: clean/stress coverage 98.40%/96.49%, accepted accuracy 98.70%/99.06%, minimum mixed rejection 96.10%, minimum OOD 95.61%. Chosen threshold: confidence >=.45, margin >=0, mixed <=.85, OOD <=.20, segment-disagreement <=.75. (V3 used OOD <=.25.)
- Training known after augmentation: 18,119. Validation known 1,878, mixed 820, unrelated OOD 205. Fresh lockbox: 1,999 unique known, 320 mixed (approximately one quarter interleaved), and 296 unrelated OOD examples; eight new topic names. Distinct template families and content; assert exact nonoverlap and topic separation. Model source and lockbox SHA-256 frozen before predictions. All examples were authored synthetically here; real OCR pages and third-party copyrighted exam sets were not accessed.

## Fresh locked holdout: V3 vs V4

| Metric | V3 | V4 |
|---|---:|---:|
| Clean forced macro-F1 | 98.46% | 99.95% |
| OCR-stressed forced macro-F1 | 95.27% | 98.38% |
| Clean accepted coverage | 96.10% | 91.65% |
| Clean accepted accuracy | 99.06% | 100.00% |
| Clean accepted-and-correct / all | 95.20% | 91.65% |
| Stressed accepted coverage | 96.10% | 93.05% |
| Stressed accepted accuracy | 95.63% | 98.92% |
| Stressed accepted-and-correct / all | 91.90% | 92.05% |
| Mixed rejection | 86.88% | 97.50% |
| Stressed mixed rejection | 79.38% | 90.63% |
| Unrelated OOD rejection | 79.73% | 98.99% |
| Stressed unrelated OOD rejection | 87.84% | 96.28% |

Answer-key→exam errors reduced from 35 to 0 clean and 106 to 21 stressed. Exam→answer-key remains 0 both models. Exam→form remains 0. Clean answer-key F1 .9523→1.0, stressed .8399→.9719; clean exam F1 .9554→.9987, stressed .8762→.9542; form F1 1.0 in both runs. The complete per-class confusion matrices are in route-v4-results.json. V4 slightly regresses stressed lecture F1 (1.0→.9765) and sacrifices clean accepted-correct coverage (~3.55 percentage points). These tradeoffs matter. Synthetic perfect accepted accuracy must not be treated as a real-world guarantee.

Total measured CPU run took 58.54s; whole process peak RSS ~547 MiB. V3 portable loader warm p50/p95 1.58/2.15ms; V4 sklearn + portable gates + segment inference 6.84/9.13ms. These runtime figures use different implementations, and must not be construed as an apples-to-apples deployment benchmark.

## Reproduce

Python/NumPy/scikit-learn 1.8.0, same folder as earlier experiments with verified V3 artifact. Extract the [exact V3 public archive](https://huggingface.co/hzjanuary/VietRoute-Doc-Lexical/resolve/a0e2922ee2776eee0d4f53b308eba2fce27bb231/VietRoute-Doc-Lexical-v3.zip) into a fresh directory and place its route-v3-portable metadata.json and weights.npz alongside the tracked parity.json. The evaluator verifies the hashes.

```sh
sha256sum -c route-v4-freeze.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python route_v4_eval.py
```

Source: route_v4_corpus.py, route_v4_lockbox.py, route_v4_eval.py. Threshold and metrics: route-v4-selection.json, route-v4-results.json. No tuning on the newly disclosed lockbox is allowed in future; use a fresh lockbox for each material model revision.

## Safe portable V4 artifact

Export includes the new known head plus frozen verified V3 gates in a self-contained JSON/NPZ artifact. No pickle or joblib. Files route-v4-portable/metadata.json (3,980,610 bytes) and weights.npz (4,645,500 bytes; ~8.23 MiB total). Loader portable_route_v4.py requires shared TF-IDF helper portable_route_v2.py and NumPy. Run:

```sh
python portable_route_v4.py route-v4-portable 'Nội dung OCR tiếng Việt...'
```

Predict returns suggested label, acceptance flag, known probabilities, confidence, margin, mixed probability, unrelated OOD probability, and segment-disagreement score. To export again in a clean directory without existing V4 metadata or weights, run `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python export_route_v4.py`. Verified 254 parity cases including independent validation, disclosed lockbox known/mixed/OOD/stressed, and edge cases; 100% decision parity; max absolute error 2.8866e-15. Artifact checksums in parity.json. This is an implementation parity check, not a fresh performance benchmark.

## Conclusion and limitations
V4 is a strong conservative assistive variant for synthetic mixed/unknown rejection and known-class accuracy, with explicit acceptance tradeoff. Use V3 when clean routing coverage is valued more; neither is validated for real autonomous use. Synthetic grammar and OCR perturbations do not represent varied scan layouts, handwriting, line-order and image crop errors, nuanced ambiguous documents, or long realistic unrelated samples. Segment detector may abstain on a legitimate document containing quoted exam questions or embedded sample answer key. Real independently labeled rights-cleared OCR is now the priority before further model iterations; measure calibration and acceptance tradeoffs with human-review capacity, not only forced macro-F1. Never discard or grade documents automatically based on this router. No GPU was used; all results are research-only.
