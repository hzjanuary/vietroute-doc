# VietRoute Doc V3 — matched contrast and separated rejection gates

**Research only.** V3 improves coverage, true unrelated-OOD rejection, and OCR-stressed known classification compared with V2 on a fresh frozen synthetic lockbox. Mixed-page detection regressed; no production-ready claim is made.

## Experimental design
- Add original matched exam/form contrast pairs: the topic, neutral header, number of fields/check boxes, and layout are identical within each pair; function-bearing phrases differ (solve/justify vs register/declare/contact). Twelve training topics and six validation topics are independent. All labels retain the existing V2/earlier training sources; all prior test and lockbox examples remain excluded.
- Add fresh unrelated OOD examples (brief chat, logs, notifications, commands, recipe snippets, incomplete fragment/noise), with separate validation patterns. Retain original synthetic mixed pages and generate new pairs using ordinary line breaks, without a special separator. Separate mixed-vs-known and unrelated-OOD-vs-known gates from six-class forced classification, rather than one conflated unknown head.
- Generate independent original V3 holdout: 1,959 unique known pages (matched exam/form plus other document families), 300 mixed pages, 287 unrelated OOD pages, eight distinct topics. Freeze training code, calibration and holdout source hashes before predictions. Training/validation exact-overlap and topic separation checks pass. No private exam papers, real logs or third-party dataset rows were used.
- Train character 2–5 and word 1–3 n-gram TF-IDF logistic regression heads; maintain clean known rows plus a deterministically stressed view of one third. No GPU. Training datasets after augmentation: known 14,935, mixed 3,547, unrelated OOD 1,459. Validation: known 1,582, mixed 520, OOD 205.
- Select thresholds using both clean and stressed validation with declared targets: coverage >=80% each, accepted accuracy >=92% each, worst-of-clean/stress mixed rejection >=75%, unrelated OOD rejection >=60%. Persist decision before importing the new holdout. Strict validation criteria were met. Chosen thresholds: confidence >=.45, margin >=0, mixed probability <=.85, OOD probability <=.25. Validation clean/stress coverage 98.80%/95.83%, accepted accuracy 100%/99.80%, worst-case mixed rejection 88.08%, OOD rejection 96.59%.
- Compare the already-exported V2 artifact on the exact lockbox against selected V3. No holdout tuning. No model performance was examined prior to the source hash freeze.

## Actual fresh locked holdout results

| Metric | V2 | V3 |
|---|---:|---:|
| Clean forced macro-F1 | 99.04% | 98.64% |
| Stress forced macro-F1 | 88.23% | 95.50% |
| Clean accepted coverage | 70.70% | 96.38% |
| Clean accepted accuracy | 100.00% | 98.52% |
| Clean accepted-and-correct / all | 70.70% | 94.95% |
| Stress accepted coverage | 82.59% | 93.62% |
| Stress accepted accuracy | 93.63% | 95.58% |
| Stress accepted-and-correct / all | 77.34% | 89.48% |
| Mixed rejection | 90.33% | 74.67% |
| Stressed mixed rejection | 78.33% | 67.33% |
| Unrelated OOD rejection | 22.30% | 100.00% |
| Stressed unrelated OOD rejection | 27.87% | 99.30% |

Exam→form misclassifications fell from 9 to 0 clean and 165 to 0 under simulated OCR stress. Form→exam remained zero. Stress exam F1 increased from .6505 to .9521, form F1 .8127 to 1.0. Answer-key F1 regressed from 1.0 to .9558 clean and .9201 to .8547 stressed; this is visible in the complete per-class report. V3 is not universally superior: mixed rejection regresses substantially, accepted clean accuracy is slightly lower, and forced clean F1 is marginally worse. Clean and stressed accepted-correct rates improve greatly while retaining the explicit abstention option.

Entire measured CPU experiment took 40.26s (whole process peak RSS ~595 MiB). V2 tested via NumPy portable loader had warm p50/p95 .80/1.58ms; V3 evaluated via sklearn had 6.30/8.19ms. These timings are not an apples-to-apples runtime comparison because the implementations differ. Both models remain fast enough for research review workflows on this measured CPU; verify intended hardware under load.

## Reproducibility

Run from same directory as earlier experiments using Python/NumPy/scikit-learn 1.8.0:

```sh
sha256sum -c route-v3-freeze.sha256
# If V2 metadata/weights are not already present:
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python export_route_v2.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python route_v3_eval.py
```

Source: route_v3_corpus.py, route_v3_lockbox.py, route_v3_eval.py. Validation selection and actual metrics: route-v3-selection.json, route-v3-results.json. No model or threshold may be re-tuned using the disclosed results from this new lockbox. Another new lockbox is necessary for any subsequent change.

## Safe portable artifact

The frozen V3 three-head model is exported in route-v3-portable/metadata.json (3,983,464 B) and weights.npz (4,597,102 B; ~8.18 MiB combined). NumPy `allow_pickle=False`, no executable serialization. Portable loader requires portable_route_v3.py and its shared TF-IDF helper portable_route_v2.py. Use:

```sh
python portable_route_v3.py route-v3-portable 'Văn bản OCR tiếng Việt...'
```

The loader returns suggested label, acceptance flag, known-class scores, mixed probability, unrelated OOD probability, confidence and margin. These scores are classifier outputs, not calibrated guarantees. Reproduce artifact in a clean directory using `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python export_route_v3.py` (requires route-v3-portable not containing existing metadata or weights). Four frozen metrics and artifact/hash checks are in parity.json: 274 independent validation/disclosed holdout/stress/mixed/OOD/edge inputs; 100% decision parity, maximum absolute probability error 5.6621e-15. This is parity, not an independent new performance estimate. Verify hashes and only load trusted release artifacts.

## Limitations and next research step
All evidence is synthetic. The apparently perfect OOD result is confined to a finite, relatively short and conspicuous synthetic OOD set; it does not establish robustness to real long-form unrelated documents. Matched contrasts address particular functional confusion but do not represent every scanned form or exam. Simulated OCR noise is not measured real OCR degradation. Distinct templates/topics prevent trivial exact train/test leakage, not all stylistic correlations. Real-world deployment would need rights-cleared independently labeled OCR pages, multiple annotators, documented ambiguity policy, and a fresh locked benchmark. User interface should route uncertain cases to human review, never silently discard or grade any document.

The best next CPU research priority is mixed-page/segment consistency and answer-key confusion; preserve high known coverage rather than indiscriminately increasing rejection thresholds. No GPU was used, and no performance claims outside this synthetic setting are warranted.
