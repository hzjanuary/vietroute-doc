# VietRoute Doc — Vietnamese document routing

A preliminary research baseline for routing Vietnamese page OCR into six document types: exam, answer key, lecture, form, table, prose. It is **not ready for production** and must not be represented as a validated Vietnamese real-document benchmark.

## Reproduce
Python 3; install numpy, scikit-learn==1.8.0, joblib. On Linux, run:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python pilot.py
```

This produces results.json and a compressed baseline.joblib file. The model is a character 2–5 gram TF-IDF logistic regression classifier. Do not load a joblib artifact from an untrusted source.

## Data and evaluation
All example sentences and grammar templates were freshly authored for this experiment, not taken from actual test papers, OCR datasets, private documents, or user data. The three splits contain distinct template families and nonoverlapping nominal topics; an assertion checks exact text duplicates across splits. Each label crosses every topic within each split. The generator produces 2700 training, 600 validation, and 1080 test examples. The paired stress test simulates partially missing accents, character substitutions, dropped characters, and removed headers; it does not simulate image-based OCR or measured real OCR performance. Mixed test pages combine separate class examples; the additional seven unknown examples are deliberately limited. The original synthetic templates and generated text are included under the repository's MIT license. No third-party data was used.

## Observed result
See results.json for the full per-class report and confusion matrices. Held-out macro-F1 was only 0.666 (clean) and 0.673 (synthetically stressed). Lecture failure was especially severe (clean F1 0.0). The probability threshold selected using only stressed validation examples retained approximately 95% of clean and 94% of stressed test pages, but accepted-page accuracy was only about 76%. The threshold rejected 3 of 100 mixed pages and none of seven unknown samples. A confidence threshold alone does not solve open-set document classification.

This experiment has few grammar families, contrived content, narrow vocabulary, unequal real-world page distribution assumptions, and no independent human-labeled scans. It measures generalization across these synthetic templates only. Real OCR errors (reading order, typography, broken columns, crop artifacts) are not covered adequately.

## Next experiment
1. Expand independent authors and template families, include real-page OCR only where redistribution rights and source separation have been documented, and treat real exam keys with copyright caution. Keep private V-SAT documents out of public artifacts.
2. Add layout features (row consistency, number of columns, question-option markers, blanks/checkboxes, line and paragraph geometry) rather than filename, source ID, class-name metadata or generator IDs. Evaluate layout-only and text-only ablations.
3. Benchmark frozen multilingual-e5-small (MIT; 384 dimensions, 512 tokens; prefix non-retrieval inputs with query:) using a trained linear head. Its upstream card: https://huggingface.co/intfloat/multilingual-e5-small. This is a frozen encoder probe, not backbone fine-tuning.
4. For a separate supervised transformer experiment, use DistilBERT multilingual cased, Apache-2.0, 134M parameters, six layers: https://huggingface.co/distilbert/distilbert-base-multilingual-cased. Compare frozen head and trainable last layer using a separate validation split, report training cost and exported ONNX/quantized artifact size, benchmark CPU p50/p95 latency and RSS. No training has been run on either transformer.
5. Create dedicated validation unknown and mixed examples independent of the test unknown/mixed pages. Select abstention thresholds there with explicit minimum coverage and target accepted accuracy; use calibration and an unknown score. Do not optimize against test outcomes. Report classwise F1, balanced accuracy, confusion matrix, abstention coverage, accepted error, mixed/OOD rejection, OCR robustness, and performance on independently authored real scans.

The intended use is cautious review-assist ingestion. Do not use a prediction to grade an exam, discard a student's response, or make other irreversible decisions automatically.

## Exploratory open-set follow-up

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python improved.py
```

The follow-up compares four variants on validation only: lexical, lexical + structural text features, lexical + unknown class, and lexical + structure + unknown class. Train-only mixed/OOD examples (600) and validation-only mixed/OOD examples (180) are generated from separate content and templates; strict exact-overlap checks exclude all known final OOD and mixed test strings from the training and validation unknown sets. The final combined model uses 20 structural features derived from OCR text (numeric/line/blank/punctuation patterns, not image geometry) and a seventh unknown class. It uses a confidence floor and a top-two known-class probability margin selected on validation, not on the final mixed/OOD samples. See improved-results.json for exact validation trade-offs, timings and confusion matrices.

- Selected confidence 0.50, margin 0.45. Validation coverage 75.83%, accepted accuracy 94.95%, mixed/OOD rejection 73.89%.
- Clean held-out forced-known F1 0.76944, coverage 51.85%, accepted accuracy 89.29%.
- Synthetic stressed forced-known F1 0.79515, coverage 61.85%, accepted accuracy 87.72%.
- Rejected 96/100 mixed pages and 5/7 unknown examples.
- Warm CPU p50 1.97 ms, p95 2.90 ms on the measured cloud machine. Peak RSS approximately 249 MiB (whole process with multiple variants).
- No improved pickle artifact has been exported, because the structural extractor is custom Python code. Re-run the script to reproduce the baseline. The original compressed joblib is intended only for trusted local evaluation; never load an unknown pickle/joblib file.

**Exploratory only:** This follow-up was conducted after seeing earlier results from the same test set. Its final score cannot be treated as a new independent blind evaluation. A fresh audit set, independent authors, and actual OCR pages are mandatory before publishing a quantitative performance or production claim. Coverage of only about half the clean known pages means the system is currently a review aid, not an autonomous classifier. Real unknowns are particularly underrepresented by this very small test.

## Frozen synthetic holdout (later, independent templates)

See [BLIND-EVALUATION.md](BLIND-EVALUATION.md) and blind-results.json for the newly authored locked holdout. Unlike the exploratory follow-up above, its corpus was frozen before predictions and neither model nor thresholds were retuned. The improved open-set model substantially **underperformed** the initial lexical model on fresh known document families (macro-F1 0.608 versus 0.756), while rejecting mixed pages much better (100% versus 10%). The improved model's 28.83% clean coverage makes it unsuitable for production. These negative results are retained to avoid overstating the exploratory performance.

## Supervised transformer experiment

See [TRANSFORMER-EXPERIMENT.md](TRANSFORMER-EXPERIMENT.md) for the fixed DistilBERT multilingual LoRA Colab recipe, requirements, safety/time guards and reproducible smoke test. Official pinned base SHA and safetensors availability were verified. The training protocol has since been run; see the measured result below.

## Measured transformer result (2026-12-23)

The [fixed LoRA run](results/distilbert-t4/report.md) completed all 414 steps on a Tesla T4 and was evaluated without retuning the disclosed benchmark. The 2,977,580-byte checkpoint was saved privately, downloaded again with a matching SHA-256 and passed a fresh PEFT reload and seven-logit forward pass.

| Metric | Initial lexical | Structural open-set | DistilBERT LoRA |
|---|---:|---:|---:|
| Clean forced macro-F1 | 0.75571 | 0.60844 | 0.60264 |
| Stressed forced macro-F1 | 0.68903 | 0.58048 | 0.50260 |
| Clean accepted coverage | 88.06% | 28.83% | 22.30% |
| Clean accepted accuracy | 82.74% | 84.38% | 57.07% |
| Unknown rejection | 19.32% | 54.55% | 57.95% |
| Mixed rejection | 10% | 100% | 90.83% |

The transformer underperforms the simpler baseline. **Not recommended for deployment.** The trained adapter remains private rather than being promoted as a capable public model. The full measured metadata, calibration thresholds and metrics are open for reproduction.

## Inference interface

The calibrated interface is implemented in `predict.py`. Run with a validated adapter and paired calibration file. Low confidence, low margin or an unknown winner yields `review_required`. Four routing unit tests pass. The private adapter's separate fresh reload and finite seven-logit forward pass succeeded; its quality is not deployment-ready.

## V2: function-based corpus and dual-head CPU classifier

A new, source-separated [V2 research report](ROUTE-V2-EXPERIMENT.md) documents a major improvement on another synthetic lockbox (1,793 known, 250 mixed, and 135 unrelated unknown pages). This is a new benchmark, **not directly comparable with the earlier DistilBERT benchmark**. The prior lexical baseline and the V2 candidate were both measured on the same new set.

| Metric | Earlier lexical | V2 |
|---|---:|---:|
| Clean forced macro-F1 | 70.64% | 95.47% |
| Stressed forced macro-F1 | 70.44% | 95.40% |
| Clean accepted coverage | 96.77% | 56.61% |
| Clean accepted accuracy | 76.37% | 99.01% |
| Mixed rejection | 1.60% | 95.20% |
| Unrelated unknown rejection | 30.37% | 28.15% |

The CPU model is still research-only: clean abstention coverage and unrelated OOD rejection are insufficient for autonomous use. A portable, non-pickle artifact is reproducible using the export script, with exact decision parity on 224 examples. See the report and aggregate evidence for its limitations and next research steps.

## V3: matched exam/form contrasts and separate rejection gates

[V3 report](ROUTE-V3-EXPERIMENT.md) describes a further CPU-trained iteration. On a **fresh** synthetic lockbox of 1,959 known, 300 mixed and 287 unrelated OOD pages, V2 and V3 were evaluated on identical examples. Clean accepted-and-correct / all improved 70.70% → 94.95%; stressed correct / all improved 77.34% → 89.48%. Unrelated OOD rejection increased 22.30% → 100%, but mixed rejection fell 90.33% → 74.67%. These are synthetic research results, not real-world validation. Exam-to-form stress errors fell 165 → 0; answer-key classification regressed. The three-head model is portable JSON/NPZ, with all 274 parity decisions matching the fitted estimator. Do not use for autonomous routing or grading.

## V4: independent segment consistency and answer-key contrasts

The [V4 report](ROUTE-V4-EXPERIMENT.md) compares V3 and V4 on another independently authored frozen synthetic set of 1,999 known, 320 mixed and 296 unrelated OOD documents. V4 is a conservative review-assist option: mixed rejection 86.88% → 97.50%, unrelated OOD rejection 79.73% → 98.99%, stress macro-F1 95.27% → 98.38%. Clean accepted-and-correct / all fell 95.20% → 91.65%, so V3 remains the higher-coverage option. V4 accepted accuracy was 100% on this finite synthetic clean set, not a guarantee on real documents. The full per-class report preserves remaining tradeoffs. The versioned portable research artifacts are hosted on [Hugging Face](https://huggingface.co/hzjanuary/VietRoute-Doc-Lexical); the original V3 root files remain available.

## External image-to-text routing pilot

[External pilot](EXTERNAL-PILOT.md) measures the released V3 and V4 artifacts unchanged on 50 independently published real Vietnamese exam **question crops** and 4 government-issued **blank-form pages** using Tesseract OCR. V4 accepted 17/50 exam crops (16 correct, one wrong), compared with V3's 17/50 (15 correct, two wrong). Both suggested the right label for all four forms but abstained on every form; the mixed gate is a concrete next research target. This is not a full-exam-page benchmark, not a new trained model, and not production validation. Only source hashes, manifest and aggregate evidence are published.
