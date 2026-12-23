# Measured T4 LoRA pilot

## Outcome

Completed 414/414 update steps, over 3,300 training and 780 validation examples of original synthetic Vietnamese text. Exact base revision and license were verified, no third-party or private pages were trained on. The final frozen recipe is the version at commit `ff0331a2217504fa77df3f68b8d2de9b274558e6`. The test benchmark (888 known pages, 88 unknown, 120 mixed) was **previously disclosed**; this is not a fresh blind or real OCR benchmark.

- GPU: Tesla T4; torch 2.14.1+cu130; Transformers 4.57.3; PEFT 0.18.0.
- Measured script elapsed time to final training checkpoint: 19.62 s; full benchmark: 22.22 s. These are the script-reported timings, not Colab startup or network costs.
- Peak GPU tensor allocation: 924.63 MiB (not total VRAM process usage).
- Trainable parameters: 743,431 of 136,073,486.
- Adapter bytes: 2977580; SHA-256 `9d8e5cfce82d912adb5f6153b9397a4138ef94f970d474ac999f93490d584a23`.
- Private repository upload, SHA-256 redownload, 28 tensor-key check (LoRA plus both heads), and fresh finite output of shape (1,7) passed. These checks establish artifact integrity, not classifier quality.

## Results

Validation-selected thresholds: confidence 0.55; known-class margin 0.50. Validation coverage 90%, accepted accuracy 97.22%, unknown rejection 92.22%. These do not generalize to the disclosed template/topic holdout.

| Metric | Clean | Synthetic stress |
| --- | ---: | ---: |
| Forced known macro-F1 | 0.60264 | 0.50260 |
| Coverage | 22.30% | 27.93% |
| Accepted accuracy | 57.07% | 58.06% |
| Accepted-and-correct / all | 12.73% | 16.22% |
| Unknown rejection | 57.95% | 38.64% |
| Mixed rejection | 90.83% | 88.33% |

Exam versus answer-key and lecture versus prose confusions are particularly severe. The lexical baseline's clean macro-F1 0.75571 and coverage 88.06% are substantially better. Do not train or tune again on these same results as if they were blind, and do not use this adapter for grading or automatic routing. A next experiment needs independent human-labeled, properly licensed real OCR and a new lockbox, or a narrowly scoped task with representative data. Preserve the negative result rather than selectively reporting validation metrics.

The observed aggregate JSON files are the outputs read directly from the verified saved checkpoint experiment. No raw test data, token, or model weight is published here.
