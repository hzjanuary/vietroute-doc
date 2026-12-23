# Bounded Vietnamese document-router LoRA experiment

**Status: completed once; negative holdout result.** See [measured run](results/distilbert-t4/report.md). The text below documents the original prepared protocol. The CPU-only data/calibration smoke and Python compilation pass. The cloud computer has no PyTorch, Transformers, PEFT or safetensors installed, so no actual model load, forward pass, fine-tuning, or GPU test was performed. The official model metadata was independently retrieved from https://huggingface.co/api/models/distilbert/distilbert-base-multilingual-cased/revision/45c032ab32cc946ad88a166f7cb282f58c753c2e: exact SHA, Apache-2.0, and model.safetensors verified. The script repeats that verification at runtime and refuses any different revision or non-safetensors loading.

## Colab GPU execution

1. Select a GPU runtime (T4 is sufficient in expected capacity; timing is not yet measured). Copy the complete research directory to a persistent Drive path or Colab workspace; do not expose API keys in a notebook. Mount Drive if using a persistent output directory. Existing results, generators and SHA files must travel with the scripts.
2. From that directory install only the recipe dependencies (Colab already provides CUDA-compatible PyTorch >=2.5; do not replace it with CPU torch):

```python
%pip install -r requirements-transformer.txt
```

3. Run the smoke first and then the GPU training job. Choose a **new**, writable output folder. For persistence use an existing parent in mounted Drive.

```python
!python -m py_compile train_distilbert.py
!python train_distilbert.py --data-smoke
!python -u train_distilbert.py --output /content/drive/MyDrive/vi-router-distilbert-run-001
```

The script does not transmit data or model weights elsewhere, does not push to Hugging Face, does not access account secrets, and does not log any key. The only network download is the pinned public model/tokenizer. Hugging Face authentication isn't required for this base; publication, model card, token scope and license notices are separate steps after review.

## Fixed design
- Model: [DistilBERT multilingual cased](https://huggingface.co/distilbert/distilbert-base-multilingual-cased/tree/45c032ab32cc946ad88a166f7cb282f58c753c2e), Apache-2.0, 134M parameters, six transformer layers.
- Classification labels: exam, answer_key, lecture, form, table, prose, unknown.
- Training: original generators only; 2,700 known + 600 unknown/mixed, 3,300 total. Deterministically apply the existing synthetic OCR noise to one third of known and unknown training examples. Validation: 600 stressed known and 180 separate unknown/mixed, never used for gradient updates. No prior or locked test documents are included.
- Model: LoRA r=8/alpha=16/dropout=.05 on the query/value projections, full trainable pre_classifier and classifier heads. FP32 weights with T4-compatible FP16 autocasting, AdamW LR 2e-4, linear warmup/decay, clipping.
- Budget: exactly two epochs, batch 16, dynamic padding, 192 maximum tokens, expected 414 update steps. Validation/inference batch 32. A 27-minute cutoff stops training and preserves a clearly marked partial adapter; a 35-minute overall cutoff protects the experiment. Actual training capacity and elapsed time depend on runtime load; there is no guarantee. If limits prevent completion, do not silently change epochs or claim completed evaluation.
- Save a partial recovery adapter after epoch one, and the final adapter, tokenizer and seven-label classification head immediately after training before evaluating. Confirm safetensors contains LoRA matrices and both classification head modules. Output training metadata, step counts, sizes and runtime. The intentionally unmerged adapter retains a dependency on the pinned Apache-2.0 base.
- Model and data hashes are checked before runtime. No threshold sweep or tuning on the locked test: confidence and top-two known-class margin are selected on independent validation, with explicit 75% coverage / 70% unknown rejection targets (fallback reported if infeasible). Persist selected threshold before importing the held-out corpus.
- Final comparison uses the existing disclosed frozen synthetic benchmark (888 known with 24 families; 88 unknown; 120 mixed), including identical deterministic stress conditions. This is a predeclared comparison benchmark for the transformer, **not** a new independently blind benchmark after previous metrics became visible. Report forced-six-class macro-F1, coverage and accepted accuracy/correct rate, per-class reports and confusion matrices, mixed/unknown rejection, GPU peak allocated bytes and elapsed time. Retain all metrics, including regressions. A new independent lockbox and properly licensed human-labeled OCR documents are still necessary before a real-world public performance claim.

## Existing measured reference results

| Metric | Initial lexical | Structural open-set |
|---|---:|---:|
| Clean forced macro-F1 | 75.57% | 60.84% |
| Stressed forced macro-F1 | 68.90% | 58.05% |
| Clean coverage | 88.06% | 28.83% |
| Clean accepted accuracy | 82.74% | 84.38% |
| Unknown rejection | 19.32% | 54.55% |
| Mixed rejection | 10% | 100% |
| Warm single-page CPU p95 | 1.27 ms | 3.72 ms |

Neither baseline is production-ready; report transformer result even if worse. The transformer script deliberately does not compare GPU batch timing against these CPU single-page latencies as if they were interchangeable. Later, benchmark the exported model locally with measured CPU p50/p95 latency, RSS, and size after safe deployment packaging (ONNX or safetensors); never load pickle from untrusted sources.

## Expected outputs
- partial_adapter/ (recovery or time cutoff; not the final model)
- adapter/adapter_model.safetensors and adapter_config.json, tokenizer
- training.json (complete flag and steps, package versions, GPU, parameters, artifact bytes)
- threshold.json (validation threshold, frontier, target-feasibility flag)
- metrics.json (only after whole fixed benchmark completes)

The first run has since completed; full measurement files are published under results/distilbert-t4/. The weak adapter remains private.
