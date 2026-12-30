# External routing pilot: exam crops and blank official forms

**Research only.** This is the first measured external image-to-text routing pilot for the released V3 and V4 lexical artifacts. It is not a full-document OCR benchmark and does not establish production readiness. No training, threshold selection, or model modification took place after seeing this pilot. The synthetic lockboxes, results and model artifacts remain unchanged.

## Sources and rights

- **Exam question crops (50).** [VMMU](https://huggingface.co/datasets/anvo25/vmmu), [paper](https://arxiv.org/abs/2508.13680), exact dataset revision `9e2fce91c08df89871ec0ca66463d613a4bf122e`. The dataset card credits Dang, Vo, Villa-Cueva, Tau, Dm, Solorio and Kim and declares MIT for the dataset. It describes real official high-school exam questions extracted from PDF renders and verified by native Vietnamese speakers. We use only the five high-school subjects (Biology, Chemistry, Geography, Mathematics and Physics), not driving-test or IQTest items. We do **not** assert an independent copyright license for every original source exam, and therefore publish neither the crops nor their OCR text. This is strictly a research evaluation of question-sized image crops, not a reconstruction of full exam pages.
- **Official blank form pages (4).** Direct public PDFs published by Vietnamese government bodies: [Dak Lak land registration form](https://vubon.daklak.gov.vn/uploads/xa-vubon/tuyentruyen/dat/mau-so-15-xa-vu-bon.pdf), [Hung Yen residence/vehicle form](https://congan.hungyen.gov.vn/uploads/files/qd-370-qd-bca-c06-cong-bo-tthc-linh-vuc-cu-tru.pdf), [Quang Ngai cremation assistance form](https://anphu.quangngai.gov.vn/upload/2007013/20260105/3__Phu_luc_I_-_Danh_muc_va_noi_dung_TTHC_a92a4.pdf), [Hai Phong subsidy termination form](https://cdn.haiphong.gov.vn/gov-hpg/6795/tintuc/2025/12/quy-trinh639011496041872987.pdf). The pages are blank official templates; source PDFs include legal/administrative appendices, so the research-use rights basis is the exclusion of legal and administrative documents under [Vietnam Intellectual Property Law Article 15(2), WIPO Lex](https://www.wipo.int/wipolex/en/text/449011). We publish only source URLs, page numbers, hashes and aggregate scores. No filled personal forms, private exams or V-SAT/user material are used. All four selected form pages were checked for their blank fields. The examination OCR inputs all showed question markers and no candidate-information field markers; no personal records were collected.

The dataset access and rights claims above describe the sources and research protocol, not a license grant for third-party images. The repository's MIT license covers our code and new aggregate evidence; source material retains the respective upstream terms.

## Frozen protocol

Before loading model weights or making predictions, we selected 10 deterministic, distinct upstream subject/test-code groups per high-school subject from the pinned `random_subset_ocr` parquet. Within each group one row was chosen by hashed upstream ID. The code is a source grouping identifier reported by VMMU, not independent verification of the actual exam year or publisher. All 50 images are evaluated individually. Each official form is one physical page from one distinct PDF, with function labels chosen before inference. The residence/vehicle source page lacks an extractable PDF text layer; the other three have one. All four were rasterized at 200 dpi for OCR. The four forms are only a small, convenience-selected smoke sample of different administrative functions, not a representative sample of all Vietnamese forms.

Tesseract 5.5.0, Vietnamese language pack, page segmentation 6. No correction, metadata prompts, answer keys, filename features or source identifiers are passed to either model. The PDF render tool was Poppler `pdftoppm` 26.05.0. There were no empty OCR outputs. The manifest contains content hashes, lengths, labels, source pointers and unique source-group identifiers but no text, raw PDF bytes, images or answer labels from VMMU. It was committed locally as `a522c0c6306e25cc38302a6bbbf62fd107934a44` **before** inference. Exact training/calibration text overlap checks against the generated V3 and V4 data found 0 of 54 in each. This does not prove zero semantic overlap, but the existing model training/validation material was generated from authored synthetic templates rather than these sources.

Both released models use their repository-tracked checksummed JSON/NPZ artifacts from the pinned [Hugging Face release](https://huggingface.co/hzjanuary/VietRoute-Doc-Lexical/tree/616db958a20afffeb45186ade4653cd5b9d324a7). The evaluation verifies the file sizes and SHA-256 hashes recorded in each `parity.json`. No code from the model ZIP is executed and no pickle is loaded. The reported thresholds are unchanged. This is a new external pilot, **not** a tuning/calibration set and should not be used to claim improvement after retuning.

## Results (54 source groups, CPU)

| Stratum and metric | V3 | V4 |
|---|---:|---:|
| Exam crops, forced correct | 38/50 (76%) | 37/50 (74%) |
| Exam crops, accepted coverage | 17/50 (34%) | 17/50 (34%) |
| Exam crops, accepted correct | 15/17 (88.24%) | 16/17 (94.12%) |
| Exam crops, correct / all | 15/50 (30%) | 16/50 (32%) |
| Exam crops, accepted wrong | 2/50 | 1/50 |
| Blank forms, forced correct | 4/4 | 4/4 |
| Blank forms, accepted coverage | 0/4 | 0/4 |
| Blank forms, accepted accuracy | undefined | undefined |

Do not combine these unlike strata into a single generalized accuracy estimate. V4 has one more accepted correct exam crop at equal, very low coverage; forced-label accuracy decreases by one. The paired transitions show 14 crops accepted correctly by both, 1 V3-correct crop sent to review by V4, 2 V3-review crops accepted correctly by V4, 2 V3-wrong crops sent to review by V4, and 1 V3-review crop accepted incorrectly by V4. Thirty are rejected by both. All four forms were rejected by both despite the forced label being correct. Both models accepted 0/10 biology crops.

The existing mixed gate rejects **all four forms** in both versions; it also rejects 20/50 exam crops in each. Confidence gates reject 20 (V3) and 21 (V4) exam crops; V4's segment gate rejects 3. These counts overlap and must not be added. V4 suggests `answer_key` on 8/50 exam crops versus 1/50 for V3, so the synthetic answer-key gain does not transfer cleanly to this different input shape. The complete aggregate subject counts and paired transitions are in [metrics.json](results/external-pilot/metrics.json).

No statistical significance claim is appropriate. The crop benchmark is biased toward visually grounded questions and lacks full-page layout and exam headers. Four blank pages cannot estimate real form coverage reliably. No independent real mixed, answer-key, lecture, table or prose evaluation was run. No CER/WER, GPU speed, or OCR model comparison is claimed. The text router cannot recover visual evidence lost by OCR.

## Reproduction

Prerequisites: Python 3, `numpy==2.3.5`, `scikit-learn==1.8.0`, `joblib`, a maintained PyArrow version (the measured run used 25.0.1; use a current security-patched reader for the public parquet), Tesseract 5.5.0 and Poppler. Pin/verify every input hash before interpreting a rerun. The frozen manifest records the measured pyarrow version, so a different library version may change the manifest metadata; it must not change row selection or text/image hashes.

Place source files in a cache **outside the repository**. Download these pinned archives and language pack:

```sh
CACHE=/tmp/vietroute-external
mkdir -p "$CACHE"
MODEL=616db958a20afffeb45186ade4653cd5b9d324a7
for v in v3 v4; do
  curl -fL "https://huggingface.co/hzjanuary/VietRoute-Doc-Lexical/resolve/$MODEL/VietRoute-Doc-Lexical-$v.zip" -o "$CACHE/$v.zip"
done
curl -fL "https://huggingface.co/datasets/anvo25/vmmu/resolve/9e2fce91c08df89871ec0ca66463d613a4bf122e/data/random_subset_ocr-00000-of-00001.parquet" -o "$CACHE/vmmu.parquet"
curl -fL "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/87416418657359cb625c412a48b6e1d6d41c29bd/vie.traineddata" -o "$CACHE/vie.traineddata"
curl -fL "https://vubon.daklak.gov.vn/uploads/xa-vubon/tuyentruyen/dat/mau-so-15-xa-vu-bon.pdf" -o "$CACHE/form-land.pdf"
curl -fL "https://congan.hungyen.gov.vn/uploads/files/qd-370-qd-bca-c06-cong-bo-tthc-linh-vuc-cu-tru.pdf" -o "$CACHE/form-residency.pdf"
curl -fL "https://anphu.quangngai.gov.vn/upload/2007013/20260105/3__Phu_luc_I_-_Danh_muc_va_noi_dung_TTHC_a92a4.pdf" -o "$CACHE/form-quangngai.pdf"
curl -fL "https://cdn.haiphong.gov.vn/gov-hpg/6795/tintuc/2025/12/quy-trinh639011496041872987.pdf" -o "$CACHE/form-haiphong.pdf"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python external_route_eval.py prepare --cache "$CACHE" --manifest "$CACHE/manifest.json" --local-rows "$CACHE/rows.json"
```

Preparation now checks the exact cached Parquet, Vietnamese language pack and four source PDF hashes against the committed freeze **before** parsing or invoking OCR. A missing or changed input fails immediately; this preflight is an integrity check, not a sandbox or a new license grant.

Run the machine-checkable comparison against the [frozen manifest](results/external-pilot/manifest.json). It verifies source metadata, OCR settings, sample labels, IDs, order and hashes. Only the recorded PyArrow and Tesseract version strings may differ, and then only if all evidence matches. The evaluate command independently requires the exact committed manifest digest and verifies every local OCR row before model loading. An edited manifest is not a replication even if its own transcript hashes match. Do not silently replace the lockbox:

```sh
python external_route_eval.py verify-prepared --manifest "$CACHE/manifest.json"
python external_route_eval.py evaluate --cache "$CACHE" --manifest results/external-pilot/manifest.json --local-rows "$CACHE/rows.json" --output "$CACHE/metrics.json"
diff -u results/external-pilot/metrics.json "$CACHE/metrics.json"
```

Raw OCR rows and the source cache must stay outside the repository, including when a path resolves through a symlink. Evaluation output must also stay outside the repository to avoid overwriting committed evidence. The script rejects these paths before source parsing or model loading; it never downloads data, modifies a model, or publishes a checkpoint.

## Next research decision

The limiting factor on these four official forms is not the forced routing label but the abstention policy, specifically the mixed gate. A sensible next experiment is to collect a **separate** rights-cleared calibration corpus of blanks and non-sensitive form variants across more issuers, along with full exam pages whose reuse rights are documented and real mixed/OOD negatives. Consider a length- or scope-aware review policy and richer line/layout features. Compare changes on a newly frozen external evaluation set; leave this pilot fixed and disclosed. Do not lower existing rejection thresholds merely to improve these 54 cases. Both versions remain human-review aids; no new model is released from this evaluation.
