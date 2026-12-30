"""Paired V3/V4 evaluation on independently published Vietnamese document inputs.

Prepare and freeze metadata *before* running either model. Cache all source
content outside Git. The report contains aggregates and hashes, never text
or images. The CLI never downloads sources or changes model thresholds.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict

SCHEMA = "vietroute-external-pilot-v1"
MODEL_REVISION = "616db958a20afffeb45186ade4653cd5b9d324a7"
VMMU_REVISION = "9e2fce91c08df89871ec0ca66463d613a4bf122e"
VMMU_FILE = "data/random_subset_ocr-00000-of-00001.parquet"
DOMAINS = ("Biology", "Chemistry", "Geography", "Math", "Physics")
PER_DOMAIN = 10
# Each public PDF contributes only one adjudicated blank form page. Page
# numbers are physical 1-based PDF page numbers, not the printed folio.
FORMS = (
    ("land", "form-land.pdf", 1, "ND-151-2025: blank land registration form 15",
     "https://vubon.daklak.gov.vn/uploads/xa-vubon/tuyentruyen/dat/mau-so-15-xa-vu-bon.pdf"),
    ("residency", "form-residency.pdf", 32, "ND-154-2024: blank vehicle residence form 01",
     "https://congan.hungyen.gov.vn/uploads/files/qd-370-qd-bca-c06-cong-bo-tthc-linh-vuc-cu-tru.pdf"),
    ("cremation", "form-quangngai.pdf", 6, "Blank provincial cremation assistance form 01",
     "https://anphu.quangngai.gov.vn/upload/2007013/20260105/3__Phu_luc_I_-_Danh_muc_va_noi_dung_TTHC_a92a4.pdf"),
    ("subsidy", "form-haiphong.pdf", 15, "Blank artist monthly subsidy termination form 04",
     "https://cdn.haiphong.gov.vn/gov-hpg/6795/tintuc/2025/12/quy-trinh639011496041872987.pdf"),
)
ROOT = Path(__file__).resolve().parent
FROZEN_MANIFEST = ROOT / "results/external-pilot/manifest.json"
FREEZE_FILE = ROOT / "external-pilot-freeze.sha256"
LEGAL_REFERENCE = "https://www.wipo.int/wipolex/en/text/449011"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def json_dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def exe(*args):
    return subprocess.run(args, capture_output=True, check=True, timeout=120).stdout

def select_exam_rows(rows):
    """Use deterministic hash ordering and distinct upstream subject/test IDs.

    Only the national high-school subject strata are selected. The numeric
    test code is the upstream group identifier, not a verified year or title.
    Do not use answer keys, filenames, labels or prompts as model inputs.
    """
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        subject = row["subject"]
        if subject not in DOMAINS:
            continue
        m = re.search(r"_test_([^_]+)_", row["ID"])
        if not m:
            raise ValueError(f"Missing test group at row {i}")
        groups[(subject, m.group(1))].append(i)
    out = []
    for subject in DOMAINS:
        candidates = [g for g in groups if g[0] == subject]
        candidates.sort(key=lambda g: sha(("vietroute-external-v1:" + ":".join(g)).encode()))
        if len(candidates) < PER_DOMAIN:
            raise ValueError(f"Not enough groups in {subject}")
        for group in candidates[:PER_DOMAIN]:
            choices = groups[group]
            i = min(choices, key=lambda idx: sha(rows[idx]["ID"].encode()))
            out.append((i, subject, group[1]))
    return out

def ocr(image_path, lang_dir):
    # No preprocessing or post-correction. Empty OCR outputs remain in the denominator.
    return exe("tesseract", str(image_path), "stdout", "--tessdata-dir",
               str(lang_dir), "-l", "vie", "--psm", "6").decode("utf-8")

def verify_source_files(cache):
    """Check the frozen input bytes before parsing or invoking OCR tools."""
    frozen = verify_frozen_manifest(FROZEN_MANIFEST)
    records = {record["sample_id"]: record for record in frozen["records"]}
    expected = {
        "vmmu.parquet": frozen["vmmu"]["sha256"],
        "vie.traineddata": frozen["preparation"]["language_pack_sha256"],
    }
    for family, filename, *_ in FORMS:
        expected[filename] = records[f"official-{family}"]["source_pdf_sha256"]
    for filename, digest in expected.items():
        try:
            actual = file_sha(Path(cache) / filename)
        except OSError as exc:
            raise ValueError(f"Missing or unreadable frozen source: {filename}") from exc
        if actual != digest:
            raise ValueError(f"Frozen source hash mismatch: {filename}")


def external_path(path, purpose):
    """Resolve symlinks before allowing local-only source or OCR access."""
    resolved = Path(path).resolve()
    if resolved == ROOT or ROOT in resolved.parents:
        raise ValueError(f"Keep {purpose} outside the repository")
    return resolved


def prepare(cache, manifest_path, local_rows_path):
    cache = external_path(cache, "source cache")
    local_rows_path = external_path(local_rows_path, "raw OCR rows")
    verify_source_files(cache)
    import pyarrow
    import pyarrow.parquet as pq
    cache = Path(cache)
    model_input = []
    records = []
    vmmu = cache / "vmmu.parquet"
    rows = pq.read_table(vmmu, columns=["ID", "subject", "image"]).to_pylist()
    lang_sha = file_sha(cache / "vie.traineddata")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for i, subject, test_code in select_exam_rows(rows):
            row = rows[i]
            image = row["image"]["bytes"]
            if not image or not isinstance(image, bytes):
                raise ValueError(f"No image bytes in row {i}")
            img = tmp / "crop.png"
            img.write_bytes(image)
            text = ocr(img, cache)
            rec = {"sample_id": f"vmmu-{i:03d}", "label": "exam",
                   "stratum": "exam_question_crop", "source_group": f"{subject}:{test_code}",
                   "subject": subject, "source_row_index": i,
                   "source_id_sha256": sha(row["ID"].encode()), "image_sha256": sha(image)}
            records.append(dict(rec, transcript_sha256=sha(text.encode()), character_count=len(text)))
            model_input.append({"sample_id": rec["sample_id"], "text": text})
        for family, filename, page, title, url in FORMS:
            pdf = cache / filename
            dest = tmp / "page"
            exe("pdftoppm", "-f", str(page), "-l", str(page), "-r", "200", "-png", "-singlefile", str(pdf), str(dest))
            png = dest.with_suffix(".png")
            text = ocr(png, cache)
            rec = {"sample_id": f"official-{family}", "label": "form",
                   "stratum": "official_blank_form_page", "source_group": family,
                   "page_number": page, "document": title, "source_url": url,
                   "source_pdf_sha256": file_sha(pdf), "image_sha256": file_sha(png)}
            records.append(dict(rec, transcript_sha256=sha(text.encode()), character_count=len(text)))
            model_input.append({"sample_id": rec["sample_id"], "text": text})
    manifest = {"schema": SCHEMA, "model_revision": MODEL_REVISION,
                "vmmu": {"repository": "anvo25/vmmu", "revision": VMMU_REVISION,
                         "file": VMMU_FILE, "sha256": file_sha(vmmu), "license": "MIT (dataset card)",
                         "split": "random_subset_ocr", "citation": "https://arxiv.org/abs/2508.13680",
                         "dataset_card": "https://huggingface.co/datasets/anvo25/vmmu"},
                "forms": {"rights_basis": "Vietnam Intellectual Property Law, Article 15(2): legal and administrative documents excluded from copyright protection; only blank forms assessed",
                          "reference": LEGAL_REFERENCE, "raw_redistribution": False},
                "preparation": {"ocr": exe("tesseract", "--version").decode().splitlines()[0],
                                "language": "vie", "psm": 6, "language_pack_sha256": lang_sha,
                                "pdf_render_dpi": 200, "pdf_renderer": "pdftoppm",
                                "pyarrow": pyarrow.__version__, "exam_samples_per_subject": PER_DOMAIN},
                "records": records}
    # Raw OCR is local-only; do not commit it.
    json_dump(local_rows_path, model_input)
    json_dump(manifest_path, manifest)

def verify_frozen_manifest(manifest_path):
    """Reject a changed lockbox before loading either model.

    The checked-in freeze digest is the replication authority, not hashes
    supplied alongside independently edited input rows.
    """
    entries = FREEZE_FILE.read_text(encoding="utf-8").splitlines()
    expected_path = FROZEN_MANIFEST.relative_to(ROOT).as_posix()
    if len(entries) != 1:
        raise ValueError("Invalid external pilot freeze file")
    digest, sep, name = entries[0].partition("  ")
    if not sep or name != expected_path or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid external pilot freeze entry")
    if file_sha(manifest_path) != digest:
        raise ValueError("Manifest does not match the frozen external pilot")
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def verify_prepared_manifest(manifest_path):
    """Compare all evidence; allow only differing recorded tool versions."""
    frozen = verify_frozen_manifest(FROZEN_MANIFEST)
    prepared = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if prepared.keys() != frozen.keys():
        raise ValueError("Prepared manifest schema differs from frozen pilot")
    for key in frozen:
        if key == "preparation":
            # These version labels can differ provided every source and
            # output hash is identical. Do not ignore OCR settings or hashes.
            versions = {"pyarrow", "ocr"}
            a, b = prepared[key], frozen[key]
            if a.keys() != b.keys() or any(a[k] != b[k] for k in b.keys() - versions):
                raise ValueError("Prepared manifest settings differ from frozen pilot")
        elif prepared[key] != frozen[key]:
            raise ValueError(f"Prepared manifest {key} differs from frozen pilot")


def verify_inputs(manifest, rows):
    if manifest.get("schema") != SCHEMA or manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("Unsupported evaluation protocol or model revision")
    ids = [r["sample_id"] for r in manifest["records"]]
    groups = [r["source_group"] for r in manifest["records"]]
    if len(ids) != len(set(ids)) or len(groups) != len(set(groups)):
        raise ValueError("Duplicate sample ID or source group")
    if Counter(r["label"] for r in manifest["records"]) != {"exam": len(DOMAINS)*PER_DOMAIN, "form": len(FORMS)}:
        raise ValueError("Unexpected class counts")
    if [r["sample_id"] for r in rows] != ids:
        raise ValueError("Row IDs/order do not match frozen manifest")
    for r, x in zip(manifest["records"], rows):
        if sha(x["text"].encode()) != r["transcript_sha256"] or len(x["text"]) != r["character_count"]:
            raise ValueError(f"Changed OCR input for {r['sample_id']}")

def verify_model(cache, version):
    """Read only the two expected files from public artifact, never execute zip code."""
    z = Path(cache) / f"{version}.zip"
    expected = json.loads((ROOT / f"route-{version}-portable/parity.json").read_text())["files"]
    dest = Path(cache) / f"frozen-{version}"
    dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as archive:
        for file, digest in expected.items():
            member = f"route-{version}-portable/{file}"
            size_key = "metadata_bytes" if file == "metadata.json" else "weights_bytes"
            parity = json.loads((ROOT / f"route-{version}-portable/parity.json").read_text())
            if archive.getinfo(member).file_size != parity[size_key]:
                raise ValueError(f"Artifact size mismatch: {member}")
            data = archive.read(member)
            if sha(data) != digest:
                raise ValueError(f"Artifact hash mismatch: {member}")
            (dest / file).write_bytes(data)
    return dest, expected

def failed_gates(p, t):
    """List each independent reject gate, without changing the threshold."""
    checks = {"confidence": p["confidence"] < t["confidence"],
              "margin": p["margin"] < t["margin"],
              "mixed": p["mixed_probability"] > t["mixed_max"],
              "ood": p["ood_probability"] > t["ood_max"]}
    if "segment_max" in t:
        checks["segment"] = p["segment_disagreement"] > t["segment_max"]
    failed = [name for name, bad in checks.items() if bad]
    if bool(failed) == p["accepted"]:
        raise ValueError("Reject gate diagnosis disagrees with model decision")
    return failed

def score(rows):
    """Retain all inputs including empty OCR and abstentions."""
    n = len(rows)
    accepted = sum(r["accepted"] for r in rows)
    forced_correct = sum(r["label"] == r["suggested_label"] for r in rows)
    accepted_correct = sum(r["accepted"] and r["label"] == r["suggested_label"] for r in rows)
    return {"n": n, "forced_correct": forced_correct, "accepted": accepted,
            "accepted_correct": accepted_correct, "accepted_wrong": accepted - accepted_correct,
            "review_required": n-accepted, "coverage": accepted/n,
            "accepted_accuracy": accepted_correct/accepted if accepted else None,
            "correct_of_all": accepted_correct/n,
            "suggested_label_counts": dict(sorted(Counter(r["suggested_label"] for r in rows).items())),
            "failed_gate_counts": dict(sorted(Counter(g for r in rows for g in r.get("failed_gates", [])).items()))}

def evaluate(cache, manifest_path, local_rows_path, output_path):
    manifest = verify_frozen_manifest(manifest_path)
    cache = external_path(cache, "source cache")
    local_rows_path = external_path(local_rows_path, "raw OCR rows")
    output_path = external_path(output_path, "replication output")
    rows = json.loads(local_rows_path.read_text())
    verify_inputs(manifest, rows)
    from portable_route_v3 import PortableRouterV3
    from portable_route_v4 import PortableRouterV4
    # Exact duplicate check against generated training and calibration source strings.
    from route_v3_eval import data
    from route_v4_eval import new_data
    tr, mx, od, va, vm, vo = data()
    tr4, va4, vm4, vo4 = new_data()
    training_hashes = {sha(x.encode()) for _, x in tr+mx+od+tr4}
    calibration_hashes = {sha(r[1].encode()) for r in va+va4} | {sha(x.encode()) for x in vm+vo+vm4+vo4}
    overlap_train = sum(sha(x["text"].encode()) in training_hashes for x in rows)
    overlap_cal = sum(sha(x["text"].encode()) in calibration_hashes for x in rows)
    if overlap_train or overlap_cal:
        raise ValueError("Exact training or calibration overlap")
    result = {"schema": SCHEMA, "manifest_sha256": file_sha(manifest_path),
              "n": len(rows), "exact_train_overlap": overlap_train, "exact_calibration_overlap": overlap_cal,
              "empty_ocr_count": sum(not x["text"].strip() for x in rows), "models": {}}
    paired = {}
    for version, cls in (("v3", PortableRouterV3), ("v4", PortableRouterV4)):
        dest, hashes = verify_model(cache, version)
        router = cls(dest)
        predictions = []
        for rec, row in zip(manifest["records"], rows):
            p = router.predict(row["text"])
            predictions.append({"label": rec["label"], "stratum": rec["stratum"],
                                "subject": rec.get("subject"), "suggested_label": p["suggested_label"],
                                "accepted": p["accepted"], "failed_gates": failed_gates(p, router.threshold)})
        strata = {s: score([p for p in predictions if p["stratum"] == s])
                  for s in sorted({p["stratum"] for p in predictions})}
        subjects = {s: score([p for p in predictions if p["subject"] == s]) for s in DOMAINS}
        paired[version] = predictions
        result["models"][version] = {"artifact_hashes": hashes, "thresholds": router.threshold,
                                     "strata": strata, "exam_subjects": subjects}
    def outcome(p):
        if not p["accepted"]:
            return "review"
        return "correct" if p["suggested_label"] == p["label"] else "wrong"
    result["paired_acceptance_transitions"] = {}
    for stratum in ("exam_question_crop", "official_blank_form_page"):
        result["paired_acceptance_transitions"][stratum] = dict(sorted(Counter(
            outcome(a) + "_to_" + outcome(b) for a, b in zip(paired["v3"], paired["v4"])
            if a["stratum"] == stratum
        ).items()))
    json_dump(output_path, result)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "verify-prepared", "evaluate"])
    p.add_argument("--cache", type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--local-rows", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.mode == "verify-prepared":
        verify_prepared_manifest(a.manifest)
        print("Prepared evidence matches the frozen external pilot")
    elif a.mode == "prepare":
        if a.cache is None or a.local_rows is None:
            p.error("--cache and --local-rows are required in prepare mode")
        prepare(a.cache, a.manifest, a.local_rows)
    else:
        if a.cache is None or a.local_rows is None:
            p.error("--cache and --local-rows are required in evaluate mode")
        if a.output is None:
            p.error("--output is required in evaluate mode")
        evaluate(a.cache, a.manifest, a.local_rows, a.output)
