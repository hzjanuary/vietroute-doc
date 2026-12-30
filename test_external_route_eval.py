import json
from pathlib import Path
import unittest
import tempfile
import sys
from unittest.mock import patch
from collections import Counter

from external_route_eval import (
    DOMAINS, FORMS, MODEL_REVISION, PER_DOMAIN, SCHEMA,
    failed_gates, file_sha, score, select_exam_rows, sha, verify_inputs,
    evaluate, prepare, verify_frozen_manifest, verify_prepared_manifest,
    verify_source_files, FROZEN_MANIFEST,
)

ROOT = Path(__file__).resolve().parent

class ExternalPilotTests(unittest.TestCase):
    def test_select_one_group_and_discard_non_school_domains(self):
        rows = [{"subject": s, "ID": f"{s}_0000_test_{i}_question_{j}_page_1"}
                for s in (*DOMAINS, "DrivingTest")
                for i in range(PER_DOMAIN + 1) for j in range(2)]
        selected = select_exam_rows(rows)
        self.assertEqual(len(selected), 50)
        self.assertEqual(len({(s,g) for _,s,g in selected}), 50)
        self.assertEqual(Counter(s for _,s,g in selected),
                         {s: PER_DOMAIN for s in DOMAINS})
        self.assertEqual(selected, select_exam_rows(rows))

    def test_manifest_detects_transcript_change_and_duplicate_group(self):
        values = [{"sample_id": str(i), "text": f"fixture {i}"} for i in range(54)]
        records = [{
            "sample_id": item["sample_id"], "source_group": str(i),
            "label": "exam" if i < 50 else "form",
            "transcript_sha256": sha(item["text"].encode()),
            "character_count": len(item["text"]),
        } for i,item in enumerate(values)]
        manifest = {"schema": SCHEMA, "model_revision": MODEL_REVISION,
                    "records": records}
        verify_inputs(manifest, values)
        values[0]["text"] += "!"
        with self.assertRaisesRegex(ValueError, "Changed OCR"):
            verify_inputs(manifest, values)
        values[0]["text"] = "fixture 0"
        records[1]["source_group"] = records[0]["source_group"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify_inputs(manifest, values)

    def test_prepared_metadata_may_vary_but_frozen_input_cannot(self):
        frozen = verify_frozen_manifest(FROZEN_MANIFEST)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "manifest.json"
            frozen["preparation"]["pyarrow"] = "new-patched-version"
            path.write_text(json.dumps(frozen))
            verify_prepared_manifest(path)
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_frozen_manifest(path)
            # Relabeling input while keeping all row text hashes aligned
            # used to bypass the row-only validator.
            frozen["records"][0]["label"] = "form"
            path.write_text(json.dumps(frozen))
            with self.assertRaisesRegex(ValueError, "records differs"):
                verify_prepared_manifest(path)
            # The evaluation must fail before opening rows or loading models.
            with self.assertRaisesRegex(ValueError, "does not match"):
                evaluate(d, path, Path(d) / "absent.json", Path(d) / "out.json")

    def test_prepared_comparison_checks_source_and_ocr_settings(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "manifest.json"
            for section, key, value in [
                ("vmmu", "sha256", "unverified"),
                ("preparation", "psm", 3),
                ("preparation", "language_pack_sha256", "changed"),
            ]:
                frozen = verify_frozen_manifest(FROZEN_MANIFEST)
                frozen[section][key] = value
                path.write_text(json.dumps(frozen))
                with self.assertRaisesRegex(ValueError, "differ"):
                    verify_prepared_manifest(path)

    def test_source_preflight_checks_all_frozen_inputs(self):
        frozen = verify_frozen_manifest(FROZEN_MANIFEST)
        records = {r["sample_id"]: r for r in frozen["records"]}
        hashes = {
            "vmmu.parquet": frozen["vmmu"]["sha256"],
            "vie.traineddata": frozen["preparation"]["language_pack_sha256"],
            **{filename: records[f"official-{family}"]["source_pdf_sha256"]
               for family, filename, *_ in FORMS},
        }
        expected_files = set(hashes)
        original_file_sha = file_sha
        cache = ROOT / "unused-cache"
        def fake_file_sha(path):
            path = Path(path)
            if path == FROZEN_MANIFEST:
                return original_file_sha(path)
            self.assertEqual(path.parent, cache)
            return hashes[path.name]
        with patch("external_route_eval.file_sha", side_effect=fake_file_sha) as checked:
            verify_source_files(cache)
            self.assertEqual({Path(c.args[0]).name for c in checked.call_args_list
                              if Path(c.args[0]).parent == cache}, expected_files)
        for filename in expected_files:
            with self.subTest(filename=filename):
                original = hashes[filename]
                hashes[filename] = "0" * 64
                try:
                    with patch("external_route_eval.file_sha", side_effect=fake_file_sha):
                        with self.assertRaisesRegex(ValueError, f"hash mismatch: {filename}"):
                            verify_source_files(cache)
                finally:
                    hashes[filename] = original

    def test_prepare_rejects_missing_or_changed_source_before_parser_import(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            manifest = cache / "manifest.json"
            rows = cache / "rows.json"
            # CI does not need PyArrow or Tesseract to exercise this path.
            # Even if PyArrow is installed, forbid an import before preflight.
            with patch.dict(sys.modules, {"pyarrow": None}):
                with self.assertRaisesRegex(ValueError, "unreadable.*vmmu.parquet"):
                    prepare(cache, manifest, rows)
                (cache / "vmmu.parquet").write_bytes(b"not the frozen source")
                with self.assertRaisesRegex(ValueError, "hash mismatch: vmmu.parquet"):
                    prepare(cache, manifest, rows)
            self.assertFalse(manifest.exists())
            self.assertFalse(rows.exists())

    def test_raw_paths_and_symlink_targets_must_stay_outside_repository(self):
        with tempfile.TemporaryDirectory() as d:
            outside = Path(d)
            inside = ROOT / "unused-raw-rows.json"
            link = outside / "redirect.json"
            link.symlink_to(inside)
            for target in (inside, link):
                with self.subTest(target=target), patch("external_route_eval.verify_source_files") as preflight:
                    with self.assertRaisesRegex(ValueError, "raw OCR rows outside"):
                        prepare(outside, outside / "manifest.json", target)
                    preflight.assert_not_called()
                with self.assertRaisesRegex(ValueError, "raw OCR rows outside"):
                    evaluate(outside, FROZEN_MANIFEST, target, outside / "scores.json")
            with self.assertRaisesRegex(ValueError, "source cache outside"):
                prepare(ROOT, outside / "manifest.json", outside / "rows.json")
            with self.assertRaisesRegex(ValueError, "replication output outside"):
                evaluate(outside, FROZEN_MANIFEST, outside / "rows.json",
                         ROOT / "results/external-pilot/metrics.json")
            self.assertFalse(inside.exists())

    def test_scores_include_abstention_and_undefined_accuracy(self):
        p = {"label": "form", "suggested_label": "form", "accepted": False,
             "failed_gates": ["mixed"]}
        s = score([p])
        self.assertEqual(s["forced_correct"], 1)
        self.assertEqual(s["coverage"], 0)
        self.assertIsNone(s["accepted_accuracy"])
        self.assertEqual(s["failed_gate_counts"], {"mixed": 1})
        q = dict(p, accepted=True, suggested_label="exam")
        s = score([p, q])
        self.assertEqual(s["accepted_wrong"], 1)
        self.assertEqual(s["correct_of_all"], 0)

    def test_gate_diagnosis_agrees_with_decision(self):
        p = {"confidence": .9, "margin": .8, "mixed_probability": .95,
             "ood_probability": .05, "segment_disagreement": .8,
             "accepted": False}
        t = {"confidence": .45, "margin": 0, "mixed_max": .85, "ood_max": .2,
             "segment_max": .75}
        self.assertEqual(failed_gates(p,t), ["mixed","segment"])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            failed_gates(dict(p,accepted=True), t)

    def test_published_evidence_is_aggregate_and_consistent(self):
        manifest_path = ROOT / "results/external-pilot/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        metrics = json.loads((manifest_path.parent / "metrics.json").read_text())
        self.assertEqual(metrics["manifest_sha256"], file_sha(manifest_path))
        self.assertEqual(len(manifest["records"]), metrics["n"])
        self.assertEqual(metrics["n"], len(DOMAINS)*PER_DOMAIN + len(FORMS))
        self.assertEqual(metrics["exact_train_overlap"], 0)
        self.assertEqual(metrics["exact_calibration_overlap"], 0)
        self.assertEqual(len({r["source_group"] for r in manifest["records"]}), 54)
        for r in manifest["records"]:
            self.assertTrue({"text", "image", "ground_truth", "answer", "bytes"}.isdisjoint(r))
        for version, model in metrics["models"].items():
            parity = json.loads((ROOT / f"route-{version}-portable/parity.json").read_text())
            self.assertEqual(model["artifact_hashes"], parity["files"])
            for s in model["strata"].values():
                self.assertEqual(s["n"], s["accepted"]+s["review_required"])
                self.assertEqual(s["accepted"], s["accepted_correct"]+s["accepted_wrong"])
                self.assertLessEqual(s["forced_correct"], s["n"])
            self.assertEqual(model["strata"]["official_blank_form_page"]["accepted"], 0)
        self.assertEqual(sum(metrics["paired_acceptance_transitions"]["exam_question_crop"].values()), 50)

if __name__ == "__main__":
    unittest.main()
