"""CPU-only contract tests for legacy SDBS metadata and reranking."""

import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import lmdb
import pickle

from scripts.harmospec.match_legacy_sdbs_metadata import match_one
from scripts.harmospec.match_legacy_sdbs_image_provenance import (
    image_code, image_match, metadata_for_condition,
)
from vib2mol_harmony.legacy_sdbs_rerank import (
    full_inchikey, legacy_cursor_indices, legacy_rerank_candidates,
    merge, merge_candidate_rows, prepare_rows, summarize,
    validate_harmony_comparison,
)
from vib2mol_harmony.utils import sha256
from vib2mol_harmony.rerank import HarmonyForward


def candidate(identifier, spectrum, preparation):
    return {
        "experimental_id": identifier,
        "source": "sdbs",
        "modality": "ir",
        "source_record_id": "908",
        "canonical_smiles": "CCO",
        "experimental_spectrum": spectrum,
        "valid_mask": np.ones(1024, dtype=bool),
        "sample_phase": "unknown",
        "preparation": preparation,
        "matrix_high": "none",
        "matrix_low": "none",
        "matrix_boundary_cm1": np.nan,
    }


class LegacySdbsRerankTest(unittest.TestCase):
    def test_clean_comparison_accepts_legacy_missing_flag_but_not_missing_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_file = root / "candidates.jsonl"
            candidates = [{"index": 0, "filename": "908", "predictions": ["CCO"]}]
            candidate_file.write_text(json.dumps(candidates[0])+"\n")
            candidate_manifest = {"records": 1, "full_cohort": True,
                                  "legacy_test_sha256": "test", "input_modality": "both"}
            manifest = {"candidate_file_sha256": sha256(candidate_file),
                        "records": 1, "original_test_records": 1}
            summary = {"records": 1, "original_test_records": 1,
                       "complete_record_fraction": 1.0,
                       "all_with_missing_score_fallback": {
                           "records": 1, "harmony_reranked_top1": 1.0}}
            detail = {"index": 0, "filename": "908", "scores": [.9],
                      "complete_coverage": True, "harmony_correct": True}
            summary_path = root / "summary.json"

            def write_results():
                (root / "manifest.json").write_text(json.dumps(manifest))
                summary_path.write_text(json.dumps(summary))
                (root / "per_record.jsonl").write_text(json.dumps(detail)+"\n")

            def validate():
                return validate_harmony_comparison(
                    summary_path, candidate_file, candidate_manifest, candidates)

            write_results()
            self.assertEqual(validate(), 1.0)
            summary["full_cohort"] = True
            write_results()
            self.assertEqual(validate(), 1.0)
            summary["full_cohort"] = False
            write_results()
            with self.assertRaisesRegex(ValueError, "partial cohort"):
                validate()
            del summary["full_cohort"]
            summary["original_test_records"] = 2
            write_results()
            with self.assertRaisesRegex(ValueError, "legacy clean provenance"):
                validate()
            summary["original_test_records"] = 1
            detail["scores"] = [None]
            write_results()
            with self.assertRaisesRegex(ValueError, "incomplete or misaligned"):
                validate()
            detail["scores"] = [.9]
            detail["filename"] = "wrong"
            write_results()
            with self.assertRaisesRegex(ValueError, "incomplete or misaligned"):
                validate()
            detail["filename"] = "908"
            summary["all_with_missing_score_fallback"]["harmony_reranked_top1"] = 0.0
            write_results()
            with self.assertRaisesRegex(ValueError, "per-record accuracy"):
                validate()
            summary["all_with_missing_score_fallback"]["harmony_reranked_top1"] = 1.0
            manifest["candidate_file_sha256"] = "wrong"
            write_results()
            with self.assertRaisesRegex(ValueError, "different candidate pool"):
                validate()

    def test_merge_interleaves_and_deduplicates_full_identity(self):
        shared = {
            "index": 0, "source_index": 0, "filename": "908",
            "target_smiles": "CCO", "target_inchikey": full_inchikey("CCO"),
            "formula": "C2H6O",
        }
        first = [{
            **shared, "predictions": ["COC", "CCO"],
            "prediction_inchikeys": [full_inchikey("COC"), full_inchikey("CCO")],
        }]
        second = [{
            **shared, "predictions": ["CCO", "C(O)C", "COC"],
            "prediction_inchikeys": [
                full_inchikey("CCO"), full_inchikey("C(O)C"), full_inchikey("COC"),
            ],
        }]
        merged = merge_candidate_rows(first, second)
        self.assertEqual(merged[0]["predictions"], ["COC", "CCO"])
        self.assertEqual(
            merged[0]["prediction_provenance"][1],
            [{"source": 1, "rank": 1}, {"source": 0, "rank": 2},
             {"source": 1, "rank": 2}],
        )
        self.assertEqual(len(merge_candidate_rows(first, second, 1)[0]["predictions"]), 1)
        with self.assertRaisesRegex(ValueError, "Candidate cohorts differ"):
            merge_candidate_rows(first, [{**second[0], "filename": "909"}])

    def test_merge_creates_rerankable_manifest_without_matching_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = [root / "first", root / "second"]
            for index, source in enumerate(sources):
                source.mkdir()
                row = {
                    "index": 0, "source_index": 0, "filename": "908",
                    "target_smiles": "CCO", "target_inchikey": full_inchikey("CCO"),
                    "formula": "C2H6O", "predictions": ["COC", "CCO"][index:index + 1],
                    "prediction_inchikeys": [
                        full_inchikey(["COC", "CCO"][index])
                    ],
                }
                (source / "candidates.jsonl").write_text(json.dumps(row) + "\n")
                (source / "manifest.json").write_text(json.dumps({
                    "records": 1, "record_order": (
                        "legacy LMDB cursor order (lexicographic numeric string keys)"
                    ),
                    "identity_policy": "full InChIKey, matching legacy infer_lm.py",
                    "formula_policy": "legacy generation and formula reject sampling",
                    "legacy_test": "sdbs_test.lmdb", "legacy_test_sha256": "same",
                    "input_modality": "ir",
                    "full_cohort": True, "limit": None,
                }))
            output = root / "merged"
            merge(SimpleNamespace(
                candidates_dir=sources, max_candidates=None, output_dir=output,
            ))
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["input_modality"], "ir")
            self.assertEqual(manifest["candidate_summary"]["oracle_all"], 1.0)
            self.assertEqual(manifest["candidate_summary"]["oracle_at_k"]["3"], 1.0)
            self.assertNotIn("legacy_metrics", manifest)
            with self.assertRaises(FileExistsError):
                merge(SimpleNamespace(
                    candidates_dir=sources, max_candidates=None,
                    output_dir=output,
                ))
            second_manifest = sources[1] / "manifest.json"
            mismatched = json.loads(second_manifest.read_text())
            mismatched["input_modality"] = "raman"
            second_manifest.write_text(json.dumps(mismatched))
            with self.assertRaisesRegex(ValueError, "different input modalities"):
                merge(SimpleNamespace(
                    candidates_dir=sources, max_candidates=None,
                    output_dir=root / "mismatched",
                ))

    def test_legacy_cursor_uses_string_key_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.lmdb"
            environment = lmdb.open(str(path), subdir=False, map_size=1 << 20)
            with environment.begin(write=True) as transaction:
                for index in range(12):
                    transaction.put(str(index).encode(), pickle.dumps(index))
                transaction.put(b"length", pickle.dumps(12))
            environment.close()
            self.assertEqual(
                legacy_cursor_indices(path)[:4], [0, 1, 10, 11]
            )

    def test_harmonic_cache_marks_gradient_rescue(self):
        with tempfile.TemporaryDirectory() as directory:
            forward = HarmonyForward.__new__(HarmonyForward)
            forward.cache_dir = Path(directory)
            forward.args = object()
            forward.worker_args = object()
            forward.optimizer = object()
            forward.calculator = object()
            forward.gradient_fallback = True
            forward.failed_theory = {}
            forward.force_sources = {}
            forward.direct_failures = {}
            forward._gradient_route = lambda: (
                object(), object(), object(), object()
            )
            forward.predictor = lambda _numbers, _positions: {
                "ir_spectrum": np.ones(1024, dtype=np.float32),
                "raman_spectrum": np.ones(1024, dtype=np.float32),
            }
            optimized = SimpleNamespace(positions=np.zeros((2, 3)))
            with patch(
                "scripts.harmospec.build_full_ml_dataset."
                "optimize_single_molecule_strict",
                side_effect=[RuntimeError("direct did not converge"),
                             ({"numbers": [6, 8]}, optimized, {})],
            ) as optimize:
                first = forward.harmonic("CO")
                second = forward.harmonic("CO")
            self.assertEqual(optimize.call_count, 2)
            self.assertEqual(forward.force_sources["CO"], "gradient_fallback")
            self.assertIn("direct did not converge", forward.direct_failures["CO"])
            np.testing.assert_array_equal(first["ir"], second["ir"])

    def test_candidate_pool_repeats_legacy_final_deduplication(self):
        canonical = {"C(C)O": "CCO", "CCO": "CCO", "CC": "CC"}
        self.assertEqual(
            legacy_rerank_candidates(
                ["C(C)O", "CCO", "CC"], canonical.__getitem__, 5
            ),
            ["CCO", "CC"],
        )

    def test_exact_image_code_selects_condition(self):
        source = [{"images": {
            "IR : KBr disc_NIDA1": [{
                "src": "https://example.org/img?FileName=NIDA1",
                "img_hash": "kbr",
            }],
            "IR : CCl4 solution_NIDA2": [{
                "src": "https://example.org/img?FileName=NIDA2",
                "img_hash": "ccl4",
            }],
        }}]
        self.assertEqual(image_code("https://example.org/img?FileName=NIDA2"), "NIDA2")
        key, image = image_match(source, "ir", "NIDA2")
        self.assertIn("CCl4", key)
        self.assertEqual(image["img_hash"], "ccl4")
        metadata = metadata_for_condition("ir", "CCl4 solution")
        self.assertEqual(metadata["preparation"], "solution_cell")
        self.assertEqual(metadata["matrix_high"], "ccl4")

    def test_ambiguous_metadata_requires_both_thresholds(self):
        first = np.zeros(1024, dtype=np.float32)
        first[100] = 1
        second = np.zeros(1024, dtype=np.float32)
        second[101] = 1
        old = {"filename": "908", "smiles": "CCO", "ir": first}
        refresh = {"harmospec_refresh": {
            "ir": {
                "status": "ambiguous_kept",
                "candidate_ids": ["first", "second"],
            }
        }}
        lookup = {
            "first": candidate("first", first, "film"),
            "second": candidate("second", second, "solution_cell"),
        }
        result = match_one(old, refresh, "ir", lookup, 0.95, 0.05)
        self.assertEqual(result["match_status"], "spectrum_inferred")
        self.assertEqual(result["selected_metadata"]["preparation"], "film")

        lookup["second"]["experimental_spectrum"] = first.copy()
        tied = match_one(old, refresh, "ir", lookup, 0.95, 0.05)
        self.assertEqual(tied["match_status"], "ambiguous")
        self.assertIsNone(tied["selected_metadata"])

    def test_unknown_metadata_keeps_legacy_spectra(self):
        old = [{
            "filename": "908", "ir": np.ones(1024), "raman": np.zeros(1024),
        }]
        sidecar = [{
            "index": 0,
            "filename": "908",
            "ir": {"match_status": "ambiguous", "selected_metadata": None},
            "raman": {
                "match_status": "source_unique",
                "selected_metadata": {"sample_phase": "solid"},
            },
        }]
        rows, _ = prepare_rows(old, sidecar, "source_unique")
        self.assertEqual(rows[0]["metadata"]["ir"], {})
        self.assertEqual(rows[0]["metadata"]["raman"]["sample_phase"], "solid")
        self.assertEqual(rows[0]["spectrum"].shape, (2, 1024))
        self.assertEqual(rows[0]["spectrum"][0, 0], 0)
        self.assertEqual(rows[0]["spectrum"][1, 0], 1)

    def test_full_inchikey_summary(self):
        old = [{"filename": "1", "kekule_smiles": "CCO"}]
        candidates = [{
            "index": 0,
            "filename": "1",
            "target_inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
            "predictions": ["CC", "CCO"],
            "prediction_inchikeys": [
                "OTMSDBZUPAUEDD-UHFFFAOYSA-N",
                "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
            ],
        }]
        details, summary = summarize(old, candidates, [[0.1, 0.9]])
        self.assertFalse(details[0]["base_correct"])
        self.assertTrue(details[0]["harmony_correct"])
        self.assertEqual(summary["all_with_missing_score_fallback"]["harmony_only_correct"], 1)


if __name__ == "__main__":
    unittest.main()
