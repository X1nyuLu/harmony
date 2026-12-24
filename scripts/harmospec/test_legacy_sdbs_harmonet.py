"""Focused checks for the split-preserving legacy SDBS fallback builder."""

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import lmdb
import numpy as np

from scripts.harmospec import build_legacy_sdbs_harmonet as builder


class LegacySdbsFallbackTest(unittest.TestCase):
    def test_force_routes_select_separate_models(self):
        direct = builder.stage_a_args("cpu", "direct")
        self.assertTrue(direct.energy_ckpt.endswith("energy.safetensors"))
        self.assertTrue(direct.force_ckpt.endswith("forces.safetensors"))
        self.assertIsNone(direct.energy_forces_ckpt)
        gradient = builder.stage_a_args("cpu", "gradient")
        self.assertIsNone(gradient.energy_ckpt)
        self.assertIn("_grad/", gradient.energy_forces_ckpt)

    def test_stage_a_protocols_match_existing_caches(self):
        for route, directory in (
            ("direct", "harmospec-v3-eqv3-fullml-direct-force-test-cache"),
            ("gradient", "harmospec-v3-eqv3-fullml-cache"),
        ):
            path = builder.ROOT / "datasets" / directory / "pipeline_signature.json"
            if not path.is_file():
                self.skipTest("Requires the original Stage-A experiment caches")
            expected = json.loads(path.read_text())
            self.assertEqual(
                builder.pipeline_signature(builder.stage_a_args("cpu", route)),
                expected,
            )

    def test_gradient_cache_requires_strict_convergence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            args = SimpleNamespace(
                gradient_source_cache=source,
                gradient_delta_cache=root / "delta",
            )
            smiles = "CCO"
            path = source / f"{builder.molecule_key(smiles)}.npz"
            payload = dict(
                canonical_smiles=smiles,
                signature="expected",
                valid=True,
                optimization_converged=True,
                ir=np.ones(1024, dtype=np.float32),
                raman=np.ones(1024, dtype=np.float32),
            )
            np.savez_compressed(path, **payload,
                                optimization_final_fmax_eV_A=0.019)
            self.assertIsNotNone(
                builder.load_gradient_harmonic(smiles, args, "expected", "hash")
            )
            np.savez_compressed(path, **payload,
                                optimization_final_fmax_eV_A=0.021)
            with self.assertRaisesRegex(ValueError, "unconverged"):
                builder.load_gradient_harmonic(smiles, args, "expected", "hash")

    def test_assemble_marks_only_recorded_gradient_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("legacy", "provenance", "direct", "delta",
                         "gradient_source", "gradient_delta", "harmospec-v3"):
                (root / name).mkdir()
            metadata = root / "harmospec-v3"
            (metadata / "metadata_schema.json").write_text(json.dumps({
                "version": "harmospec-metadata-v3",
                "categorical_fields": ["sample_phase", "preparation",
                                       "matrix_high", "matrix_low"],
                "continuous_fields": ["matrix_boundary_cm1"],
            }))
            (metadata / "metadata_vocab.json").write_text(json.dumps({
                field: {"unknown": 0, "none": 1}
                for field in ("sample_phase", "preparation",
                              "matrix_high", "matrix_low")
            }))
            (metadata / "metadata_train_stats.json").write_text("{}")
            smiles = "CCO"
            key = builder.molecule_key(smiles)
            (root / "delta" / f"{key}.failure.json").write_text(json.dumps({
                "canonical_smiles": smiles,
                "error": "RuntimeError: Optimization did not reach fmax=0.02",
            }))
            args = SimpleNamespace(
                data_root=root, output_ds="derived", legacy_root=root / "legacy",
                provenance_dir=root / "provenance", source_cache=root / "direct",
                delta_cache=root / "delta",
                gradient_source_cache=root / "gradient_source",
                gradient_delta_cache=root / "gradient_delta",
                limit_records=None,
            )
            old = {}
            provenance = {}
            metadata_values = {
                "sample_phase": "unknown", "preparation": "unknown",
                "matrix_high": "none", "matrix_low": "none",
                "matrix_boundary_cm1": None,
                "metadata_available": {}, "metadata_inferred": {},
            }
            for old_split, new_split in builder.OLD_SPLITS.items():
                (args.legacy_root / f"sdbs_{old_split}.lmdb").write_bytes(b"old")
                (args.provenance_dir / f"{old_split}.jsonl").write_text("sidecar\n")
                old[new_split] = [{
                    "filename": "1", "smiles": smiles,
                    "ir": np.ones(1024), "raman": np.ones(1024),
                }]
                condition = {
                    "selected_metadata": metadata_values,
                    "experimental_id": "source-image", "image_code": "NIDA1",
                    "image_hash": "hash", "source_condition": "unknown",
                    "old_vs_scraper_pearson": 1.0,
                }
                provenance[new_split] = [{"ir": condition, "raman": condition}]
            spectra = {
                "ir": np.ones(1024, dtype=np.float32),
                "raman": np.ones(1024, dtype=np.float32),
            }
            with patch.object(builder, "load_harmonic", return_value=None), \
                    patch.object(builder, "load_gradient_harmonic", return_value=spectra):
                builder.assemble(args, old, provenance, {smiles: 3},
                                 "direct", "direct_hash", "gradient",
                                 "gradient_hash")
            environment = lmdb.open(
                str(root / "derived" / "test.lmdb"), readonly=True,
                lock=False, subdir=False,
            )
            with environment.begin() as transaction:
                for index, modality in enumerate(("ir", "raman")):
                    record = pickle.loads(transaction.get(str(index).encode()))
                    self.assertEqual(record["modality"], modality)
                    self.assertEqual(record["eqv3_force_source"],
                                     "gradient_fallback")
                    self.assertIn("fmax=0.02", record["direct_force_failure"])
            environment.close()
            manifest = json.loads((root / "derived" / "build_manifest.json").read_text())
            self.assertEqual(manifest["force_source_molecules"],
                             {"gradient_fallback": 1})


if __name__ == "__main__":
    unittest.main()
