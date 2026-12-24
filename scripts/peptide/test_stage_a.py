"""Small deterministic tests for the peptide pipeline; no GPU or HPC files."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.peptide.build_stage_a import index_logs, write_lmdb
from scripts.peptide.export_vib2mol import export_record
from scripts.peptide.workflow import best_monitor_checkpoint, run, stage_a_settings
from utils.g16_stage_a import BOHR_ANGSTROM, HARTREE_EV, optimization_frames, parse_stage_a_log


def geometry(x=0):
    return f""" Input orientation:
 ---------------------------------
 Center Atomic Atomic Coordinates
 Number Number Type X Y Z
 ---------------------------------
 1 1 0 {x} 0.0 0.0
 ---------------------------------
"""


def forces(x):
    return f""" Forces (Hartrees/Bohr)
 Number Number X Y Z
 ---------------------------------
 1 1 {x} 0.0 0.0
 ---------------------------------
"""


class StageATests(unittest.TestCase):
    def test_stage_a_keeps_qme14s_schedule_with_smaller_peptide_batch(self):
        settings = stage_a_settings()
        self.assertEqual(int(settings["epoch"]), 200)
        self.assertEqual(int(settings["batch_size"]), 16)
        self.assertEqual(float(settings["lr"]), 5e-4)
        self.assertEqual(settings["lr_sched"], "cosine")
        self.assertEqual(float(settings["min_lr"]), 1e-5)
        self.assertEqual(float(settings["warmup_lr"]), 1e-5)
        self.assertEqual(int(settings["warmup_epochs"]), 0)

    def test_repeated_geometry_keeps_last_force_table(self):
        text = "# nosymm\n" + geometry() + "SCF Done: E(RB3LYP) = -1.0 A.U.\n" + forces(.1)
        text += geometry() + "SCF Done: E(RB3LYP) = -1.1 A.U.\n" + forces(.2)
        frames, note = optimization_frames(text)
        self.assertIsNone(note)
        self.assertEqual(len(frames), 1)
        self.assertAlmostEqual(frames[0]["force"][0, 0], .2 * HARTREE_EV / BOHR_ANGSTROM)
        self.assertAlmostEqual(frames[0]["energy_total_eV"], -1.1 * HARTREE_EV)

    def test_new_geometry_does_not_reuse_previous_scf(self):
        text = "# nosymm\n" + geometry() + "SCF Done: E(RB3LYP) = -1 A.U.\n" + forces(.1)
        text += geometry(1) + forces(.2)
        frames, _ = optimization_frames(text)
        self.assertEqual(len(frames), 1)

    def test_uncertified_axes_skip_trajectory(self):
        frames, note = optimization_frames(geometry() + forces(.1))
        self.assertFalse(frames)
        self.assertIn("not certified", note)

    def test_archive_units_force_sign_and_polar_symmetry(self):
        fields = ["1\\1\\x\\Freq\\RB3LYP\\basis", "# freq", "title", "0,1", "props", "hess", "1,2,3"]
        props = dict(HF=np.array([-2.]), NImag=np.array([0.]),
                     DipoleDeriv=np.arange(9.), PolarDeriv=np.arange(18.))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.log"
            path.write_text("Normal termination of Gaussian")
            with patch("utils.g16_stage_a._last_archive", return_value=fields), \
                 patch("utils.g16_stage_a._parse_geometry", return_value=(np.array([1]), np.zeros((1, 3)))), \
                 patch("utils.g16_stage_a._parse_properties", return_value=props), \
                 patch("utils.g16_stage_a._unpack_lower_triangle", return_value=np.eye(3)):
                final = parse_stage_a_log(path)["final"]
        np.testing.assert_allclose(final["force"], -np.array([[1, 2, 3]]) * HARTREE_EV / BOHR_ANGSTROM)
        np.testing.assert_allclose(final["hessian"], np.eye(3) * HARTREE_EV / BOHR_ANGSTROM**2)
        np.testing.assert_allclose(final["dedipole"], np.arange(9.).reshape(1, 3, 3) * 4.8032)
        np.testing.assert_allclose(final["depolar"], final["depolar"].swapaxes(-1, -2))
        self.assertAlmostEqual(final["depolar"][0, 0, 2, 0], 3 * 1.8897)

    def test_index_all_conformers_follow_test_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("G-G.log", "G-pY.log", "A-G.log"):
                (root / name).touch()
            from scripts.peptide.build_stage_a import sequence_identity
            _, identity = sequence_identity("GG")
            rows = [dict(sequence="GG", identity=identity, split="test", g16_log=str(root / "G-G.log"))]
            items, rejected = index_logs(SimpleNamespace(log_root=root, limit=None, seed=624), rows)
            self.assertEqual([item["split"] for item in items if item["sequence"] == "GG"], ["test"])
            self.assertEqual(len(rejected), 1)

    def test_lmdb_resume_and_changed_build_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.lmdb"
            self.assertEqual(write_lmdb(path, [{"a": 1}], "same"), 1)
            self.assertEqual(write_lmdb(path, [], "same"), 1)
            with self.assertRaises(FileExistsError):
                write_lmdb(path, [], "changed")

    def test_missing_raman_pixels_zero_and_no_ir(self):
        record = dict(exp_raman=np.ones(1024), mask=np.arange(1024) < 800,
                      smiles="NCC(=O)O", sequence="G", metadata_record={}, experimental_id="g")
        result = export_record(record, "train")
        self.assertNotIn("ir", result)
        self.assertTrue((result["raman"][800:] == 0).all())
        self.assertEqual(result["raman"].shape, (1024,))

    def test_best_selection_never_uses_latest_or_final(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "2026-run"
            directory.mkdir()
            for name in ("epoch2.pth", "epoch10.pth", "latest.pth", "final_epoch100.pth"):
                (directory / name).touch()
            self.assertEqual(best_monitor_checkpoint(Path(temp)).name, "epoch10.pth")

    def test_launcher_stringifies_numeric_arguments(self):
        with patch("scripts.peptide.workflow.subprocess.run") as execute:
            run(["python", "main.py", "--epoch", 100], Path("/tmp"), False)
            self.assertEqual(execute.call_args.args[0][-1], "100")


if __name__ == "__main__":
    unittest.main()
