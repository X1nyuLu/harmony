import contextlib
import io
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import lmdb
import numpy as np
import pytest
import torch

from scripts.evaluation.spectral_window import (
    GRID, METADATA_FILES, build, evaluate_arrays, evaluation_input, restrict_record, sha256, window_mask,
)


def record():
    return {"schema_version": "harmospec-v3.0", "record_id": "test:1", "modality": "ir",
            "canonical_smiles": "CCO", "sample_phase": "liquid",
            "harmonic_spectrum": np.linspace(0.1, 1, 1024, dtype=np.float32),
            "experimental_spectrum": np.linspace(0.2, 1, 1024, dtype=np.float32),
            "valid_mask": np.ones(1024, dtype=bool)}


def test_native_grid_and_no_source_mutation():
    selected = window_mask(400, 2000)
    assert selected.sum() == 455
    assert GRID[selected][-1] < 2000 < GRID[~selected][0]
    original = record()
    original["valid_mask"][10:20] = False
    before = pickle.dumps(original)
    result = restrict_record(original, selected)
    assert pickle.dumps(original) == before
    assert result["record_id"] == original["record_id"]
    assert result["sample_phase"] == original["sample_phase"]
    assert result["harmonic_spectrum"].shape == (1024,)
    np.testing.assert_equal(result["harmonic_spectrum"][selected], original["harmonic_spectrum"][selected])
    assert not result["harmonic_spectrum"][~selected].any()
    assert not result["valid_mask"][10:20].any()
    assert not result["valid_mask"][~selected].any()
    assert not result["experimental_spectrum"][~result["valid_mask"]].any()


def test_empty_window_coverage_is_an_error_not_silent_exclusion():
    original = record()
    original["valid_mask"][:500] = False
    with pytest.raises(ValueError, match="insufficient measured coverage"):
        restrict_record(original, window_mask(400, 2000))


def test_training_loss_and_validation_ignore_unsupervised_pixels():
    from models.harmonet import HarmoNet
    from trainers.regression import RegressionEngine

    mask = torch.as_tensor(window_mask(400, 2000))[None]
    prediction = torch.linspace(0.1, 1, 1024)[None].clone().requires_grad_(True)
    target = prediction.detach().square()
    stub = SimpleNamespace(slope_loss_weight=0.0, seam_loss_weight=0.0)
    loss = HarmoNet._loss(stub, prediction, target, mask)
    loss.backward()
    assert not prediction.grad[~mask].any()
    assert prediction.grad[mask].abs().sum() > 0
    base, n = RegressionEngine._validation_cosine({"hidden_states": prediction.detach()},
                                                  {"exp_ir": target, "mask": mask})
    changed = prediction.detach().clone()
    changed[~mask] = 1e6
    changed_target = target.clone()
    changed_target[~mask] = 1e5
    second, nn = RegressionEngine._validation_cosine({"hidden_states": changed},
                                                     {"exp_ir": changed_target, "mask": mask})
    torch.testing.assert_close(base, second)
    assert n == nn == 1


def test_sg_cannot_mix_in_untrained_high_frequency_outputs():
    selected = window_mask(400, 2000)
    p = np.linspace(0.1, 1, 1024)[None]
    target = p ** 2
    mask = selected[None]
    first = evaluate_arrays(p, target, mask, selected)
    changed = p.copy()
    changed[:, ~selected] = 1e9
    second = evaluate_arrays(changed, target, mask, selected)
    np.testing.assert_allclose(first[0], second[0])
    for key in first[-1]:
        np.testing.assert_allclose(first[-1][key], second[-1][key])


def write_lmdb(path, rows):
    environment = lmdb.open(str(path), subdir=False, map_size=1 << 20)
    with environment.begin(write=True) as txn:
        for index, row in enumerate(rows):
            txn.put(str(index).encode(), pickle.dumps(row))
        txn.put(b"length", pickle.dumps(len(rows)))
    environment.close()


def test_build_preserves_splits_records_metadata_and_source_bytes(tmp_path):
    source = tmp_path / "harmospec-source"
    source.mkdir()
    for filename in METADATA_FILES:
        (source / filename).write_text("{}\n")
    for split in ("train", "val", "test"):
        write_lmdb(source / f"{split}.lmdb", [record()])
    hashes = {split: sha256(source / f"{split}.lmdb") for split in ("train", "val", "test")}
    args = SimpleNamespace(data_root=tmp_path, source_ds=source.name, output_ds="harmospec-window",
                           min_cm1=400, max_cm1=2000)
    with contextlib.redirect_stdout(io.StringIO()):
        build(args)
    output = tmp_path / args.output_ds
    manifest = json.loads((output / "spectral_window_manifest.json").read_text())
    assert manifest["selected_points"] == 455
    for split in hashes:
        assert hashes[split] == sha256(source / f"{split}.lmdb")
        assert manifest["splits"][split]["records"] == 1
    for filename in METADATA_FILES:
        assert (output / filename).read_bytes() == (source / filename).read_bytes()
    assert evaluation_input(output, manifest, "test") == output / "test.lmdb"
    assert evaluation_input(output, manifest, "test", source) == source / "test.lmdb"
    with pytest.raises(ValueError, match="exact original split"):
        evaluation_input(output, manifest, "test", output)
    (source / METADATA_FILES[0]).write_text('{"changed": true}')
    with pytest.raises(ValueError, match="metadata contract changed"):
        evaluation_input(output, manifest, "test", source)
    with pytest.raises(FileExistsError):
        build(args)


def test_full_spectrum_mask_is_cropped_for_scoring():
    selected = window_mask(400, 2000)
    prediction = np.linspace(0.1, 1, 1024)[None]
    target = prediction ** 2
    mask = np.ones((1, 1024), dtype=bool)
    full = evaluate_arrays(prediction, target, mask, selected)
    target[:, ~selected] = 1e9
    cropped = evaluate_arrays(prediction, target, mask & selected, selected)
    assert full[0].shape == full[2].shape == (1, 455)
    for key in full[-1]:
        np.testing.assert_allclose(full[-1][key], cropped[-1][key])
