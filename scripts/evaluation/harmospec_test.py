#!/usr/bin/env python3
"""Run HARMONY Stage B on the fixed HarmoSpec test split, offline."""
import argparse
import csv
import json
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.maintenance.verify_models import TEST_PINNED, forward_files, split_files, verify
from scripts.evaluation.check_harmospec_scores import check_scores

SPLIT = json.loads(TEST_PINNED.read_text())
DS = SPLIT["dataset"]
COUNT = SPLIT["records"]


def verify_inputs(model_dir=None):
    """Only inference needs the Stage B weight. Export uses the source files alone."""
    weights, metadata = forward_files()
    verify(ROOT, metadata + split_files())
    if model_dir is not None:
        harmonet = [item for item in weights if item["path"] == "checkpoints/harmonet.safetensors"]
        if len(harmonet) != 1:
            raise ValueError("Expected one HarmoNet checkpoint in the forward manifest")
        verify(model_dir, harmonet)


def materialize(parent):
    """Build a local LMDB in native page format from JSON and numeric arrays."""
    import lmdb
    import numpy as np
    data_dir = ROOT / "test"
    folder = parent / "datasets" / DS
    folder.mkdir(parents=True, exist_ok=False)
    for name in ["metadata_schema.json", "metadata_train_stats.json", "metadata_vocab.json"]:
        shutil.copyfile(ROOT / "metadata" / name, folder / name)
    with np.load(data_dir / "spectra.npz", allow_pickle=False) as z:
        arrays = {key: z[key] for key in ("harmonic_spectrum", "experimental_spectrum", "valid_mask")}
    for k, a in arrays.items():
        if a.shape != (COUNT, 1024) or a.dtype != ("bool" if k == "valid_mask" else "float32"):
            raise ValueError(f"Unexpected array {k}")
    if not np.isfinite(arrays["experimental_spectrum"][arrays["valid_mask"]]).all():
        raise ValueError("Nonfinite measurement in a valid region")
    if not np.isfinite(arrays["harmonic_spectrum"]).all():
        raise ValueError("Invalid harmonic input")
    rows = []
    with (data_dir / "records.jsonl").open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            item = json.loads(line)
            r = item["record"]
            if item["index"] != i or not r["full_ml_valid"] or not r["eqv3_optimization_converged"]:
                raise ValueError(f"Invalid record {i}")
            for k in ("baseline_strength", "laser_wavelength_nm", "matrix_boundary_cm1"):
                if r[k] is None:
                    r[k] = float("nan")
            rows.append(r)
    if len(rows) != COUNT:
        raise ValueError(f"Unexpected record count {len(rows)}")
    path = folder / "test.lmdb"
    with lmdb.open(str(path), subdir=False, map_size=256 * 1024 ** 2,
                   meminit=True, lock=False) as env, env.begin(write=True) as tx:
        tx.put(b"length", pickle.dumps(COUNT))
        for i, row in enumerate(rows):
            record = dict(row, **{k: a[i] for k, a in arrays.items()})
            tx.put(str(i).encode(), pickle.dumps(record, protocol=4))
    return path, rows


def evaluate(path, rows, dest, model_dir):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from regression_eval import (ExpSpecDataset, collect_predictions, compute_metrics,
                                 load_model, metadata_collater_for_lmdb, smooth_prediction)
    torch.manual_seed(624)
    device = torch.device("cpu")
    model = load_model(str(model_dir / "checkpoints/harmonet.safetensors"), device)
    data = ExpSpecDataset(str(path))
    loader = DataLoader(data, batch_size=64, num_workers=0, shuffle=False,
                        collate_fn=metadata_collater_for_lmdb(str(path)))
    fields = ["sample_index", "task", "canonical_smiles", "sample_phase",
              "preparation", "matrix_high", "matrix_low", "cosine"]
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for task in ["exp_ir", "exp_raman"]:
            raw, target, mask, ids = collect_predictions(model, loader, task, device)
            if not np.isfinite(raw).all():
                raise ValueError(f"Nonfinite model output for {task}")
            expected = [i for i, row in enumerate(rows) if "exp_" + row["modality"] == task]
            if ids.tolist() != expected:
                raise ValueError(f"Record order mismatch for {task}")
            pred = smooth_prediction(raw, 14, 3)
            scores = compute_metrics(pred, target, mask)["cosine"]
            with (dest / f"harmonet_{task}_per_sample.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for index, score in zip(ids, scores, strict=True):
                    writer.writerow(dict(sample_index=int(index), task=task, cosine=float(score),
                                         **{key: rows[index][key] for key in fields[2:-1]}))
    finally:
        if data.env is not None:
            data.env.close()
            data.env = None
    summary = check_scores(dest)
    summary["dataset"] = DS
    summary["torch"] = str(torch.__version__)
    summary["device"] = str(device)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for task, result in summary["tasks"].items():
        print(f"{task}   n={result['records']}   mean cosine={result['mean_cosine']:.9f}")
    print(f"PASS   {summary['records']} spectra, {summary['molecules']} molecules, "
          f"{summary['condition_groups']} condition groups. Results in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(
        os.environ.get("HARMONY_MODEL_DIR", ROOT.parent / "harmony-hf")))
    parser.add_argument("--output", type=Path, default=Path("results/harmospec-test"),
                        help="New results directory (existing results are preserved)")
    parser.add_argument("--export-lmdb", type=Path, metavar="DIRECTORY",
                        help="Build datasets/<name>/test.lmdb under DIRECTORY and exit")
    args = parser.parse_args()
    directory = None if args.export_lmdb else args.model_dir.expanduser().resolve()
    try:
        verify_inputs(directory)
    except ValueError as exc:
        parser.error(str(exc))
    if args.export_lmdb:
        path, _ = materialize(args.export_lmdb.expanduser().resolve())
        print(f"Exported {path}")
        return
    if args.output.exists():
        parser.error("Output already exists. Use --output with a new directory.")
    with tempfile.TemporaryDirectory(prefix="harmospec-test-") as temp:
        path, rows = materialize(Path(temp))
        evaluate(path, rows, args.output, directory)


if __name__ == "__main__":
    main()
