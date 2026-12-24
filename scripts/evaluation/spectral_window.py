"""Build/evaluate a restricted-window HarmoNet experiment without changing production code.

Keep the native 1024-point grid. Zero harmonic inputs outside the requested
window and intersect supervision masks with that window. Existing main.py
then restricts both loss and validation cosine through the normal mask path.
Evaluation crops BEFORE SG so unsupervised output pixels cannot leak across
the upper boundary. This is not a shorter/faster network architecture.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import tempfile

import lmdb
import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
GRID = np.linspace(400.0, 4000.0, 1024)
METADATA_FILES = ("metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def window_mask(low, high):
    if not np.isfinite([low, high]).all() or not 400 <= low < high <= 4000:
        raise ValueError("Require 400 <= min_cm1 < max_cm1 <= 4000")
    selected = (GRID >= low) & (GRID <= high)
    if selected.sum() < 2:
        raise ValueError("The selected window contains fewer than two native grid points")
    return selected


def restrict_record(record, selected):
    if not str(record.get("schema_version", "")).startswith("harmospec-v3."):
        raise ValueError("This experiment requires HarmoSpec-v3 records")
    valid = np.asarray(record["valid_mask"], dtype=bool).reshape(-1)
    harmonic = np.asarray(record["harmonic_spectrum"]).reshape(-1)
    target = np.asarray(record["experimental_spectrum"]).reshape(-1)
    if any(v.shape != GRID.shape for v in (valid, harmonic, target)):
        raise ValueError("Expected native 1024-point spectra/mask")
    active = valid & selected
    if active.sum() < 2:
        raise ValueError(f"Record {record.get('record_id')} has insufficient measured coverage in the window")
    if not np.isfinite(harmonic[selected]).all() or not np.isfinite(target[active]).all():
        raise ValueError("Nonfinite values in the selected input/supervised region")
    output = dict(record)
    harmonic, target = harmonic.copy(), target.copy()
    harmonic[~selected] = 0
    target[~active] = 0
    output.update(harmonic_spectrum=harmonic, experimental_spectrum=target, valid_mask=active)
    # Keep any legacy aliases consistent; the v3 loader uses the fields above.
    for key in ("ir", "raman", "exp_ir", "exp_raman"):
        if key in record and np.asarray(record[key]).size == len(GRID):
            values = np.asarray(record[key]).copy()
            values.reshape(-1)[~selected] = 0
            output[key] = values
    return output


def build(args):
    source = (args.data_root / args.source_ds).resolve()
    output = (args.data_root / args.output_ds).resolve()
    if output == source or output.exists():
        raise FileExistsError(f"Refusing to replace a dataset: {output}")
    selected = window_mask(args.min_cm1, args.max_cm1)
    required = [source / name for name in METADATA_FILES]
    required += [source / f"{split}.lmdb" for split in ("train", "val", "test")]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    manifest = {"schema": "harmospec-spectral-window-v1", "source": str(source),
                "requested_window_cm1": [args.min_cm1, args.max_cm1],
                "native_grid": [400, 4000, 1024], "selected_indices": np.flatnonzero(selected).tolist(),
                "effective_window_cm1": GRID[selected][[0, -1]].tolist(),
                "selected_points": int(selected.sum()), "resampled": False,
                "normalization": "Preserve source amplitudes inside the window; no target renormalization",
                "input_policy": "Harmonic values outside window are zero; supervision is original mask AND window",
                "output_policy": "Native 1024-D head retained; values outside window are untrained and must not be used",
                "selection_policy": "No record exclusion, deduplication or split changes; insufficient coverage is an error",
                "script_sha256": sha256(Path(__file__)), "splits": {}, "metadata": {}}
    for name in METADATA_FILES:
        shutil.copyfile(source / name, staging / name)
        manifest["metadata"][name] = sha256(source / name)
    try:
        for split in ("train", "val", "test"):
            path = source / f"{split}.lmdb"
            reader = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False)
            writer = lmdb.open(str(staging / f"{split}.lmdb"), subdir=False,
                               map_size=max(1 << 28, path.stat().st_size * 2))
            modalities, points = Counter(), []
            try:
                with reader.begin() as read_txn, writer.begin(write=True) as write_txn:
                    count = int(pickle.loads(read_txn.get(b"length")))
                    for index in tqdm(range(count), desc=f"Restrict {split}"):
                        key = str(index).encode()
                        original = pickle.loads(read_txn.get(key))
                        record = restrict_record(original, selected)
                        modalities[record["modality"]] += 1
                        points.append(int(record["valid_mask"].sum()))
                        write_txn.put(key, pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
                    write_txn.put(b"length", pickle.dumps(count))
                writer.sync()
            finally:
                writer.close()
                reader.close()
            manifest["splits"][split] = {"records": count, "modality": dict(modalities),
                                          "min_valid_points": min(points), "source_sha256": sha256(path),
                                          "output_sha256": sha256(staging / f"{split}.lmdb")}
        (staging / "spectral_window_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    except Exception:
        print(f"Incomplete build retained for inspection: {staging}")
        raise
    print(json.dumps({"output": str(output), "selected_points": manifest["selected_points"],
                      "effective_window_cm1": manifest["effective_window_cm1"],
                      "splits": manifest["splits"]}, indent=2))


def evaluate_arrays(prediction, target, mask, selected, window=14, order=3):
    from regression_eval import compute_metrics
    from utils.spectral_postprocessing import smooth_prediction
    # SG only sees the supervised frequency window, never arbitrary head outputs above it.
    prediction = smooth_prediction(prediction[:, selected], window, order)
    target, mask = target[:, selected], mask[:, selected]
    wave = GRID[selected]
    metrics = compute_metrics(prediction, target, mask.copy(), grid_min=wave[0], grid_max=wave[-1])
    return prediction, target, mask, metrics


def evaluation_input(folder, manifest, split, input_folder=None):
    """Accept the frozen restricted split or its exact original full-input split."""
    restricted_path = folder / f"{split}.lmdb"
    split_info = manifest["splits"][split]
    if sha256(restricted_path) != split_info["output_sha256"]:
        raise ValueError("Window dataset changed after build")
    if input_folder is None:
        return restricted_path
    path = input_folder / f"{split}.lmdb"
    if sha256(path) != split_info["source_sha256"]:
        raise ValueError("Full-spectrum input must be the exact original split recorded in the window manifest")
    for name, expected in manifest["metadata"].items():
        if sha256(input_folder / name) != expected:
            raise ValueError(f"Full-spectrum metadata contract changed: {name}")
    return path


def evaluate(args):
    import torch
    from torch.utils.data import DataLoader
    from regression_eval import collect_predictions, load_model, print_metrics, load_result_metadata, save_metric_tables
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu explicitly")
    torch.set_num_threads(args.threads)
    folder = (args.data_root / args.ds).resolve()
    manifest = json.loads((folder / "spectral_window_manifest.json").read_text())
    input_folder = (args.data_root / args.input_ds).resolve() if args.input_ds else None
    path = evaluation_input(folder, manifest, args.split, input_folder)
    selected = np.zeros(1024, dtype=bool)
    selected[manifest["selected_indices"]] = True
    dataset = ExpSpecDataset(str(path))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        collate_fn=metadata_collater_for_lmdb(path))
    device = torch.device(args.device)
    for checkpoint in args.ckpt:
        model = load_model(str(checkpoint), device)
        for task in args.task:
            prediction, target, mask, indices = collect_predictions(model, loader, task, device)
            if input_folder is None and mask[:, ~selected].any():
                raise ValueError("Dataset mask exposes out-of-window supervision")
            prediction, target, mask, metrics = evaluate_arrays(
                prediction, target, mask, selected, args.sg_window, args.sg_order)
            summary = print_metrics(metrics, f"{model._evaluation_label}: {task}, restricted window", prediction.shape[1])
            directory = args.output / checkpoint.parent.parent.name / checkpoint.parent.name / checkpoint.stem
            directory.mkdir(parents=True, exist_ok=True)
            signature = {"checkpoint_sha256": sha256(checkpoint), "dataset_sha256": sha256(path),
                         "task": task, "window_cm1": manifest["effective_window_cm1"],
                         "sg": [args.sg_window, args.sg_order], "sg_scope": "Crop before SG; no out-of-window pixels",
                         "normalization": manifest["normalization"]}
            if input_folder is not None:
                signature.update(input_dataset=str(input_folder),
                                 input_policy="Original full-spectrum harmonic input; metrics restricted to window",
                                 window_dataset_sha256=manifest["splits"][args.split]["output_sha256"])
            signature_path = directory / f"{task}_protocol.json"
            if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
                raise ValueError("Evaluation protocol changed; use a new --output")
            signature_path.write_text(json.dumps(signature, indent=2) + "\n")
            (directory / f"{task}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            save_metric_tables(str(args.output / "tables"), args.ds, args.split, task, str(checkpoint),
                               model._evaluation_label, metrics, load_result_metadata(str(path), indices))
            np.savez_compressed(directory / f"{task}_predictions.npz", prediction=prediction,
                                target=target, mask=mask, sample_indices=indices, wavenumber=GRID[selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    build_parser = stages.add_parser("build")
    build_parser.add_argument("--source-ds", default="harmospec-v3")
    build_parser.add_argument("--output-ds", default="harmospec-v3-below2000-v1")
    build_parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    build_parser.add_argument("--min-cm1", type=float, default=400)
    build_parser.add_argument("--max-cm1", type=float, default=2000)
    evaluation = stages.add_parser("evaluate")
    evaluation.add_argument("--ds", default="harmospec-v3-below2000-v1")
    evaluation.add_argument("--input-ds", help="Use the original full-spectrum source dataset as model input; --ds still defines the scoring window")
    evaluation.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    evaluation.add_argument("--ckpt", nargs="+", type=Path, required=True)
    evaluation.add_argument("--task", nargs="+", choices=("exp_ir", "exp_raman"), default=["exp_ir", "exp_raman"])
    evaluation.add_argument("--split", choices=("train", "val", "test"), default="test")
    evaluation.add_argument("--batch-size", type=int, default=64)
    evaluation.add_argument("--num-workers", type=int, default=0)
    evaluation.add_argument("--threads", type=int, default=1)
    evaluation.add_argument("--device", default="cuda:0")
    evaluation.add_argument("--sg-window", type=int, default=14)
    evaluation.add_argument("--sg-order", type=int, default=3)
    evaluation.add_argument("--output", type=Path, default=ROOT / "results/harmospec_below2000")
    args = parser.parse_args()
    (build if args.stage == "build" else evaluate)(args)


if __name__ == "__main__":
    main()
