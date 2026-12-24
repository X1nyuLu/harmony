#!/usr/bin/env python3
"""Build Raman-only peptide adaptation sets using frozen Full-ML HARMONY.

prepare: preserve quantum train/val identities, exclude real val/test, freeze
         model paths and training-only experimental conditions/pixel masks.
full-ml: reuse the strict SMILES builder (resumable and optionally sharded).
export: produce paired pseudo/DFT controls and the original real 27/2/15 set.
No sibling source data are modified and no training is launched.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from rdkit import Chem
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.peptide.build_stage_a import atomic_json, digest, write_lmdb
from scripts.peptide.export_vib2mol import export as export_real, export_record, read_records

VERSION = "peptide-pseudo-fullml-v1"
METADATA_FILES = ("metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json")
SCIENCE_FIELDS = ("sample_phase", "preparation", "matrix_high", "matrix_low", "laser_wavelength_nm")
DEFAULT_HARMONET = ROOT / (
    "checkpoints/peptide-raman-fullml-v1/exp_raman/"
    "harmonet_graph_crossattn_all_heavy_nodes_seam/2026-10-12-03-04-4bbfed/epoch199.pth")


def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def connectivity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"Invalid single-component SMILES: {smiles}")
    return Chem.MolToInchiKey(mol).split("-")[0]


def heldout_identities(plan):
    return {row["identity"] for row in plan if row["split"] in {"val", "test"}}


def select_rows(rows, excluded, limit=None):
    """Keep source membership; smoke limits cycle split/length strata."""
    selected, seen = [], {}
    for row in rows:
        if row["status"] != "success" or row["split"] not in {"train", "val"}:
            continue
        ident = connectivity(row["smiles"])
        if ident != row["identity"]:
            raise ValueError("Extraction identity disagrees with SMILES")
        if ident in excluded:
            continue
        if ident in seen:
            if seen[ident] != row["split"]:
                raise ValueError("Source train/val identity overlap")
            continue
        seen[ident] = row["split"]
        selected.append(row)
    if limit is None:
        return sorted(selected, key=lambda r: (r["split"], r["identity"]))
    strata = defaultdict(list)
    for row in selected:
        strata[row["split"], len(row["sequence"])].append(row)
    pools = [sorted(pool, key=lambda r: digest("624:" + r["identity"]))
             for _, pool in sorted(strata.items())]
    limited = []
    while pools and len(limited) < limit:
        remaining = []
        for pool in pools:
            if len(limited) < limit:
                limited.append(pool.pop(0))
            if pool:
                remaining.append(pool)
        pools = remaining
    if {row["split"] for row in limited} != {"train", "val"}:
        raise ValueError("Smoke limit must cover both synthetic train and val; use --limit 8")
    return limited


def unchanged_json(path, value):
    """Refuse to overwrite a frozen build with different settings."""
    if path.exists() and json.loads(path.read_text()) != value:
        raise FileExistsError(f"Build changed; choose a new --work-dir: {path}")
    atomic_json(path, value)


def prepare(args):
    report = json.loads((args.stage_a / "extraction.json").read_text())
    summary = json.loads((args.stage_a / "dataset_summary.json").read_text())
    if report["status"] != "complete" or summary.get("smoke_only"):
        raise ValueError("Complete, non-smoke Stage-A extraction required")
    plan = json.loads((args.stage_a / "split_plan.json").read_text())
    excluded = heldout_identities(plan)
    vb_overlap = []
    for record in tqdm(read_records(args.vb_train), desc="Audit pseudo-VB training holdouts"):
        ident = record.get("molecule_key") or record.get("identity")
        if not ident or len(str(ident)) != 14:
            ident = connectivity(record.get("kekule_smiles") or record["smiles"])
        if ident in excluded:
            vb_overlap.append(ident)
    vb_overlap = sorted(set(vb_overlap))
    overlap_sequences = sorted(row["sequence"] for row in plan if row["identity"] in vb_overlap)
    if vb_overlap:
        print(json.dumps(dict(warning="Existing pseudo-VB pretraining holdout overlap; new augmentation excludes these identities but cannot clean an existing checkpoint",
                              overlapping_sequences=overlap_sequences)), flush=True)
    rows = select_rows(report["results"], excluded, args.limit)
    selected = json.loads(args.checkpoints.read_text())["checkpoints"]
    for path in [*selected.values(), str(args.harmonet)]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    training = list(read_records(args.real_source / "train.lmdb"))
    conditions = {tuple(row.get(k) for k in SCIENCE_FIELDS) for row in training}
    if conditions != {("solid", "powder", "none", "none", 785.0)}:
        raise ValueError("Expected the fixed 785-nm solid/powder experimental training protocol")
    masks = np.unique(np.asarray([row["mask"] for row in training], dtype=bool), axis=0)
    if masks.ndim != 2 or masks.shape[1] != 1024 or not masks.any(axis=1).all():
        raise ValueError("Invalid train-only pixel-mask catalog")
    signature = dict(version=VERSION, stage_a=str(args.stage_a.resolve()),
                     extraction_sha256=file_hash(args.stage_a / "extraction.json"),
                     plan_sha256=file_hash(args.stage_a / "split_plan.json"),
                     real_source=str(args.real_source.resolve()),
                     real_train_sha256=file_hash(args.real_source / "train.lmdb"),
                     vb_train=str(args.vb_train.resolve()), vb_train_sha256=file_hash(args.vb_train),
                     vb_pretraining_holdout_overlap=vb_overlap,
                     vb_pretraining_overlap_sequences=overlap_sequences,
                     stage_a_checkpoints=selected,
                     checkpoint_stats={k: dict(size=Path(p).stat().st_size,
                                               mtime_ns=Path(p).stat().st_mtime_ns)
                                       for k, p in selected.items()},
                     harmonet=str(args.harmonet.resolve()), harmonet_sha256=file_hash(args.harmonet),
                     metadata={k: training[0].get(k) for k in SCIENCE_FIELDS},
                     excluded_real_holdout=sorted(excluded), limit=args.limit,
                     source_dataset=f"{args.work_dir.name}-input",
                     fullml_dataset=f"{args.work_dir.name}-fullml",
                     grid=[400, 4000, 1024], frequency_scale=.965,
                     raman_fwhm_cm1=12., raman_wavelength_nm=785., sg_window=14, sg_order=3,
                     mask_policy="deterministic identity-seeded sampling of real TRAIN masks",
                     split_policy="preserve Stage-A train/val; no synthetic test export")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    unchanged_json(args.work_dir / "build_signature.json", signature)
    unchanged_json(args.work_dir / "source_rows.json", rows)
    source = args.work_dir.parent / signature["source_dataset"]
    source.mkdir(exist_ok=True)
    for name in METADATA_FILES:
        destination = source / name
        if destination.exists() and file_hash(destination) != file_hash(args.real_source / name):
            raise FileExistsError(destination)
        shutil.copy2(args.real_source / name, destination)
    np.save(source / "grid.npy", np.linspace(400, 4000, 1024, dtype=np.float32))
    def records_for(split):
        for row in rows:
            if row["split"] != split:
                continue
            mask_index = int(digest("624:mask:" + row["identity"])[:16], 16) % len(masks)
            yield dict(smiles=row["smiles"], identity=row["identity"], sequence=row["sequence"],
                       sequence_length=len(row["sequence"]), source="peptide_quantum_trainval",
                       experimental_id="synthetic:" + row["sequence"], g16_log=row["path"],
                       modality="raman", mask=masks[mask_index], metadata_version="harmospec-metadata-v2",
                       metadata_record=signature["metadata"], **signature["metadata"],
                       ir=np.zeros(1024, dtype=np.float32), raman=np.zeros(1024, dtype=np.float32),
                       input_only=True, spectrum_source="uncomputed placeholders; NOT training spectra")
    counts = {split: write_lmdb(source / f"{split}.lmdb", records_for(split), digest(json.dumps(signature, sort_keys=True)))
              for split in ("train", "val")}
    manifest = dict(status="complete", counts=counts, source=str(source),
                    lengths={split: dict(Counter(len(row["sequence"]) for row in rows if row["split"] == split))
                             for split in ("train", "val")},
                    excluded_real_holdout_count=len(excluded), vb_holdout_overlap=len(vb_overlap),
                    vb_overlap_sequences=overlap_sequences,
                    train_mask_patterns=len(masks), smoke_only=args.limit is not None)
    atomic_json(args.work_dir / "prepare_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def frozen(args):
    signature = json.loads((args.work_dir / "build_signature.json").read_text())
    if signature["version"] != VERSION:
        raise ValueError("Unsupported build version")
    for task, path in signature["stage_a_checkpoints"].items():
        stat = Path(path).stat()
        if dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) != signature["checkpoint_stats"][task]:
            raise ValueError(f"Frozen checkpoint changed: {task}")
    return signature


def full_ml(args):
    signature = frozen(args)
    command = [sys.executable, str(ROOT / "scripts/harmospec/build_full_ml_dataset.py"),
               "--data-root", str(args.work_dir.parent.resolve()),
               "--ds", signature["source_dataset"], "--output-ds", signature["fullml_dataset"],
               "--splits", "train", "val", "--cache-only", "--batched-opt",
               "--opt-batch-size", str(args.batch_size), "--device", args.device,
               "--fmax", "0.02", "--scale", "0.965", "--raman-wavelength", "785",
               "--raman-fwhm", "12", "--ir-fwhm", "12",
               "--num-shards", str(args.num_shards), "--shard-index", str(args.shard_index)]
    for flag, task in (("energy", "energy"), ("force", "forces"), ("Hi", "Hi"),
                       ("Hij", "Hij"), ("dd", "dedipole"), ("dp", "depolar")):
        command.extend([f"--{flag}-ckpt", signature["stage_a_checkpoints"][task]])
    print(json.dumps(dict(command=command)), flush=True)
    if not args.print_only:
        subprocess.run(command, cwd=ROOT, check=True)


def normalize(values, mask):
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if mask.shape != (1024,) or not mask.any():
        raise ValueError("Invalid Raman pixel mask")
    if array.shape != (1024,) or not np.isfinite(array).all():
        raise ValueError("Invalid Raman array")
    array = np.where(mask, np.maximum(array, 0), 0)
    if array.max() <= 0:
        raise ValueError("Empty measured-range Raman")
    return array / array.max()


def render_gaussian(row):
    """Optional DFT control: reconstruct archive modes, scale only once."""
    import torch
    from utils.g16_vibration import parse_g16_frequency_log
    from pred_spectrum import get_raman_intensity, lorenz_broadening
    vibration = parse_g16_frequency_log(row["path"], frequency_scale=.965)
    frequency = torch.as_tensor(vibration["mode_frequency"])
    activity = torch.as_tensor(vibration["mode_raman_activity"])
    valid = torch.isfinite(frequency) & torch.isfinite(activity) & frequency.gt(0)
    intensity = get_raman_intensity(frequency[valid], activity[valid], init_wl=785.)
    return lorenz_broadening(frequency[valid], intensity,
                            torch.linspace(400, 4000, 1024), sigma=12.).numpy()


def export_sets(args):
    import torch
    from regression_eval import load_model
    from utils.metadata import MetadataCollater
    from utils.spectral_postprocessing import smooth_prediction
    from scripts.harmospec.predict_smiles import graph_sample
    from scripts.harmospec.build_full_ml_dataset import canonical_smiles, molecule_key, load_cached
    signature = frozen(args)
    if file_hash(signature["harmonet"]) != signature["harmonet_sha256"]:
        raise ValueError("Frozen HarmoNet checkpoint changed")
    rows = json.loads((args.work_dir / "source_rows.json").read_text())
    row_by_id = {row["identity"]: row for row in rows}
    source = args.work_dir.parent / signature["source_dataset"]
    cache_dir = args.work_dir.parent / f"{signature['fullml_dataset']}_molecule_cache"
    pipeline = json.loads((cache_dir / "pipeline_signature.json").read_text())
    if pipeline["allow_unconverged"] or pipeline["fmax_eV_A"] != .02:
        raise ValueError("Require strict converged FullML cache")
    for task, path in signature["stage_a_checkpoints"].items():
        cached = pipeline["checkpoints"][task]
        if Path(cached["path"]).resolve() != Path(path).resolve() or cached["mtime_ns"] != signature["checkpoint_stats"][task]["mtime_ns"]:
            raise ValueError(f"FullML cache used different checkpoint: {task}")
    if (pipeline["frequency_scale"], pipeline["raman_fwhm_cm1"], pipeline["raman_wavelength_nm"]) != (.965, 12., 785.):
        raise ValueError("Incompatible FullML rendering protocol")
    source_records = [(split, row) for split in ("train", "val") for row in read_records(source / f"{split}.lmdb")]
    compatible, missing = [], []
    signature_text = json.dumps(pipeline, sort_keys=True)
    for split, row in source_records:
        canonical = canonical_smiles(row)
        key = molecule_key(canonical)
        data = load_cached(cache_dir / f"{key}.npz", signature_text, canonical)
        if data is None:
            missing.append(dict(split=split, sequence=row["sequence"], key=key))
        else:
            if not bool(data["optimization_converged"]) or float(data["optimization_final_fmax_eV_A"]) > .020001:
                raise ValueError(f"Unconverged cache: {key}")
            compatible.append((split, row, key))
    if missing and not args.exclude_failed:
        raise RuntimeError(f"{len(missing)} missing FullML caches: finish/resume all shards, or explicitly --exclude-failed (no zero fallback)")
    export_signature = dict(build=signature, fullml=pipeline, missing=missing, dft_control=args.dft_control)
    stamp = digest(json.dumps(export_signature, sort_keys=True))
    export_root = args.work_dir / "export"
    export_root.mkdir(exist_ok=True)
    unchanged_json(export_root / "export_signature.json", export_signature)
    predicted_dir = args.work_dir / ("predictions-" + stamp[:12])
    predicted_dir.mkdir(exist_ok=True)
    collater = MetadataCollater(source)
    model = None
    def infer_batch(batch_rows):
        nonlocal model
        if model is None:
            model = load_model(signature["harmonet"], torch.device(args.device))
        samples = []
        for _, row, key in batch_rows:
            cached = load_cached(cache_dir / f"{key}.npz", signature_text, canonical_smiles(row))
            samples.append(graph_sample(canonical_smiles(row), cached, 1, signature["metadata"], collater))
        with torch.inference_mode():
            raw = model(collater(samples).to(args.device), return_loss=False)["hidden_states"].cpu().numpy()
        smoothed = smooth_prediction(raw, 14, 3)
        for index, (_, row, key) in enumerate(batch_rows):
            payload = dict(pseudo=normalize(smoothed[index], row["mask"]))
            if args.dft_control:
                payload["dft"] = normalize(render_gaussian(row_by_id[row["identity"]]), row["mask"])
            temporary = predicted_dir / f"{key}.incomplete.npz"
            np.savez_compressed(temporary, **payload)
            temporary.replace(predicted_dir / f"{key}.npz")
    pending = [entry for entry in compatible if not (predicted_dir / f"{entry[2]}.npz").is_file()]
    for offset in tqdm(range(0, len(pending), args.batch_size), desc="HarmoNet pseudo Raman"):
        infer_batch(pending[offset:offset + args.batch_size])
    counts = {}
    for kind in (["pseudo", "dft"] if args.dft_control else ["pseudo"]):
        name = f"peptide-{kind}-raman-v1"
        directory = export_root / name
        def native_records(split):
            for source_split, row, key in compatible:
                if source_split != split:
                    continue
                with np.load(predicted_dir / f"{key}.npz", allow_pickle=False) as arrays:
                    spectrum = arrays[kind].copy()
                data = export_record(dict(row, exp_raman=spectrum), "eval" if split == "val" else split)
                data.update(spectrum_source="HARMONY pseudo-experimental" if kind == "pseudo" else "Gaussian DFT harmonic",
                            source_log=row_by_id[row["identity"]]["path"],
                            pseudo_harmonet=signature["harmonet"] if kind == "pseudo" else None,
                            fullml_molecule_key=key, sg_window=14 if kind == "pseudo" else 0, sg_order=3,
                            raman_wavelength_nm=785., frequency_scale=.965)
                yield data
        counts[kind] = {native: write_lmdb(directory / f"{name}_{native}.lmdb", native_records(split), stamp)
                        for split, native in (("train", "train"), ("val", "eval"))}
        if not all(counts[kind].values()):
            raise RuntimeError("Empty synthetic train or validation cohort")
        atomic_json(directory / "manifest.json", dict(status="complete", counts=counts[kind],
                    use_formula=False, input_modalities=["raman"], label="kekule_smiles",
                    sequence_is_provenance=True, synthetic_validation=True, no_test_set=True,
                    build_signature=stamp, length_balancing="not applied; stratify during training",
                    missing_fullml_excluded=len(missing), smoke_only=signature["limit"] is not None))
    real_name = "peptide-real-raman-v1"
    export_real(Path(signature["real_source"]), export_root / real_name, real_name)
    real_manifest = json.loads((export_root / real_name / "manifest.json").read_text())
    plan = json.loads((Path(signature["real_source"]) / "split_plan.json").read_text())
    atomic_json(export_root / "strict_real_test_cohort.json", dict(
        policy="exclude existing pseudo-VB training overlap from strict evaluation; keep original test LMDB intact",
        excluded_sequences=signature["vb_pretraining_overlap_sequences"],
        sequences=[row["sequence"] for row in plan if row["split"] == "test"
                   and row["identity"] not in signature["vb_pretraining_holdout_overlap"]]))
    manifest = dict(status="complete", counts=counts, real_counts=real_manifest["counts"],
                    missing_fullml=missing, holdout_overlap=0, source_membership_preserved=True,
                    vb_pretraining_holdout_overlap=signature["vb_pretraining_holdout_overlap"],
                    vb_pretraining_overlap_sequences=signature["vb_pretraining_overlap_sequences"],
                    smoke_only=signature["limit"] is not None, export_root=str(export_root.resolve()),
                    fullml_uses_dft_geometry=False, generator_sg=[14, 3], wavelength_nm=785,
                    paired_control=bool(args.dft_control), native_formula_condition=False,
                    caveats=["Synthetic validation is not real experimental evaluation.",
                             "New augmentation holdout overlap is zero; existing pretrained checkpoint overlap is separately reported, not erased.",
                             "Predicted imaginary modes retained as diagnostics, not certified minima.",
                             "Masks sampled only from real training records; native Vib2Mol consumes zeroed pixels, not masks.",
                             "Training pool is dominated by tetrapeptides; use length-balanced sampling."])
    atomic_json(export_root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "full-ml", "export"), required=True)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "datasets/peptide-augmentation-v1")
    parser.add_argument("--stage-a", type=Path, default=ROOT / "datasets/peptide-stage-a-v1")
    parser.add_argument("--real-source", type=Path, default=ROOT / "datasets/peptide-raman-stage-a-v1")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "datasets/peptide-stage-a-v1/selected_checkpoints.json")
    parser.add_argument("--harmonet", type=Path, default=DEFAULT_HARMONET)
    parser.add_argument("--vb-train", type=Path, default=ROOT.parent / "vib2mol-v1/datasets/vibench/vbmols_pseudo_both/vbmols_pseudo_both_train.lmdb")
    parser.add_argument("--limit", type=int, help="Prepare-only stratified smoke/pilot limit; omitted means all eligible molecules")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--print-only", action="store_true", help="Print FullML command without executing")
    parser.add_argument("--dft-control", action="store_true", help="Also reconstruct paired Gaussian harmonic Raman")
    parser.add_argument("--exclude-failed", action="store_true", help="Explicitly drop missing FullML molecules from BOTH paired arms; never fill zeros")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Invalid batch/shard parameters")
    if args.limit is not None and args.limit < 2:
        parser.error("limit must cover train and validation")
    if args.stage != "prepare" and args.limit is not None:
        parser.error("limit is frozen during prepare; use a different work directory for another cohort")
    if args.print_only and args.stage != "full-ml":
        parser.error("print-only applies only to full-ml")
    {"prepare": prepare, "full-ml": full_ml, "export": export_sets}[args.stage](args)


if __name__ == "__main__":
    main()
