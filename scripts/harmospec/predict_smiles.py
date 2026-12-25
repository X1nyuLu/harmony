#!/usr/bin/env python3
"""Predict experimental IR and Raman spectra directly from a SMILES string.

The production path is entirely learned and uses the same strict geometry
policy as the FullML dataset builder::

    SMILES -> ETKDG (CoordGen rescue) -> MMFF/UFF
           -> EqV3 FIRE -> LBFGS -> alternate-conformer rescue
           -> EqV3 Hi/Hij/dedipole/depolar -> harmonic spectra
           -> HarmoNet -> experimental IR and Raman spectra

Missing measurement conditions are encoded as unknown. Use --common-metadata
with a separate training LMDB to enumerate frequent conditions instead.
Each condition is predicted and saved independently.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import lmdb
os.environ.setdefault("MPLCONFIGDIR", "/tmp/harmony-matplotlib")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harmony_mcp.configuration import harmonet_paths  # noqa: E402
from physical_validation.harmony_calculator import HarmonyCalculator  # noqa: E402
from utils.spectral_postprocessing import smooth_prediction, validate_sg, DEFAULT_SG_WINDOW, DEFAULT_SG_ORDER
from regression_eval import load_model as load_harmonet  # noqa: E402
from scripts.conformers.batched_fire import (  # noqa: E402
    BatchedFIREOptimizer,
    EqV3BatchEvaluator,
)
from scripts.conformers.generate import SpectrumPredictor  # noqa: E402
from scripts.harmospec.build_full_ml_dataset import (  # noqa: E402
    conformer_args,
    normalize_spectrum,
    optimize_single_molecule_strict,
    make_relaxation_calculator,
    make_batch_evaluator,
)
from utils.functions import smile2graph  # noqa: E402
from utils.metadata import MetadataCollater  # noqa: E402


GRID = np.linspace(400.0, 4000.0, 1024, dtype=np.float32)
MODALITY_NAMES = {0: "ir", 1: "raman"}
MAIN_METADATA_FIELDS = (
    "sample_phase",
    "preparation",
    "matrix_high",
    "matrix_low",
    "matrix_boundary_cm1",
)

MODEL_DIR = Path(os.environ.get("HARMONY_MODEL_DIR", PROJECT_ROOT.parent / "harmony-hf")).expanduser().resolve()
DEFAULT_CHECKPOINTS = {
    name: MODEL_DIR / "checkpoints" / f"{name}.safetensors"
    for name in ("energy", "forces", "Hi", "Hij", "dedipole", "depolar", "harmonet")
}


# Optional historical fallback, outside the seven-model direct-force release.
DEFAULT_CHECKPOINTS["energy_forces"] = Path(
    "checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/"
    "2026-07-29-09-36-799055/epoch197.pth"
)


def resolve_force_checkpoints(args):
    """Default to independent direct E/F; explicit joint checkpoints remain supported."""
    dual = bool(args.energy_ckpt or args.force_ckpt)
    if dual and (args.energy_forces_ckpt or not (args.energy_ckpt and args.force_ckpt)):
        raise ValueError("Use a joint checkpoint OR independent energy and force checkpoints")
    if not dual and not args.energy_forces_ckpt:
        args.energy_ckpt = str(DEFAULT_CHECKPOINTS["energy"])
        args.force_ckpt = str(DEFAULT_CHECKPOINTS["forces"])
    return bool(args.force_ckpt)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--molecule-id")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/smiles_predictions"))
    parser.add_argument("--device", default="cuda:0")

    parser.add_argument(
        "--energy-forces-ckpt",
        default=None)
    parser.add_argument("--energy-ckpt")
    parser.add_argument("--force-ckpt")
    parser.add_argument("--Hi-ckpt", default=str(DEFAULT_CHECKPOINTS["Hi"]))
    parser.add_argument("--Hij-ckpt", default=str(DEFAULT_CHECKPOINTS["Hij"]))
    parser.add_argument(
        "--dedipole-ckpt", dest="dd_ckpt",
        default=str(DEFAULT_CHECKPOINTS["dedipole"]))
    parser.add_argument(
        "--depolar-ckpt", dest="dp_ckpt",
        default=str(DEFAULT_CHECKPOINTS["depolar"]))
    harmonet_ckpt, metadata_dir = harmonet_paths(
        PROJECT_ROOT, DEFAULT_CHECKPOINTS["harmonet"], PROJECT_ROOT / "metadata")
    parser.add_argument("--harmonet-ckpt", type=Path, default=harmonet_ckpt)

    parser.add_argument(
        "--metadata-dataset-dir", type=Path,
        default=metadata_dir,
        help="Directory with HarmoNet encoding JSON files and, for --common-metadata, train.lmdb")
    conditions = parser.add_mutually_exclusive_group()
    conditions.add_argument("--common-metadata", action="store_true",
                            help="Select frequent conditions from train.lmdb")
    conditions.add_argument(
        "--metadata-json",
        help=("JSON string or JSON file. A flat object applies to both "
              "modalities; {'ir': [{...}, {...}], 'raman': [{...}]} "
              "sets one or more conditions separately."))
    parser.add_argument(
        "--top-metadata", type=int, default=3,
        help="Maximum common metadata combinations per modality when unspecified")
    parser.add_argument(
        "--min-metadata-count", type=int, default=10,
        help="Ignore rare default combinations below this train-set count")
    parser.add_argument(
        "--list-metadata", action="store_true",
        help="Print selected metadata combinations and exit before loading models")

    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument("--max-opt-conformers", type=int, default=1)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--ff-energy-window", type=float, default=15.0)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument(
        "--force-coordgen", action="store_true",
        help=("Skip ETKDG and use the deterministic CoordGen-jitter force-"
              "field rescue; intended only for known ETKDG pathologies"))
    parser.add_argument("--fire-fmax", type=float, default=0.05)
    parser.add_argument("--fire-steps", type=int, default=100)
    parser.add_argument("--fmax", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batched-fire-steps", type=int, default=200)
    parser.add_argument("--allow-unconverged", action="store_true")
    parser.add_argument("--soft-mode-rounds", type=int, default=0)
    parser.add_argument("--soft-imag-threshold", type=float, default=50.0)
    parser.add_argument("--soft-mode-amplitude", type=float, default=0.10)
    parser.add_argument("--stage-a-cutoff", type=float, default=5.0)

    parser.add_argument("--scale", type=float, default=0.965)
    parser.add_argument("--ir-fwhm", type=float, default=20.0)
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument("--temperature", type=float, default=298.0)
    parser.add_argument("--raman-wavelength", type=float, default=532.0)
    parser.add_argument(
        "--sg-window", type=int, default=DEFAULT_SG_WINDOW,
        help="Savitzky-Golay window applied to final HarmoNet predictions")
    parser.add_argument(
        "--sg-order", type=int, default=DEFAULT_SG_ORDER,
        help="Savitzky-Golay polynomial order")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    if not args.common_metadata and args.metadata_json is None:
        args.metadata_json = "{}"
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.top_metadata < 1 or args.min_metadata_count < 1:
        raise ValueError("Metadata count options must be positive")
    if min(args.num_conformers, args.max_opt_conformers) < 1:
        raise ValueError("Conformer counts must be positive")
    validate_sg(args.sg_window, args.sg_order)
    molecule = Chem.MolFromSmiles(args.smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {args.smiles!r}")
    required_metadata = (
        "metadata_schema.json", "metadata_vocab.json",
        "metadata_train_stats.json")
    if not args.metadata_json:
        required_metadata += ("train.lmdb",)
    for name in required_metadata:
        path = args.metadata_dataset_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Check --metadata-dataset-dir.")
    if args.list_metadata:
        return
    dual = resolve_force_checkpoints(args)
    checkpoints = {
        **({"energy": args.energy_ckpt, "forces": args.force_ckpt} if dual else
           {"energy-forces": args.energy_forces_ckpt}),
        "Hi": args.Hi_ckpt,
        "Hij": args.Hij_ckpt,
        "dedipole": args.dd_ckpt,
        "depolar": args.dp_ckpt,
        "HarmoNet": args.harmonet_ckpt,
    }
    for name, value in checkpoints.items():
        if not value or not Path(value).is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint: {value}")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu")


def canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:100] or hashlib.sha1(value.encode()).hexdigest()[:12]


def _boundary(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 3) if math.isfinite(value) else None


def _record_modality(record: dict) -> int | None:
    if "exp_ir" in record:
        return 0
    if "exp_raman" in record:
        return 1
    value = record.get("modality")
    if value in (0, 1):
        return int(value)
    if value in {"ir", "exp_ir"}:
        return 0
    if value in {"raman", "exp_raman"}:
        return 1
    return None


def common_metadata(dataset_dir: Path, top_k: int, min_count: int) -> dict:
    """Return modality-specific, train-only metadata combinations."""
    counters = {0: Counter(), 1: Counter()}
    path = dataset_dir / "train.lmdb"
    env = lmdb.open(
        str(path), subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False)
    try:
        with env.begin() as transaction:
            length = int(pickle.loads(transaction.get(b"length")))
            for index in range(length):
                raw = transaction.get(str(index).encode("ascii"))
                if raw is None:
                    raise KeyError(f"Missing train LMDB record {index}")
                record = pickle.loads(raw)
                modality = _record_modality(record)
                if modality is None:
                    continue
                combination = (
                    str(record.get("sample_phase") or "unknown").lower(),
                    str(record.get("preparation") or "unknown").lower(),
                    str(record.get("matrix_high") or "unknown").lower(),
                    str(record.get("matrix_low") or "unknown").lower(),
                    _boundary(record.get("matrix_boundary_cm1")),
                )
                counters[modality][combination] += 1
    finally:
        env.close()

    result = {}
    for modality, counter in counters.items():
        population = sum(counter.values())
        selected = [
            (combination, count)
            for combination, count in counter.most_common()
            if count >= min_count
        ][:top_k]
        if not selected:
            raise RuntimeError(
                f"No common {MODALITY_NAMES[modality]} metadata combinations")
        result[modality] = [
            {
                "values": dict(zip(MAIN_METADATA_FIELDS, combination)),
                "count": count,
                "train_fraction": count / population,
                "source": f"{dataset_dir.name}_train_frequency",
            }
            for combination, count in selected
        ]
    return result


def _read_json(value: str) -> dict:
    stripped = value.lstrip()
    if stripped.startswith("{"):
        text = value
    else:
        path = Path(value)
        text = path.read_text() if path.is_file() else value
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError("--metadata-json must decode to an object")
    return payload


def explicit_metadata(value: str, collater: MetadataCollater) -> dict:
    payload = _read_json(value)
    if {"ir", "raman"} & payload.keys() and payload.keys() - {"ir", "raman"}:
        raise ValueError("Supply either shared conditions or per-modality conditions")
    per_modality = (
        {0: payload.get("ir", {}), 1: payload.get("raman", {})}
        if "ir" in payload or "raman" in payload
        else {0: payload, 1: payload})
    result = {}
    for modality, supplied in per_modality.items():
        conditions = supplied if isinstance(supplied, list) else [supplied]
        if not conditions:
            raise ValueError(
                f"{MODALITY_NAMES[modality]} metadata list cannot be empty")
        encoded = []
        for values in conditions:
            if not isinstance(values, dict):
                raise TypeError(
                    f"Each {MODALITY_NAMES[modality]} metadata condition "
                    "must be an object")
            unknown = sorted(set(values) - set(MAIN_METADATA_FIELDS))
            if unknown:
                raise KeyError(f"Unsupported metadata field(s): {unknown}")
            normalized = {
                name: values.get(
                    name, None if name.endswith("_cm1") else "unknown")
                for name in MAIN_METADATA_FIELDS
            }
            boundary = normalized["matrix_boundary_cm1"]
            if boundary is not None and (
                isinstance(boundary, bool) or not isinstance(boundary, (int, float))
                or not 400 <= boundary <= 4000
            ):
                raise ValueError("matrix_boundary_cm1 must be null or a number in 400–4000")
            normalized["matrix_boundary_cm1"] = _boundary(boundary)
            for field in MAIN_METADATA_FIELDS[:-1]:
                normalized[field] = str(
                    normalized[field] or "unknown").lower()
                if normalized[field] not in collater.vocab[field]:
                    raise ValueError(
                        f"Unknown {field}={normalized[field]!r}; expected "
                        f"one of {sorted(collater.vocab[field])}")
            encoded.append({
                "values": normalized, "count": None, "source": "user",
            })
        result[modality] = encoded
    return result


def metadata_record(values: dict, collater: MetadataCollater) -> dict:
    payload = {
        field: "unknown" for field in collater.categorical_fields}
    payload.update({field: None for field in collater.continuous_fields})
    payload.update(values)
    availability = {}
    for field in collater.categorical_fields:
        availability[field] = payload[field] not in (None, "", "unknown")
    for field in collater.continuous_fields:
        availability[field] = _boundary(payload[field]) is not None
    payload.update({
        "processing_flags": {},
        "metadata_availability": availability,
        "metadata_inferred": {
            field: False
            for field in collater.categorical_fields + collater.continuous_fields
        },
    })
    return payload


def theory_prediction(args: argparse.Namespace, canonical: str, runtime=None):
    """Run one-molecule FullML optimization and harmonic prediction."""
    device = torch.device(args.device)
    worker_args = conformer_args(args)
    if runtime is None:
        runtime = {}
    if "stage_a" not in runtime:
        calculator = make_relaxation_calculator(args, device)
        predictor = SpectrumPredictor(worker_args, device)
        evaluator = make_batch_evaluator(calculator, args, device)
        runtime["stage_a"] = calculator, predictor, evaluator
    calculator, predictor, evaluator = runtime["stage_a"]
    # Equiformer samples auxiliary edge frames. Seed after model construction
    # so the first and subsequent calls of a resident worker use the same frames.
    torch.manual_seed(args.seed)
    # Only model resources are shared; optimizer/conformer state is per molecule.
    if hasattr(calculator, "reset"):
        calculator.reset()
    optimizer = BatchedFIREOptimizer(
        evaluator=evaluator, device=device, fmax=args.fmax,
        max_steps=args.batched_fire_steps)

    prepared, candidate, optimization_trace = (
        optimize_single_molecule_strict(
            canonical, worker_args, optimizer, calculator, args))
    prediction = predictor(prepared["numbers"], candidate.positions)
    if "raman_spectrum" not in prediction:
        raise RuntimeError("The depolar checkpoint produced no Raman spectrum")
    theory = {
        "ir": normalize_spectrum(prediction["ir_spectrum"]),
        "raman": normalize_spectrum(prediction["raman_spectrum"]),
    }
    optimization = {
        "method": "batched_fire_deferred_lbfgs",
        "fire_steps": int(candidate.fire_steps),
        "lbfgs_steps": int(candidate.n_steps),
        "used_lbfgs_fallback": bool(
            optimization_trace["lbfgs_fallback_attempted"]),
        "converged": bool(candidate.converged),
        "final_fmax_eV_A": float(candidate.final_fmax),
        "energy_eV": float(candidate.energy),
        "force_field": prepared["force_field"],
        **optimization_trace,
    }
    diagnostics = {
        key: (value.item() if isinstance(value, np.generic) else value)
        for key, value in prediction["diagnostics"].items()
        if np.isscalar(value)
    }
    geometry = {
        "atomic_numbers": np.asarray(prepared["numbers"], dtype=np.int16),
        "coordinates": np.asarray(candidate.positions, dtype=np.float32),
    }
    return theory, geometry, optimization, diagnostics


def graph_sample(
        canonical: str, theory: dict, modality: int, values: dict,
        collater: MetadataCollater) -> Data:
    node, edge_index, edge = smile2graph(canonical)
    return Data(
        x=node,
        edge_index=edge_index,
        edge_attr=edge,
        graph_atomic_numbers=node[:, :54].argmax(dim=-1).long() + 1,
        ir=torch.as_tensor(theory["ir"], dtype=torch.float32).reshape(1, -1),
        raman=torch.as_tensor(
            theory["raman"], dtype=torch.float32).reshape(1, -1),
        modality=torch.tensor(modality, dtype=torch.long),
        metadata_record=metadata_record(values, collater),
    )


def stage_b_prediction(
        model, canonical: str, theory: dict, combinations: dict,
        collater: MetadataCollater, device: torch.device,
        sg_window: int, sg_order: int) -> dict:
    output = {}
    with torch.inference_mode():
        for modality in (0, 1):
            samples = [
                graph_sample(canonical, theory, modality, item["values"], collater)
                for item in combinations[modality]
            ]
            batch = collater(samples).to(device)
            raw = model(batch, return_loss=False)["hidden_states"]
            raw = raw.detach().cpu().numpy().astype(np.float32)
            filtered = smooth_prediction(raw, sg_window, sg_order)
            filtered = np.maximum(filtered, 0.0).astype(np.float32)
            normalized = np.stack([
                normalize_spectrum(row) for row in filtered])
            output[MODALITY_NAMES[modality]] = {
                "raw": raw,
                "normalized": normalized,
            }
    return output


def write_xyz(path: Path, geometry: dict, comment: str) -> None:
    periodic = Chem.GetPeriodicTable()
    numbers = geometry["atomic_numbers"]
    positions = geometry["coordinates"]
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{len(numbers)}\n{comment}\n")
        for number, (x, y, z) in zip(numbers, positions):
            handle.write(
                f"{periodic.GetElementSymbol(int(number)):2s} "
                f"{x:15.8f} {y:15.8f} {z:15.8f}\n")


def write_csv(path: Path, theory: dict, predictions: dict) -> None:
    fields = ["wavenumber_cm1", "theory_ir", "theory_raman"]
    fields += [
        f"predicted_ir_condition_{index + 1}"
        for index in range(len(predictions["ir"]["normalized"]))]
    fields += [
        f"predicted_raman_condition_{index + 1}"
        for index in range(len(predictions["raman"]["normalized"]))]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, frequency in enumerate(GRID):
            row = {
                "wavenumber_cm1": float(frequency),
                "theory_ir": float(theory["ir"][index]),
                "theory_raman": float(theory["raman"][index]),
            }
            for condition, values in enumerate(
                    predictions["ir"]["normalized"]):
                row[f"predicted_ir_condition_{condition + 1}"] = float(values[index])
            for condition, values in enumerate(
                    predictions["raman"]["normalized"]):
                row[f"predicted_raman_condition_{condition + 1}"] = float(values[index])
            writer.writerow(row)


def _condition_title(modality: str, condition: dict) -> str:
    values = condition["values"]
    high, low = values["matrix_high"], values["matrix_low"]
    matrix = high if high == low else f"{high}/{low}"
    boundary = values.get("matrix_boundary_cm1")
    matrix_text = f"matrix={matrix}"
    if boundary is not None:
        matrix_text += f" @ {boundary:g} cm$^{{-1}}$"
    context = (
        f"{modality.upper()} | phase={values['sample_phase']} | "
        f"preparation={values['preparation']} | {matrix_text}")
    if condition.get("count") is not None:
        context += (
            f" | train n={condition['count']} "
            f"({100 * condition['train_fraction']:.1f}%)")
    return context


def plot_prediction(
        path: Path, theory: dict, predictions: dict,
        combinations: dict) -> None:
    rows = [
        (modality, index, condition)
        for modality_id in (0, 1)
        for modality in (MODALITY_NAMES[modality_id],)
        for index, condition in enumerate(combinations[modality_id])
    ]
    figure, axes = plt.subplots(
        len(rows), 1, figsize=(13, max(3.0 * len(rows), 6.0)),
        sharex=True, squeeze=False)
    axes = axes[:, 0]
    colors = {"ir": "#D62728", "raman": "#8C2D91"}
    for axis, (modality, index, condition) in zip(axes, rows):
        axis.plot(
            GRID, theory[modality], color="#1976D2", lw=1.4,
            ls=(0, (5, 3)), alpha=0.9, label="EqV3 harmonic")
        axis.plot(
            GRID, predictions[modality]["normalized"][index],
            color=colors[modality], lw=2.1, label="HarmoNet prediction")
        axis.set_ylabel("Normalized intensity")
        axis.set_title(_condition_title(modality, condition), loc="left")
        axis.set_ylim(bottom=0)
        axis.legend(frameon=False, loc="upper right", ncol=2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel(r"Wavenumber (cm$^{-1}$)")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def main(argv=None, runtime=None) -> None:
    args = parse_args(argv)
    if runtime is None:
        runtime = {}
    validate_args(args)
    canonical = canonical_smiles(args.smiles)
    collater = MetadataCollater(args.metadata_dataset_dir)
    combinations = (
        explicit_metadata(args.metadata_json, collater)
        if args.metadata_json else common_metadata(
            args.metadata_dataset_dir, args.top_metadata,
            args.min_metadata_count))
    print("Metadata conditions:")
    print(json.dumps({
        MODALITY_NAMES[key]: value for key, value in combinations.items()
    }, indent=2))
    if args.list_metadata:
        return

    theory, geometry, optimization, diagnostics = theory_prediction(
        args, canonical, runtime)
    device = torch.device(args.device)
    if "stage_b" not in runtime:
        runtime["stage_b"] = load_harmonet(args.harmonet_ckpt, device).eval()
    model = runtime["stage_b"]
    predictions = stage_b_prediction(
        model, canonical, theory, combinations, collater, device,
        args.sg_window, args.sg_order)

    molecule_id = safe_id(
        args.molecule_id or hashlib.sha1(canonical.encode()).hexdigest()[:12])
    output_dir = args.output_dir / molecule_id
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "spectra.npz",
        wavenumber_cm1=GRID,
        theory_ir=theory["ir"], theory_raman=theory["raman"],
        predicted_ir=predictions["ir"]["normalized"],
        predicted_raman=predictions["raman"]["normalized"],
        predicted_ir_raw=predictions["ir"]["raw"],
        predicted_raman_raw=predictions["raman"]["raw"],
        atomic_numbers=geometry["atomic_numbers"],
        optimized_coordinates=geometry["coordinates"],
    )
    write_csv(output_dir / "spectra.csv", theory, predictions)
    write_xyz(output_dir / "optimized.xyz", geometry, canonical)
    report = {
        "input_smiles": args.smiles,
        "canonical_smiles": canonical,
        "molecule_id": molecule_id,
        "grid": {"min_cm1": 400.0, "max_cm1": 4000.0, "points": 1024},
        "metadata_conditions": {
            MODALITY_NAMES[key]: value for key, value in combinations.items()},
        "optimization": optimization,
        "hessian_diagnostics": diagnostics,
        "configuration": {
            "seed": args.seed,
            "force_protocol": "independent-direct" if args.force_ckpt else "energy-gradient",
            "energy_checkpoint": args.energy_ckpt,
            "force_checkpoint": args.force_ckpt,
            "energy_forces_checkpoint": args.energy_forces_ckpt,
            "frequency_scale": args.scale,
            "stage_a_cutoff_A": args.stage_a_cutoff,
            "ir_fwhm_cm1": args.ir_fwhm,
            "raman_fwhm_cm1": args.raman_fwhm,
            "raman_wavelength_nm": args.raman_wavelength,
            "output_savgol_window": args.sg_window,
            "output_savgol_order": args.sg_order,
            "harmonet_checkpoint": str(args.harmonet_ckpt),
        },
        "outputs": {
            "spectra_npz": "spectra.npz",
            "spectra_csv": "spectra.csv",
            "optimized_xyz": "optimized.xyz",
            "figure_png": None if args.no_plot else "spectra.png",
        },
    }
    (output_dir / "report.json").write_text(
        json.dumps(json_ready(report), indent=2) + "\n")
    if not args.no_plot:
        plot_prediction(
            output_dir / "spectra.png", theory, predictions, combinations)
    print(f"Wrote prediction bundle: {output_dir}")


if __name__ == "__main__":
    main()
