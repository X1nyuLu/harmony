#!/usr/bin/env python3
"""Evaluate active HarmoNet, SpecGNN, external, and harmonic baselines."""

import argparse
import json
import os
import pickle

import lmdb
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from models import build_model
from utils.dataloader import ExpSpecDataset
from utils.metadata import metadata_collater_for_lmdb
from utils.spectral_postprocessing import smooth_prediction, validate_sg, DEFAULT_SG_WINDOW, DEFAULT_SG_ORDER


DFT_KEY = {"exp_ir": "ir", "exp_raman": "raman"}
HARMONET_VARIANTS = {
    1: ("harmonet_theory", "HarmoNet Theory"),
    2: ("harmonet_phase", "HarmoNet + Phase"),
    3: ("harmonet_phase_preparation", "HarmoNet + Phase/Preparation"),
    4: (
        "harmonet_phase_preparation_matrix",
        "HarmoNet + Phase/Preparation/Matrix",
    ),
    8: ("harmonet_graph", "HarmoNet + Global Graph Residual"),
    10: (
        "harmonet_graph_crossattn_tokens4",
        "HarmoNet + Four-Token Graph Cross-Attention",
    ),
    17: ("harmonet_graph_crossattn_tokens1", "HarmoNet + One Graph Token"),
    18: ("harmonet_graph_crossattn_tokens2", "HarmoNet + Two Graph Tokens"),
    20: ("harmonet_graph_crossattn_tokens8", "HarmoNet + Eight Graph Tokens"),
    21: (
        "harmonet_graph_crossattn_tokens16",
        "HarmoNet + Sixteen Graph Tokens",
    ),
    22: (
        "harmonet_graph_crossattn_all_nodes",
        "HarmoNet + All Atom Nodes",
    ),
    23: (
        "harmonet_graph_crossattn_all_heavy_nodes",
        "HarmoNet + All Heavy-Atom Nodes",
    ),
    24: (
        "harmonet_graph_crossattn_all_heavy_nodes_no_metadata",
        "HarmoNet Harmonic + Graph (No Metadata)",
    ),
    25: (
        "harmonet_graph_crossattn_all_heavy_nodes_topology",
        "HarmoNet + RWSE/SPD Global Graph Attention",
    ),
    26: (
        "harmonet_graph_crossattn_all_heavy_nodes_rich_features",
        "HarmoNet + Fused SpecGNN/MolSpectra Atom Features",
    ),
    27: (
        "harmonet_graph_crossattn_all_heavy_nodes_gine6",
        "HarmoNet + Six-Layer GINE",
    ),
    28: (
        "harmonet_graph_crossattn_all_heavy_nodes_topology_rich_gine6",
        "HarmoNet + Topology/Rich Features/Six-Layer GINE",
    ),
    29: (
        "harmonet_graph_crossattn_all_heavy_nodes_no_theory",
        "HarmoNet Graph + Metadata (No Harmonic Theory)",
    ),
    30: (
        "harmonet_graph_crossattn_all_heavy_nodes_no_theory_no_metadata",
        "HarmoNet Graph Only (Matched Architecture)",
    ),
    31: (
        "harmonet_graph_crossattn_all_heavy_nodes_seam",
        "HarmoNet + Patch-Seam Difference Loss",
    ),
    32: (
        "harmonet_graph_crossattn_all_heavy_nodes_slope",
        "HarmoNet + Full-Spectrum First-Difference Loss",
    ),
    33: (
        "harmonet_graph_crossattn_all_heavy_nodes_no_metadata_seam",
        "HarmoNet + Patch-Seam Difference Loss (No Metadata)",
    ),
}

RESULT_METADATA_FIELDS = (
    "source", "metadata_source", "source_record_id", "file_id",
    "record_id", "experimental_id", "canonical_smiles", "smiles",
    "theory_id",
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1", "measurement_mode", "instrument_architecture",
    "coupled_technique", "collection", "signal_origin",
    "sampling_interval_high_cm1", "sampling_interval_low_cm1",
    "sampling_boundary_cm1", "apodization_type",
    "physical_state_canonical", "preparation_canonical", "matrix_canonical",
    "instrument_family", "spectrometer", "resolution_bin", "resolution_cm1",
    "processing_origin", "laser_bin", "laser_wavelength_nm", "phase",
    "condition", "ai_read_pass", "signal_pass", "score",
    "dft_wasserstein_cm1", "grid_coverage", "peak_count", "qc_flags",
)


def _checkpoint_state(path, device):
    from utils.checkpoints import load_weights
    state = load_weights(path, device, task="exp_ir-exp_raman")
    return {key.removeprefix("module."): value for key, value in state.items()}


def load_model(ckpt_path, device):
    """Reconstruct an active Stage-B model directly from checkpoint buffers."""
    state = _checkpoint_state(ckpt_path, device)
    if "spec2spec_version" in state:
        if int(state['spec2spec_version']) != 1:
            raise RuntimeError('Unsupported Spec2Spec checkpoint version')
        base_channels, context_dim = map(int, state['spec2spec_config'].tolist())
        model = build_model('spec2spec', base_channels=base_channels, context_dim=context_dim)
        model.load_state_dict(state)
        model._evaluation_label = 'Spec2Spec (HarmoSpec adaptation)'
    elif "pasgen_joint_version" in state:
        if int(state["pasgen_joint_version"].item()) != 1:
            raise RuntimeError("Unsupported joint PASGeN checkpoint version")
        (output_size, node_dim, bond_dim, embedding_dim, state_dim,
         window_size) = (
            int(value) for value in state["pasgen_config"].tolist())
        model = build_model(
            "pasgen_ir_raman", output_size=output_size, node_dim=node_dim,
            bond_dim=bond_dim, embedding_dim=embedding_dim,
            state_dim=state_dim, window_size=window_size)
        model.load_state_dict(state)
        model._evaluation_label = "PASGeN IR/Raman"
    elif "pasgen_ir_version" in state:
        if int(state["pasgen_ir_version"].item()) != 1:
            raise RuntimeError("Unsupported PASGeN-IR checkpoint version")
        (output_size, node_dim, bond_dim, embedding_dim, state_dim,
         window_size) = (
            int(value) for value in state["pasgen_config"].tolist())
        model = build_model(
            "pasgen_ir", output_size=output_size, node_dim=node_dim,
            bond_dim=bond_dim, embedding_dim=embedding_dim,
            state_dim=state_dim, window_size=window_size)
        model.load_state_dict(state)
        model._evaluation_label = "PASGeN-IR"
    elif "chemprop_joint_version" in state:
        if int(state["chemprop_joint_version"].item()) != 1:
            raise RuntimeError("Unsupported joint Chemprop-IR checkpoint version")
        (output_size, atom_dim, bond_dim, hidden_size, depth,
         ffn_hidden_size, ffn_num_layers) = (
            int(value) for value in state["chemprop_ir_config"].tolist())
        model = build_model(
            "chemprop_ir_raman", output_size=output_size,
            atom_dim=atom_dim, bond_dim=bond_dim, hidden_size=hidden_size,
            depth=depth, ffn_hidden_size=ffn_hidden_size,
            ffn_num_layers=ffn_num_layers)
        model.load_state_dict(state)
        model._evaluation_label = "Chemprop-IR IR/Raman"
    elif "chemprop_ir_version" in state:
        if int(state["chemprop_ir_version"].item()) != 1:
            raise RuntimeError("Unsupported Chemprop-IR checkpoint version")
        (output_size, atom_dim, bond_dim, hidden_size, depth,
         ffn_hidden_size, ffn_num_layers) = (
            int(value) for value in state["chemprop_ir_config"].tolist())
        model = build_model(
            "chemprop_ir", output_size=output_size,
            atom_dim=atom_dim, bond_dim=bond_dim, hidden_size=hidden_size,
            depth=depth, ffn_hidden_size=ffn_hidden_size,
            ffn_num_layers=ffn_num_layers)
        model.load_state_dict(state)
        model._evaluation_label = "Chemprop-IR"
    elif "molspectra_joint_version" in state:
        if int(state["molspectra_joint_version"].item()) != 1:
            raise RuntimeError("Unsupported joint MolSpectra checkpoint version")
        d_model, num_layers, num_heads, ff_width, output_size = (
            int(value) for value in state["molspectra_config"].tolist())
        model = build_model(
            "molspectra_ir_raman", output_size=output_size, d_model=d_model,
            num_layers=num_layers, num_heads=num_heads, ff_width=ff_width)
        model.load_state_dict(state)
        model._evaluation_label = "MolSpectra IR/Raman"
    elif "graphormer_joint_version" in state:
        if int(state["graphormer_joint_version"].item()) != 1:
            raise RuntimeError("Unsupported joint Graphormer checkpoint version")
        config = [
            int(value) for value in state["graphormer_ir_config"].tolist()]
        (d_model, num_layers, num_heads, ffn_dim, mlp_layers,
         output_size, max_hops) = config
        model = build_model(
            "graphormer_ir_raman", output_size=output_size, d_model=d_model,
            num_layers=num_layers, num_heads=num_heads, ffn_dim=ffn_dim,
            mlp_layers=mlp_layers, max_hops=max_hops)
        model.load_state_dict(state)
        model._evaluation_label = "Graphormer-IR IR/Raman"
    elif "molspectra_ir_version" in state:
        if int(state["molspectra_ir_version"].item()) != 3:
            raise RuntimeError("Unsupported MolSpectra-IR checkpoint version")
        d_model, num_layers, num_heads, ff_width, output_size = (
            int(value) for value in state["molspectra_config"].tolist())
        model = build_model(
            "molspectra_ir", output_size=output_size, d_model=d_model,
            num_layers=num_layers, num_heads=num_heads, ff_width=ff_width)
        model.load_state_dict(state)
        model._evaluation_label = "MolSpectra-IR"
    elif "graphormer_ir_version" in state:
        if int(state["graphormer_ir_version"].item()) != 2:
            raise RuntimeError("Unsupported Graphormer-IR checkpoint version")
        config = [int(value) for value in state["graphormer_ir_config"].tolist()]
        d_model, num_layers, num_heads, ffn_dim, mlp_layers, output_size, max_hops = config
        model = build_model(
            "graphormer_ir", output_size=output_size, d_model=d_model,
            num_layers=num_layers, num_heads=num_heads, ffn_dim=ffn_dim,
            mlp_layers=mlp_layers, max_hops=max_hops)
        model.load_state_dict(state)
        model._evaluation_label = "Graphormer-IR"
    elif "harmonet_ablation_version" in state:
        version = int(state["harmonet_ablation_version"].item())
        if version != 1:
            raise RuntimeError(f"Unsupported HarmoNet checkpoint version: {version}")
        variant_code = int(state["harmonet_variant_code"].item())
        variant = HARMONET_VARIANTS.get(variant_code)
        if variant is None:
            raise RuntimeError(
                f"HarmoNet variant {variant_code} is archived and no longer "
                "supported by the active evaluator")
        model_name, label = variant
        block_ids = {
            int(key.split(".")[1])
            for key in state
            if key.startswith("blocks.")
        }
        patch_size = state["patch_projection.weight"].shape[1]
        model = build_model(
            model_name,
            seq_len=state["position_embedding"].shape[1] * patch_size,
            patch_size=patch_size,
            d_model=state["patch_projection.weight"].shape[0],
            num_layers=max(block_ids) + 1,
            num_heads=int(state["num_heads_config"].item()),
            ffn_dim=state["blocks.0.ffn.0.weight"].shape[0],
        )
        model.load_state_dict(state)
        model._evaluation_label = label
    elif "specgnn_metadata_version" in state:
        if int(state["specgnn_metadata_version"].item()) != 1:
            raise RuntimeError("Unsupported SpecGNN metadata checkpoint version")
        (output_size, atom_features, bond_features, hidden_features,
         num_layers) = (
            int(value) for value in state["specgnn_metadata_config"].tolist())
        model = build_model(
            "specgnn_metadata", output_size=output_size,
            num_atom_features=atom_features,
            num_bond_features=bond_features,
            num_hidden_features=hidden_features,
            num_layers=num_layers)
        model.load_state_dict(state)
        model._evaluation_label = "SpecGNN + Phase/Preparation/Matrix"
    elif "specgnn_version" in state:
        if int(state["specgnn_version"].item()) < 2:
            raise RuntimeError("Legacy SpecGNN checkpoints are archived")
        loss_normalization = int(state["loss_normalization_code"].item())
        output_activation = int(state["nonnegative_output_code"].item())
        if loss_normalization or output_activation:
            raise RuntimeError(
                "Only the final raw/clamp specgnn_original baseline is active")
        output_weight = state.get("output_mlp.mlp.3.weight")
        output_size = 1024 if output_weight is None else output_weight.shape[0]
        model = build_model("specgnn_original", output_size=output_size)
        model.load_state_dict(state)
        model._evaluation_label = "SpecGNN Original"
    else:
        raise RuntimeError(
            "Unsupported or archived Stage-B checkpoint format. Historical "
            "implementations are under archive/models/.")
    return model.to(device).eval()


def collect_predictions(model, loader, task, device):
    predictions, targets, masks, indices = [], [], [], []
    offset = 0
    with torch.no_grad():
        for data in tqdm(loader, desc=f"  {model._evaluation_label}"):
            batch_size = int(data.num_graphs)
            batch_indices = torch.arange(offset, offset + batch_size)
            offset += batch_size
            data = data.to(device)
            expected_modality = 0 if task == "exp_ir" else 1
            active = data.modality.reshape(-1).eq(expected_modality)
            if not active.any():
                continue
            output = model(data, return_loss=False)[task]
            predictions.append(output[active].detach().cpu().numpy())
            targets.append(data[task][active].detach().cpu().numpy())
            masks.append(data.mask[active].detach().cpu().numpy().astype(bool))
            indices.append(batch_indices[active.cpu()].numpy())
    if not predictions:
        raise RuntimeError(f"No samples with target modality {task} were found")
    arrays = [np.concatenate(values) for values in (predictions, targets, masks)]
    arrays = [
        value.reshape(value.shape[0], -1) if value.ndim == 3 else value
        for value in arrays
    ]
    return (*arrays, np.concatenate(indices))


def collect_dft_and_exp(lmdb_path, task):
    """Read harmonic and experimental spectra without constructing graphs."""
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    spectra, targets, masks, indices = [], [], [], []
    with env.begin() as transaction:
        length = pickle.loads(transaction.get(b"length"))
        for index in range(length):
            record = pickle.loads(transaction.get(str(index).encode()))
            if str(record.get("schema_version", "")).startswith(
                    "harmospec-v3."):
                expected_modality = DFT_KEY[task]
                if record.get("modality") != expected_modality:
                    continue
                indices.append(index)
                spectra.append(np.asarray(
                    record["harmonic_spectrum"], dtype=np.float32))
                targets.append(np.asarray(
                    record["experimental_spectrum"], dtype=np.float32))
                masks.append(np.asarray(record["valid_mask"], dtype=bool))
                continue
            if DFT_KEY[task] not in record or task not in record:
                continue
            indices.append(index)
            spectra.append(np.asarray(record[DFT_KEY[task]], dtype=np.float32))
            targets.append(np.asarray(record[task], dtype=np.float32))
            masks.append(np.asarray(
                record.get("mask", np.ones_like(record[task], dtype=bool)),
                dtype=bool,
            ))
    env.close()
    return (
        np.stack(spectra), np.stack(targets), np.stack(masks),
        np.asarray(indices, dtype=np.int64),
    )


def compute_metrics(prediction, target, mask, grid_min=400.0, grid_max=4000.0):
    """Return evaluation metrics as per-sample arrays."""
    names = ("area_rmse", "shape_rmse", "cosine", "pearson", "spearman", "sid")
    metrics = {
        name: np.full(prediction.shape[0], np.nan, dtype=np.float64)
        for name in names
    }
    grid_step = (grid_max - grid_min) / max(prediction.shape[1] - 1, 1)
    epsilon = 1e-12
    for index, (predicted, expected) in enumerate(zip(prediction, target)):
        valid = np.asarray(mask[index], dtype=bool)
        valid &= np.isfinite(predicted) & np.isfinite(expected)
        predicted = np.clip(np.asarray(predicted)[valid], 0, None)
        expected = np.clip(np.asarray(expected)[valid], 0, None)
        if (
            predicted.size < 2
            or predicted.sum() <= epsilon
            or expected.sum() <= epsilon
            or predicted.std() <= epsilon
            or expected.std() <= epsilon
        ):
            continue
        predicted_area = predicted / max(predicted.sum() * grid_step, epsilon)
        expected_area = expected / max(expected.sum() * grid_step, epsilon)
        metrics["area_rmse"][index] = np.sqrt(
            np.mean((predicted_area - expected_area) ** 2))
        predicted_shape = (predicted - predicted.min()) / max(
            predicted.max() - predicted.min(), epsilon)
        expected_shape = (expected - expected.min()) / max(
            expected.max() - expected.min(), epsilon)
        metrics["shape_rmse"][index] = np.sqrt(
            np.mean((predicted_shape - expected_shape) ** 2))
        metrics["cosine"][index] = 1 - cosine(predicted_shape, expected_shape)
        metrics["pearson"][index] = pearsonr(
            predicted_shape, expected_shape).statistic
        metrics["spearman"][index] = spearmanr(
            predicted_shape, expected_shape).statistic
        predicted_mass = np.clip(predicted / predicted.sum(), epsilon, None)
        expected_mass = np.clip(expected / expected.sum(), epsilon, None)
        metrics["sid"][index] = np.sum(
            predicted_mass * np.log(predicted_mass / expected_mass)
            + expected_mass * np.log(expected_mass / predicted_mass))
    return metrics


def print_metrics(metrics, label, n_points):
    labels = {
        "area_rmse": "Area RMSE", "shape_rmse": "Shape RMSE",
        "cosine": "Cosine", "pearson": "Pearson",
        "spearman": "Spearman", "sid": "SID",
    }
    count = int(np.isfinite(metrics["area_rmse"]).sum())
    if not count:
        raise RuntimeError(f"No valid samples remained while evaluating {label}")
    print(f"\n  [{label}]  Samples: {count}  |  Points: {n_points}")
    print(f'  {"Metric":<14} {"Mean ± Std":>20} {"Median":>12}')
    print(f'  {"-" * 48}')
    summary = {}
    for key, display_name in labels.items():
        values = metrics[key][np.isfinite(metrics[key])]
        print(
            f"  {display_name:<14} {values.mean():>9.6f} ± "
            f"{values.std():<9.6f} {np.median(values):>12.6f}")
        summary[key] = float(values.mean())
    return summary


def load_result_metadata(lmdb_path, sample_indices):
    rows = []
    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as transaction:
        for sample_index in sample_indices:
            record = pickle.loads(transaction.get(str(int(sample_index)).encode()))
            row = {"sample_index": int(sample_index)}
            for field in RESULT_METADATA_FIELDS:
                value = record.get(field)
                if isinstance(value, (list, tuple, dict, np.ndarray)):
                    value = repr(value)
                row[field] = value
            rows.append(row)
    env.close()
    return rows


def save_metric_tables(
    save_dir, dataset, split, task, ckpt_path, label, metrics,
    metadata_rows, dft_metrics=None,
):
    checkpoint_stem = os.path.splitext(os.path.basename(ckpt_path))[0]
    run_name = os.path.basename(os.path.dirname(ckpt_path))
    model_name = os.path.basename(os.path.dirname(os.path.dirname(ckpt_path)))
    output_dir = os.path.join(save_dir, dataset, split, model_name, run_name)
    os.makedirs(output_dir, exist_ok=True)
    frame = pd.DataFrame(metadata_rows)
    frame.insert(0, "task", task)
    frame.insert(0, "model_label", label)
    frame.insert(0, "checkpoint", os.path.abspath(ckpt_path))
    for name, values in metrics.items():
        frame[name] = values
    for name, values in (dft_metrics or {}).items():
        frame[f"dft_{name}"] = values
    if dft_metrics:
        frame["cosine_gain_vs_dft"] = frame["cosine"] - frame["dft_cosine"]
        frame["shape_rmse_reduction_vs_dft"] = (
            frame["dft_shape_rmse"] - frame["shape_rmse"])
        frame["sid_reduction_vs_dft"] = frame["dft_sid"] - frame["sid"]
    per_sample_path = os.path.join(
        output_dir, f"{checkpoint_stem}_{task}_per_sample.csv")
    frame.to_csv(per_sample_path, index=False)

    state_column = (
        "sample_phase" if frame["sample_phase"].notna().any()
        else "physical_state_canonical")
    frame[state_column] = frame[state_column].fillna("unknown").replace("", "unknown")
    metric_names = list(metrics)
    metric_names.extend(f"dft_{name}" for name in (dft_metrics or {}))
    metric_names.extend(name for name in (
        "cosine_gain_vs_dft", "shape_rmse_reduction_vs_dft",
        "sid_reduction_vs_dft") if name in frame)
    grouped = frame.groupby(state_column, dropna=False)[metric_names].agg(
        ["count", "mean", "std", "median"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index().sort_values(
        "cosine_count", ascending=False, ignore_index=True)
    state_path = os.path.join(
        output_dir, f"{checkpoint_stem}_{task}_by_state.csv")
    grouped.to_csv(state_path, index=False)
    return per_sample_path, state_path


def _lmdb_path(dataset, split):
    filename = f"{dataset}.lmdb" if split == "full" else f"{split}.lmdb"
    return os.path.join("datasets", dataset, filename)


def main():
    parser = argparse.ArgumentParser("Final Stage-B spectrum evaluation")
    parser.add_argument("--ckpt", nargs="*", default=[])
    parser.add_argument("--ds", default="harmospec-v2")
    parser.add_argument("--task", nargs="+", default=["exp_ir", "exp_raman"])
    parser.add_argument(
        "--split", default="test", choices=("train", "val", "test", "full"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-npz")
    parser.add_argument("--save-dir")
    parser.add_argument("--dft", action="store_true")
    parser.add_argument("--sg-window", type=int, default=DEFAULT_SG_WINDOW,
                        help="HarmoNet outputs only; 0 disables SG (historical raw evaluation)")
    parser.add_argument("--sg-order", type=int, default=DEFAULT_SG_ORDER)
    args = parser.parse_args()
    validate_sg(args.sg_window, args.sg_order)
    if not args.dft and not args.ckpt:
        parser.error("provide at least one --ckpt, or use --dft")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for task in args.task:
        if task not in DFT_KEY:
            raise ValueError(f"Unsupported Stage-B task: {task}")
        lmdb_path = _lmdb_path(args.ds, args.split)
        print(f'\n{"=" * 55}')
        print(f"  Task: {task}  |  Dataset: {args.ds}  |  Split: {args.split}")
        print(f'{"=" * 55}')

        dft = None
        dft_metrics = None
        dft_indices = None
        if args.dft:
            dft, target, mask, dft_indices = collect_dft_and_exp(lmdb_path, task)
            dft_metrics = compute_metrics(dft, target, mask)
            print_metrics(
                dft_metrics, f"DFT ({DFT_KEY[task]} vs {task})", dft.shape[1])
        if not args.ckpt:
            continue

        dataset = ExpSpecDataset(lmdb_path)
        collater = metadata_collater_for_lmdb(lmdb_path)
        loader_class = TorchDataLoader if collater is not None else DataLoader
        loader = loader_class(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            **({"collate_fn": collater} if collater is not None else {}),
        )
        for ckpt_path in args.ckpt:
            print(f"\n  ▶ Checkpoint: {ckpt_path}")
            model = load_model(ckpt_path, device)
            prediction, target, mask, sample_indices = collect_predictions(
                model, loader, task, device)
            raw_prediction = prediction.copy()
            sg_window = args.sg_window if model._evaluation_label.startswith("HarmoNet") else 0
            prediction = smooth_prediction(prediction, sg_window, args.sg_order) if sg_window else prediction
            postprocessing = dict(sg_window=sg_window, sg_order=args.sg_order,
                                  mode="interp", grid="unchanged; even windows use native half-sample centering")
            print(f"  Postprocessing: {postprocessing}")
            metrics = compute_metrics(prediction, target, mask)
            summary = print_metrics(
                metrics, model._evaluation_label, prediction.shape[1])

            aligned_dft_metrics = None
            if dft_metrics is not None:
                positions = {
                    int(index): position
                    for position, index in enumerate(dft_indices)}
                aligned_dft_metrics = {
                    name: np.asarray([
                        values[positions[int(index)]] for index in sample_indices
                    ]) for name, values in dft_metrics.items()
                }
            if args.save_dir:
                metadata = load_result_metadata(lmdb_path, sample_indices)
                per_sample, by_state = save_metric_tables(
                    os.path.join(args.save_dir, f"sg{sg_window}_{args.sg_order}") if sg_window else args.save_dir,
                    args.ds, args.split, task, ckpt_path,
                    model._evaluation_label, metrics, metadata,
                    dft_metrics=aligned_dft_metrics,
                )
                print(f"    Per-sample metrics: {per_sample}")
                print(f"    State metrics:      {by_state}")
                with open(str(per_sample)+".postprocessing.json", "w") as handle:
                    json.dump(postprocessing, handle, indent=2)
            if args.save_npz:
                save_path = args.save_npz
                if len(args.task) > 1 or len(args.ckpt) > 1:
                    stem, extension = os.path.splitext(save_path)
                    checkpoint_name = os.path.splitext(
                        os.path.basename(ckpt_path))[0]
                    save_path = (
                        f'{stem}_{task}_{checkpoint_name}{extension or ".npz"}')
                payload = {
                    "pred": prediction, "target": target, "mask": mask,
                    "pred_raw": raw_prediction,
                    "postprocessing": json.dumps(postprocessing),
                    "sample_index": sample_indices,
                    "metric_names": np.asarray(list(summary)),
                    "metric_means": np.asarray(list(summary.values())),
                }
                if dft is not None:
                    payload["dft"] = dft
                if os.path.exists(save_path):
                    raise FileExistsError(f"Preserve historical predictions; choose a new --save-npz: {save_path}")
                np.savez(save_path, **payload)
                print(f"    Saved to {save_path}")
    print()


if __name__ == "__main__":
    main()
