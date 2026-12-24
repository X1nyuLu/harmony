#!/usr/bin/env python3
"""Compare all held-out Full-ML peptide Raman predictions before/after adaptation.

Read exported regression_eval arrays; never select checkpoints or smooth twice.
Export a 15-case overview, individual spectra, and a paired metrics audit.
Experimental targets and masks are checked against the source LMDB.
"""

import argparse
import json
import math
from pathlib import Path
import pickle
import sys

import lmdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from publication.plotting.style import (
    BASELINE_COLOR, EXPERIMENT_COLOR, HARMONET_COLOR, apply_manuscript_style,
)
from regression_eval import compute_metrics


# Configuration: fixed, validation-selected checkpoints from this experiment.
RESULT_ROOT = ROOT / "results/peptide-stage-b-v1"
ARRAY_ROOT = RESULT_ROOT / "visualization"
DATASET = ROOT / "datasets/peptide-raman-fullml-v1"
OUTPUT = ROOT / "publication/generated/peptide_fullml"
METRIC_ROOT = RESULT_ROOT / "sg14_3/peptide-raman-fullml-v1/test/harmonet_graph_crossattn_all_heavy_nodes_seam"
CSV_BEFORE = METRIC_ROOT / "2026-09-24-06-34-2dbc61/epoch22_exp_raman_per_sample.csv"
CSV_AFTER = METRIC_ROOT / "2026-10-12-03-04-4bbfed/epoch199_exp_raman_per_sample.csv"
COLORS = {"before": BASELINE_COLOR, "after": HARMONET_COLOR, "exp": EXPERIMENT_COLOR}
LABELS = {"before": "HarmoNet before", "after": "HarmoNet fine-tuned", "exp": "exp."}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path,
                        default=ARRAY_ROOT / "predictions_exp_raman_epoch22.npz")
    parser.add_argument("--after", type=Path,
                        default=ARRAY_ROOT / "predictions_exp_raman_epoch199.npz")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def load_prediction(path):
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key].copy() for key in (
            "pred", "target", "mask", "sample_index", "dft")}
        result["postprocessing"] = json.loads(str(data["postprocessing"]))
    if (result["postprocessing"]["sg_window"],
            result["postprocessing"]["sg_order"]) != (14, 3):
        raise ValueError(f"Expected already processed SG(14,3) predictions: {path}")
    if result["pred"].shape != result["target"].shape:
        raise ValueError(f"Prediction/target shape mismatch: {path}")
    if not np.isfinite(result["pred"]).all():
        raise ValueError(f"Non-finite model predictions: {path}")
    return result


def load_inputs(args):
    before, after = load_prediction(args.before), load_prediction(args.after)
    for key in ("sample_index", "target", "mask", "dft"):
        if not np.array_equal(before[key], after[key], equal_nan=True):
            raise ValueError(f"Paired arrays differ: {key}")
    indices = after["sample_index"].astype(int)
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate test sample indices")
    env = lmdb.open(str(DATASET / "test.lmdb"), subdir=False, readonly=True, lock=False)
    rows = []
    try:
        with env.begin() as transaction:
            count = int(pickle.loads(transaction.get(b"length")))
            if count != len(indices) or set(indices) != set(range(count)):
                raise ValueError("Export must cover the complete test split")
            for position, index in enumerate(indices):
                record = pickle.loads(transaction.get(str(index).encode()))
                target = np.asarray(record["exp_raman"]).reshape(-1)
                if not np.allclose(target, after["target"][position], equal_nan=True):
                    raise ValueError(f"Experimental label changed at {index}")
                if not np.array_equal(np.asarray(record["mask"]).reshape(-1).astype(bool),
                                      after["mask"][position]):
                    raise ValueError(f"Experimental mask changed at {index}")
                rows.append({"sample_index": int(index), "sequence": record["sequence"],
                             "sample_id": record["experimental_id"],
                             "smiles": record["smiles"],
                             "phase": record["sample_phase"],
                             "preparation": record["preparation"],
                             "min_frequency_cm1": record["eqv3_frequency_min_signed_cm1"]})
    finally:
        env.close()
    metrics = {name: compute_metrics(data["pred"], data["target"], data["mask"])
               for name, data in (("before", before), ("after", after))}
    metrics["harmonic"] = compute_metrics(after["dft"], after["target"], after["mask"])
    frame = pd.DataFrame(rows)
    for method, scores in metrics.items():
        for name, values in scores.items():
            frame[f"{method}_{name}"] = values
    frame["cosine_gain"] = frame["after_cosine"] - frame["before_cosine"]
    for method, csv_path in (("before", CSV_BEFORE), ("after", CSV_AFTER)):
        original = pd.read_csv(csv_path).set_index("sample_index").loc[indices]
        # CPU re-export has small numerical differences from GPU evaluation.
        frame[f"{method}_reported_cosine"] = original["cosine"].to_numpy()
        if not np.allclose(original["cosine"], frame[f"{method}_cosine"], atol=3e-4, rtol=0):
            raise ValueError(f"Re-exported metrics disagree with original evaluation: {method}")
    grid = np.load(DATASET / "grid.npy").reshape(-1)
    if len(grid) != after["pred"].shape[1]:
        raise ValueError("Grid and spectra lengths differ")
    return grid, before, after, frame


def display_normalize(values, valid):
    """Peak normalization over the valid measured range, matching Fig. 5F."""
    result = np.full(len(values), np.nan, dtype=float)
    clipped = np.clip(np.asarray(values, dtype=float)[valid], 0, None)
    if not len(clipped):
        raise ValueError("No valid spectral pixels")
    maximum = clipped.max()
    result[valid] = clipped / maximum if maximum > 0 else 0
    return result


def plot_spectrum(axis, grid, before, after, row, position):
    valid = after["mask"][position].astype(bool) & np.isfinite(after["target"][position])
    target = display_normalize(after["target"][position], valid)
    axis.fill_between(grid, 0, target, color=COLORS["exp"], alpha=.8,
                      linewidth=0, label=LABELS["exp"], zorder=1)
    axis.plot(grid, display_normalize(after["pred"][position], valid),
              color=COLORS["after"], lw=1.45, label=LABELS["after"], zorder=3)
    axis.text(.015, .98, row["sequence"], transform=axis.transAxes,
              va="top", fontsize=12, fontweight="bold")
    axis.text(.985, .98, f"cosine: {row['after_cosine']:.3f}",
              transform=axis.transAxes, ha="right", va="top", fontsize=10)
    axis.set(xlim=(400, 3200), ylim=(0, 1.23))
    axis.set_xticks([400, 1000, 2000, 3000])
    axis.set_yticks([0, .5, 1])


def create_overview(grid, before, after, frame, columns):
    rows = math.ceil(len(frame) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5.3 * columns, 2.9 * rows),
                                sharex=True, sharey=True, squeeze=False)
    figure.subplots_adjust(left=.065, right=.99, bottom=.05, top=.945, hspace=.34, wspace=.15)
    for position, axis in enumerate(axes.flat):
        if position >= len(frame):
            axis.set_visible(False)
            continue
        plot_spectrum(axis, grid, before, after, frame.iloc[position], position)
        if position % columns == 0:
            axis.set_ylabel("Normalized intensity")
        if position // columns == rows - 1:
            axis.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=2, frameon=False, loc="upper center",
                  bbox_to_anchor=(.5, .993), fontsize=12)
    figure.text(.5, .963, f"Held-out Raman · SG(14,3) · mean cosine "
                f"{frame.after_cosine.mean():.3f}",
                ha="center", fontsize=12)
    return figure


def save_figures(args, grid, before, after, frame):
    figure = create_overview(grid, before, after, frame, args.columns)
    figure.savefig(args.output / "test_predictions_grid.png", dpi=args.dpi)
    plt.close(figure)
    individual = args.output / "individual"
    individual.mkdir(exist_ok=True)
    for position, row in frame.iterrows():
        figure, axis = plt.subplots(figsize=(7.2, 3.4))
        figure.subplots_adjust(left=.115, right=.985, bottom=.21, top=.82)
        plot_spectrum(axis, grid, before, after, row, position)
        axis.set_xlabel(r"Wavenumber (cm$^{-1}$)")
        axis.set_ylabel("Normalized intensity")
        figure.legend(*axis.get_legend_handles_labels(), ncol=2, frameon=False,
                      loc="upper center", bbox_to_anchor=(.5, .985))
        figure.savefig(individual / f"{position:02d}_{row['sequence']}.png", dpi=args.dpi)
        plt.close(figure)


def main():
    args = parse_args()
    if args.columns < 1:
        raise ValueError("columns must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "appendix/Arial.ttf").is_file():
        raise FileNotFoundError("Repository Arial font is required")
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "mathtext.cal": "Arial"})
    grid, before, after, frame = load_inputs(args)
    save_figures(args, grid, before, after, frame)
    frame.to_csv(args.output / "test_paired_metrics.csv", index=False)
    summary = {"dataset": str(DATASET), "split": "test", "records": len(frame),
               "before_arrays": str(args.before), "after_arrays": str(args.after),
               "postprocessing": after["postprocessing"], "inference_device": "cpu",
               "checkpoint_before": pd.read_csv(CSV_BEFORE).checkpoint.iloc[0],
               "checkpoint_after": pd.read_csv(CSV_AFTER).checkpoint.iloc[0],
               "all_test_records_shown": True, "metric_agreement_atol": 3e-4,
               "max_cosine_difference_from_gpu_evaluation": {
                   method: float(abs(frame[f"{method}_reported_cosine"] -
                                     frame[f"{method}_cosine"]).max())
                   for method in ("before", "after")},
               "original_reported_mean_cosine": {
                   method: float(frame[f"{method}_reported_cosine"].mean())
                   for method in ("before", "after")},
               "improved_records": int((frame.cosine_gain > 0).sum()),
               "visual_normalization": "peak normalization over valid full spectrum, matching Fig. 5F; missing regions remain masked",
               "display_xlim_cm1": [400, 3200], "displayed_predictions": ["after"],
               "warning": "Full-ML harmonic input, not Gaussian DFT; 15 held-out records, not a sequencing evaluation.",
               "metrics": {method: {key: float(frame[f'{method}_{key}'].mean())
                                     for key in ("cosine", "pearson", "shape_rmse", "sid")}
                           for method in ("before", "after", "harmonic")}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
