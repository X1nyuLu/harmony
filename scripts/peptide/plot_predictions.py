#!/usr/bin/env python3
"""Plot every held-out peptide prediction against its Raman target."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir", type=Path,
        default=Path("results/peptide_finetune_10shot_q_complete"))
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def normalize(values, valid):
    output = np.full_like(values, np.nan, dtype=np.float64)
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    maximum = float(np.nanmax(clipped[valid])) if np.any(valid) else 0.0
    output[valid] = clipped[valid] / maximum if maximum > 0 else clipped[valid]
    return output


def cosine(left, right, valid):
    left = np.clip(np.asarray(left, dtype=np.float64)[valid], 0.0, None)
    right = np.clip(np.asarray(right, dtype=np.float64)[valid], 0.0, None)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else np.nan


def main():
    args = parse_args()
    prediction_path = args.result_dir / "heldout_predictions.npz"
    output = args.output or args.result_dir / "heldout_predictions_grid.png"
    with np.load(prediction_path, allow_pickle=True) as payload:
        grid = payload["grid"].astype(np.float64)
        prediction = payload["after"].astype(np.float64)
        experiment = payload["experiment"].astype(np.float64)
        masks = payload["mask"].astype(bool)
        sequences = payload["sequence"].astype(str)

    count = len(sequences)
    columns = min(max(args.columns, 1), count)
    rows = math.ceil(count / columns)
    metric_path = args.result_dir / "heldout_metrics.csv"
    if metric_path.exists():
        metrics = pd.read_csv(metric_path)
        if not np.array_equal(metrics["sequence"].astype(str), sequences):
            raise ValueError(
                "heldout_metrics.csv and heldout_predictions.npz are misaligned")
        scores = metrics["after_cosine"].to_numpy(dtype=np.float64)
    else:
        scores = np.asarray([
            cosine(prediction[index], experiment[index], masks[index])
            for index in range(count)
        ])

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
    })
    figure, axes = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 2.65 * rows),
        sharex=True, sharey=True, squeeze=False,
    )
    for index, axis in enumerate(axes.flat):
        if index >= count:
            axis.set_visible(False)
            continue
        valid = masks[index] & np.isfinite(experiment[index])
        target = normalize(experiment[index], valid)
        predicted = normalize(prediction[index], valid)
        x = grid[valid]
        axis.fill_between(
            x, 0.0, target[valid], color="#4D4D4D", alpha=0.52,
            linewidth=0, label="Experiment", zorder=1,
        )
        axis.plot(
            x, predicted[valid], color="#C62828", linewidth=1.7,
            label="Fine-tuned prediction", zorder=3,
        )
        axis.set_title(
            f"{sequences[index]}   cosine = {scores[index]:.3f}",
            loc="left", fontweight="medium",
        )
        axis.set_xlim(float(grid[0]), float(grid[masks[index]].max()))
        axis.set_ylim(0.0, 1.06)
        axis.grid(color="#BDBDBD", alpha=0.22, linewidth=0.6)
        if index % columns == 0:
            axis.set_ylabel("Normalized intensity")
        if index // columns == rows - 1:
            axis.set_xlabel("Wavenumber (cm$^{-1}$)")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.995),
        frameon=False, ncol=2,
    )
    figure.suptitle(
        f"Held-out peptide Raman predictions (n={count}, "
        f"mean cosine={np.nanmean(scores):.3f})",
        x=0.06, y=0.995, ha="left", fontsize=16, fontweight="medium",
    )
    figure.tight_layout(rect=(0.02, 0.02, 0.99, 0.965))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
