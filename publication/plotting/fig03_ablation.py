"""Figure 3: complementary spectral inputs and condition-dependent predictions.

A: paired IR ablation trajectory with SG(14,3) for all six models.
Set FIG3_A_SG_RESULTS=raw for unsmoothed predictions.
B: record 695, matched DFT/MSE ablations with SG(14,3).
C: molecule-weighted regional cosine losses, matched SG(14,3) ablations.
D: adipic acid under two recorded conditions, seam + SG(14,3).

SI metadata, graph-token and crossed-input plots have their own entry point:
python -m publication.plotting.supplement.fig03_ablation
"""

from pathlib import Path
import os
import sys
import pickle
import json
import hashlib
import lmdb

from argparse import Namespace
from scipy.signal import savgol_filter

import numpy as np
import pandas as pd


# =====================================================================
# Project setup
# =====================================================================
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from rdkit import Chem
from rdkit.Chem import Draw

from publication.plotting.style import (
    GRID_COLOR,
    HARMONET_COLOR,
    IR_COLOR,
    RAMAN_COLOR,
    MUTED_COLOR,
    TEXT_COLOR,
    GRAPH_COLOR,
    BASELINE_COLOR,
    EXPERIMENT_COLOR,
    add_panel_label,
    create_panel_grid,
    save_main_figure,
    apply_main_figure_style,
    METHOD_COLORS,
)


# =====================================================================
# Configuration
# =====================================================================

RESULT_ROOT = ROOT / "results" / "harmospec-v3" / "figure3_ablation" / "harmospec-v3" / "test"
MATCHED_GRAPH_ONLY_ROOT = (
    ROOT / "results" / "figure3_ablation" / "no_theory_no_metadata" / "harmospec-v3" / "test"
)
OUTPUT_DIR = ROOT / "publication" / "generated"
OUTPUT_PNG = OUTPUT_DIR / "fig03_ablation.png"
SUMMARY_CSV = OUTPUT_DIR / "figure3_ablation_summary.csv"
INPUT_MANIFEST_CSV = OUTPUT_DIR / "figure3_ablation_inputs.csv"

TASK = "exp_ir"
BOOTSTRAP_SEED = 624
N_BOOTSTRAP = 5000
DPI = 300


# =====================================================================
# Model configuration
# =====================================================================
MODEL_FACTORIES = {
    "specgnn": "specgnn_original",
    "theory": "harmonet_theory",
    "phase": "harmonet_phase",
    "preparation": "harmonet_phase_preparation",
    "matrix": "harmonet_phase_preparation_matrix",
    "graph_global": "harmonet_graph",
    "graph_no_metadata": "harmonet_graph_crossattn_all_heavy_nodes_no_metadata",
    "graph_no_theory": "harmonet_graph_crossattn_all_heavy_nodes_no_theory",
    "graph_only_matched": "harmonet_graph_crossattn_all_heavy_nodes_no_theory_no_metadata",
    "tokens1": "harmonet_graph_crossattn_tokens1",
    "tokens2": "harmonet_graph_crossattn_tokens2",
    "tokens4": "harmonet_graph_crossattn_tokens4",
    "tokens8": "harmonet_graph_crossattn_tokens8",
    "tokens16": "harmonet_graph_crossattn_tokens16",
    "all_heavy": "harmonet_graph_crossattn_all_heavy_nodes",
}

MODEL_LABELS = {
    "specgnn": "SpecGNN (graph only)",
    "theory": "Harmonic prior",
    "phase": "+ Phase",
    "preparation": "+ Preparation",
    "matrix": "+ Matrix",
    "graph_global": "+ Global graph",
    "graph_no_metadata": "Graph + harmonic\n(no metadata)",
    "graph_no_theory": "Graph + metadata\n(no harmonic)",
    "graph_only_matched": "Graph only\n(matched architecture)",
    "tokens1": "1",
    "tokens2": "2",
    "tokens4": "4",
    "tokens8": "8",
    "tokens16": "16",
    "all_heavy": "Adaptive\ncross-attention",
}

MAIN_FLOW_ORDER = [
    "specgnn",
    "graph_only_matched",
    "theory",
    "matrix",
    "graph_global",
    "all_heavy",
]
METADATA_ORDER = ["phase", "preparation", "matrix"]
TOKEN_ORDER = ["tokens1", "tokens2", "tokens4", "tokens8", "tokens16"]
REQUIRED_MODEL_KEYS = list(
    dict.fromkeys(
        MAIN_FLOW_ORDER
        + METADATA_ORDER
        + TOKEN_ORDER
        + ["graph_no_metadata", "graph_no_theory", "graph_only_matched"]
    )
)


# Same method identities as Fig. 2B. Modalities retain their IR/Raman colors.
HARMONET_COLOR = METHOD_COLORS["HARMONY"]
GRAPH_COLOR = METHOD_COLORS["SpecGNN"]
IR_COLOR = METHOD_COLORS["Gaussian16"]
ROW_HEIGHTS = [5.8, 5.8]
ROW_GAP = 1.25
COLUMN_GAP = 0.15
CASE_PATH = OUTPUT_DIR / "figure3_case/695/ablation_case.npz"
REGIONAL_ROOT = ROOT / "results/regional_ablation_sg14_3_v1"
TRAJECTORY_SG_ROOT = ROOT / "results/fusion_ablation_sg14_3_v1"
METADATA_DATASET = ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb"
METADATA_PREDICTIONS = ROOT / "results/harmonet_seam_final/predictions_exp_ir_epoch99.npz"
METADATA_CASES = [
    (261, "Gas · gas cell · no matrix"),
    (262, "Solid · split mull · Fluorolube / Nujol"),
]
CASE_METHODS = [
    ("all_heavy", "full features", HARMONET_COLOR),
    ("matrix", "w/o graph", IR_COLOR),
    ("graph_no_metadata", "w/o metadata", RAMAN_COLOR),
    ("graph_no_theory", "w/o harmonic", GRAPH_COLOR),
]
REGIONAL_COLORS = {"graph": IR_COLOR, "harmonic": GRAPH_COLOR, "metadata": RAMAN_COLOR}
REGIONAL_FILL_ALPHA = .16  # Match Fig. 2B's translucent box fills.


# =====================================================================
# Loading and validation
# =====================================================================


def load_ir_predictions(task=TASK):
    """Read paired IR CSVs; retain the historical latest-mtime selection."""
    results = {}
    manifest_rows = []

    for model_key in REQUIRED_MODEL_KEYS:
        model_factory = MODEL_FACTORIES[model_key]
        if model_key == "graph_only_matched":
            model_dir = MATCHED_GRAPH_ONLY_ROOT / model_factory
        else:
            model_dir = RESULT_ROOT / model_factory
        matches = list(model_dir.glob(f"*/epoch*_{task}_per_sample.csv"))
        if not matches:
            raise FileNotFoundError(f"No {task} per-sample CSV found under {model_dir}")

        csv_path = max(matches, key=lambda path: path.stat().st_mtime)
        frame = pd.read_csv(csv_path)
        required_columns = {"sample_index", "record_id", "cosine"}
        missing_columns = required_columns.difference(frame.columns)
        if missing_columns:
            raise KeyError(f"{csv_path} is missing columns: {sorted(missing_columns)}")
        if frame["cosine"].isna().any():
            raise ValueError(f"NaN cosine values in {csv_path}")
        if not frame["sample_index"].is_unique:
            raise ValueError(f"Non-unique sample_index values in {csv_path}")

        results[model_key] = frame
        manifest_rows.append(
            {
                "model_key": model_key,
                "model_factory": model_factory,
                "task": task,
                "rows": len(frame),
                "path": str(csv_path.resolve()),
            }
        )

    reference = results["all_heavy"].sort_values("sample_index")
    reference_keys = reference[["sample_index", "record_id"]].reset_index(drop=True)
    for model_key in REQUIRED_MODEL_KEYS:
        candidate = results[model_key].sort_values("sample_index")
        candidate_keys = candidate[["sample_index", "record_id"]].reset_index(drop=True)
        if not reference_keys.equals(candidate_keys):
            raise ValueError(
                f"{MODEL_FACTORIES[model_key]}/{task} is not paired with the final-model test records"
            )

    input_manifest = pd.DataFrame(manifest_rows)

    return results, input_manifest, reference_keys


def summarize_ir_predictions(results, task=TASK, seed=BOOTSTRAP_SEED):
    """Bootstrap the frozen model order with the original per-model seeds."""
    summary_rows = []

    for model_index, model_key in enumerate(REQUIRED_MODEL_KEYS):
        values = results[model_key]["cosine"].to_numpy(dtype=float)
        bootstrap_rng = np.random.default_rng(seed + model_index)
        bootstrap_means = np.empty(N_BOOTSTRAP, dtype=float)
        for start in range(0, N_BOOTSTRAP, 250):
            stop = min(start + 250, N_BOOTSTRAP)
            indices = bootstrap_rng.integers(
                0,
                len(values),
                size=(stop - start, len(values)),
            )
            bootstrap_means[start:stop] = values[indices].mean(axis=1)
        ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])

        summary_rows.append(
            {
                "model_key": model_key,
                "model_factory": MODEL_FACTORIES[model_key],
                "model_label": MODEL_LABELS[model_key],
                "task": task,
                "n": len(values),
                "cosine_mean": values.mean(),
                "cosine_median": np.median(values),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
            }
        )

    summary = pd.DataFrame(summary_rows)
    return summary


def load_smoothed_ir_predictions(directory=TRAJECTORY_SG_ROOT):
    """Pair SG(14,3) controls with the frozen original model/record manifest."""
    protocol = json.loads((directory / "manifest.json").read_text())
    if (protocol["status"] != "complete" or protocol.get("smoke_only")
            or (protocol["sg_window"], protocol["sg_order"]) != (14, 3)):
        raise ValueError("Complete SG(14,3) fusion evaluation required")
    results, manifest, reference_keys = load_ir_predictions()
    if set(protocol["checkpoints"]) != set(results):
        raise ValueError("SG fusion model set differs")
    manifest = manifest.copy()
    for index, row in manifest.iterrows():
        key = row["model_key"]
        path = directory / f"{key}_exp_ir_per_sample.csv"
        frame = pd.read_csv(path).sort_values("sample_index")
        if not frame[["sample_index", "record_id"]].reset_index(drop=True).equals(reference_keys):
            raise ValueError(f"SG fusion cohort differs: {key}")
        if not np.isfinite(frame["cosine"]).all():
            raise ValueError(f"Nonfinite SG fusion metrics: {key}")
        results[key] = frame
        manifest.loc[index, "path"] = str(path)
    return results, manifest, reference_keys


def load_trajectory_summary(summary_index, reference_keys):
    """Use the same paired IR data, processing and bootstrap seeds as the SI."""
    directory = os.environ.get("FIG3_A_SG_RESULTS", str(TRAJECTORY_SG_ROOT))
    if directory == "raw":
        return summary_index
    paired, _, keys = load_smoothed_ir_predictions(Path(directory))
    if len(keys) != 3343 or not keys.equals(reference_keys):
        raise ValueError("Fig. 3A requires the paired 3,343-record IR test set")
    trajectory = summarize_ir_predictions(paired).set_index("model_key")
    return trajectory.loc[
        ["specgnn", "graph_only_matched", "theory", "matrix", "graph_no_theory", "all_heavy"],
        ["n", "cosine_mean", "bootstrap_ci_low", "bootstrap_ci_high"],
    ]


def load_regional_summary():
    """Pool records within molecule, then average molecules equally."""
    from scripts.evaluation.regional_ablation import summarize

    regional_root = REGIONAL_ROOT
    regional_manifest = json.loads((regional_root / "manifest.json").read_text())
    assert not regional_manifest["smoke_only"]
    assert (regional_manifest["sg_window"], regional_manifest["sg_order"]) == (14, 3)
    regional_records = pd.read_csv(regional_root / "per_record_regions.csv")
    regional_records["modality"] = "combined"
    regional_summary = summarize(
        regional_records,
        Namespace(bootstrap=regional_manifest["bootstrap"], seed=regional_manifest["seed"]),
    )
    regional_manifest["aggregation"] = (
        "Pool IR/Raman records within molecule, then equal molecule weights; not equal modality weights"
    )
    return regional_summary, regional_manifest


def load_metadata_case():
    """Validate paired experimental records and prepare the unchanged curves."""
    metadata_dataset = METADATA_DATASET
    metadata_prediction_path = METADATA_PREDICTIONS
    metadata_cases = METADATA_CASES
    curves_by_record, case_metrics = [], []
    metadata_targets, metadata_rows = [], []
    with lmdb.open(
        str(metadata_dataset), readonly=True, lock=False, subdir=False
    ) as env, env.begin() as txn, np.load(metadata_prediction_path) as seam_predictions:
        records = {idx: pickle.loads(txn.get(str(idx).encode())) for idx, _ in metadata_cases}
        mask = np.logical_and.reduce([np.asarray(r["valid_mask"], bool) for r in records.values()])
        assert mask.sum() >= 900
        harmonic_reference = np.asarray(records[261]["harmonic_spectrum"], float)
        for row, (idx, label) in enumerate(metadata_cases):
            record = records[idx]
            assert record["canonical_smiles"] == "O=C(O)CCCCC(=O)O" and record["modality"] == "ir"
            assert record["full_ml_valid"] and record["eqv3_optimization_converged"]
            np.testing.assert_allclose(record["harmonic_spectrum"], harmonic_reference)
            positions = np.flatnonzero(seam_predictions["sample_index"] == idx)
            assert len(positions) == 1
            pos = positions[0]
            np.testing.assert_allclose(
                seam_predictions["target"][pos], record["experimental_spectrum"]
            )
            assert np.array_equal(seam_predictions["mask"][pos], record["valid_mask"])
            pred_d = np.maximum(
                savgol_filter(seam_predictions["pred"][pos].astype(float), 14, 3), 0
            )
            curves = []
            for curve in [
                np.asarray(record["experimental_spectrum"], float),
                harmonic_reference,
                pred_d,
            ]:
                assert np.isfinite(curve[mask]).all() and np.ptp(curve[mask]) > 0
                curves.append(
                    np.where(mask, (curve - curve[mask].min()) / np.ptp(curve[mask]), np.nan)
                )
            target_d, harmonic_d, pred_d = curves
            metadata_targets.append(target_d[mask])
            offset = (len(metadata_cases) - 1 - row) * 1.5
            score = float(
                pred_d[mask]
                @ target_d[mask]
                / (np.linalg.norm(pred_d[mask]) * np.linalg.norm(target_d[mask]))
            )
            curves_by_record.append(dict(offset=offset, label=label, curves=curves))
            case_metrics.append(
                dict(panel="D", record_index=idx, model="seam_epoch99", cosine=score)
            )
            metadata_rows.append(
                dict(
                    record_index=idx,
                    record_id=record["record_id"],
                    source=record["source"],
                    **{
                        k: record[k]
                        for k in [
                            "sample_phase",
                            "preparation",
                            "matrix_high",
                            "matrix_low",
                            "matrix_boundary_cm1",
                        ]
                    },
                    cosine=score,
                    common_valid_points=int(mask.sum()),
                    postprocessing="sg14_3",
                )
            )
    metadata_norms = np.array([v / np.linalg.norm(v) for v in metadata_targets])
    metrics = pd.DataFrame(metadata_rows)
    pair_cosines = pd.DataFrame(
        metadata_norms @ metadata_norms.T,
        index=[i for i, _ in metadata_cases],
        columns=[i for i, _ in metadata_cases],
    )
    provenance = dict(
        dataset=str(metadata_dataset),
        predictions=str(metadata_prediction_path),
        record_indices=[i for i, _ in metadata_cases],
        predictions_sha256=hashlib.sha256(metadata_prediction_path.read_bytes()).hexdigest(),
        normalization="Each curve min-max normalized on the two-record common valid full-spectrum mask",
        postprocessing="predictions only: SG(14,3), nonnegative clamp; targets and harmonic unchanged",
        selection="Author-selected original adipic-acid example illustrating condition-associated carbonyl-band shifts",
        caveat="Phase, preparation, matrix and acquisition effects are not independently isolated",
    )

    return dict(
        curves=curves_by_record,
        case_metrics=case_metrics,
        metrics=metrics,
        pair_cosines=pair_cosines,
        provenance=provenance,
    )


def load_complementarity_case():
    """Prepare SG curves and scores once, independently of artist creation."""
    with np.load(CASE_PATH) as archive:
        case = {key: archive[key].copy() for key in archive.files}
    valid = case["mask"].astype(bool)
    target = case["target"].astype(float)
    assert valid.any() and np.isfinite(target[valid]).all() and np.ptp(target[valid]) > 0
    target = (target - target[valid].min()) / np.ptp(target[valid])
    predictions, metrics = {}, []
    for key, _, _ in CASE_METHODS:
        pred = np.maximum(savgol_filter(case[key].astype(float), 14, 3), 0)
        assert np.isfinite(pred[valid]).all() and np.ptp(pred[valid]) > 0
        pred = (pred - pred[valid].min()) / np.ptp(pred[valid])
        score = float(
            pred[valid]
            @ target[valid]
            / (np.linalg.norm(pred[valid]) * np.linalg.norm(target[valid]))
        )
        predictions[key] = pred
        metrics.append(dict(panel="B", record_index=695, model=key, cosine=score))
    return dict(valid=valid, target=target, predictions=predictions, metrics=metrics)


def load_main_inputs():
    """Load and validate all four panels before creating any artists."""
    results, manifest, reference_keys = load_ir_predictions()
    summary = summarize_ir_predictions(results)
    trajectory = load_trajectory_summary(summary.set_index("model_key"), reference_keys)
    regional, regional_manifest = load_regional_summary()
    return dict(
        summary=summary,
        manifest=manifest,
        trajectory=trajectory,
        case=load_complementarity_case(),
        regional=regional,
        regional_manifest=regional_manifest,
        metadata=load_metadata_case(),
    )


# =====================================================================
# Panel rendering
# =====================================================================


def plot_ir_trajectory(ax, panel_summary, fonts):
    """Panel A: directly labelled graph and harmonic input branches."""
    # Horizontal placement is diagrammatic; vertical position is measured cosine.
    node_x = {
        "specgnn": 0,
        "graph_only_matched": 1.6,
        "theory": 1.6,
        "graph_no_theory": 3.3,
        "matrix": 3.3,
        "all_heavy": 5.0,
    }
    paths = [
        (["specgnn", "graph_only_matched", "graph_no_theory", "all_heavy"], GRAPH_COLOR),
        (["theory", "matrix", "all_heavy"], IR_COLOR),
    ]
    for keys, color in paths:
        for start, end in zip(keys[:-1], keys[1:]):
            ax.annotate(
                "",
                xy=(node_x[end], panel_summary.loc[end, "cosine_mean"]),
                xytext=(node_x[start], panel_summary.loc[start, "cosine_mean"]),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.9, shrinkA=5, shrinkB=5),
                zorder=2,
            )

    # Keep harmonic labels above/left and graph labels below/right of their
    # branches. Explicit alignment avoids centering long labels across arrows.
    node_styles = {
        "specgnn": ("SpecGNN", (0, -12), "center", GRAPH_COLOR),
        "graph_only_matched": ("Graph only", (0, -12), "center", GRAPH_COLOR),
        "theory": ("Harmonic only", (-12, 12), "right", IR_COLOR),
        "graph_no_theory": ("Graph +\nmetadata", (12, -14), "left", GRAPH_COLOR),
        "matrix": ("Harmonic +\nmetadata", (-12, 12), "right", IR_COLOR),
        "all_heavy": ("All inputs", (0, 8), "center", HARMONET_COLOR),
    }
    for key, (label, offset, alignment, color) in node_styles.items():
        mean = panel_summary.loc[key, "cosine_mean"]
        low = panel_summary.loc[key, "bootstrap_ci_low"]
        high = panel_summary.loc[key, "bootstrap_ci_high"]
        ax.errorbar(
            node_x[key],
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="o",
            color=color,
            markersize=6.5,
            markeredgecolor="white",
            capsize=2.5,
            elinewidth=1,
            zorder=4,
        )
        above = offset[1] > 0
        name_offset = (offset[0], offset[1] + fonts["value"] * 1.5) if above else offset
        value_offset = (
            offset
            if above
            else (offset[0], offset[1] - fonts["annotation"] * 1.2 * len(label.splitlines()) - 2)
        )
        for text, xytext, size in [
            (label, name_offset, fonts["annotation"]),
            (f"{mean:.3f}", value_offset, fonts["value"]),
        ]:
            ax.annotate(
                text,
                (node_x[key], mean),
                xytext=xytext,
                textcoords="offset points",
                ha=alignment,
                va="bottom" if above else "top",
                color=color,
                fontsize=size,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.4),
                zorder=5,
            )
    ax.set(xlim=(-0.85, 6.0), ylim=(0.78, 0.96), ylabel="Cosine similarity", xticks=[])
    ax.set_yticks([0.80, 0.85, 0.90, 0.95])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.set_xlabel("")
    ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    add_panel_label(ax, "A", inside=True)


def plot_complementarity_case(ax, case, fonts):
    """Panel B: matched inputs, with smoothed predictions and raw experiment."""
    wave = np.linspace(400, 4000, 1024)
    valid, target = case["valid"], case["target"]
    for row, (key, label, color) in enumerate(CASE_METHODS):
        pred = case["predictions"][key]
        offset = row * 1
        ax.fill_between(
            wave, offset, np.where(valid, target + offset, np.nan), color=EXPERIMENT_COLOR
        )
        ax.plot(wave, np.where(valid, pred + offset, np.nan), color=color, lw=1.3)
        ax.text(
            0.38,
            offset + 0.40,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            color=color,
            fontsize=fonts["annotation"],
        )
    ax.set(
        xlim=(400, 4000),
        ylim=(0, 5.3),
        yticks=[],
        xticks=[1000, 2000, 3000, 4000],
        xlabel="Wavenumber (cm$^{-1}$)",
        ylabel="",
    )
    ax.legend(
        handles=[
            Patch(facecolor=EXPERIMENT_COLOR, edgecolor="none", label="exp."),
            Line2D([], [], color=TEXT_COLOR, lw=1.3, label="HarmoNet"),
        ],
        loc="upper right",
        ncol=1,
        frameon=False,
        fontsize=fonts["value"],
        handlelength=0.9,
        columnspacing=0.7,
        handletextpad=0.4,
    )
    add_panel_label(ax, "B", inside=True)
    ax.spines[["top", "right"]].set_visible(False)

    return case["metrics"]


def plot_regional_losses(ax, regional_summary, fonts):
    """Panel C: full-minus-ablated cosine; positive means performance loss."""
    from scripts.evaluation.regional_ablation import REGIONS

    for branch, offset in [("graph", -0.24), ("harmonic", 0), ("metadata", 0.24)]:
        color = REGIONAL_COLORS[branch]
        rows = regional_summary[
            (regional_summary.metric == "cosine") & (regional_summary.information == branch)
        ].set_index("region")
        rows = rows.loc[[f"{lo}-{hi}" for lo, hi in REGIONS]]
        y = np.arange(len(REGIONS)) + offset
        ax.barh(y, rows.mean_gain, height=0.22,
                color=to_rgba(color, REGIONAL_FILL_ALPHA), edgecolor=color,
                linewidth=1.2, label=f"w/o {branch}", zorder=3)
        low, high = rows.ci95_low.to_numpy(), rows.ci95_high.to_numpy()
        ax.hlines(y, low, high, color=TEXT_COLOR, lw=1, zorder=4)
        ax.vlines(low, y - 0.045, y + 0.045, color=TEXT_COLOR, lw=1, zorder=4)
        ax.vlines(high, y - 0.045, y + 0.045, color=TEXT_COLOR, lw=1, zorder=4)
    ax.axvline(0, color=MUTED_COLOR, lw=0.8, ls="--")
    ax.set_yticks(
        range(len(REGIONS)), [f"{lo}\n \n{hi}" for lo, hi in REGIONS],
        va="center", multialignment="center", linespacing=.85, fontsize=fonts["tick"]
    )
    # Anchor a short vector line to each tick label's rendered center. Its
    # physical length stays fixed in points across PNG/PDF and canvas sizes.
    for label in ax.get_yticklabels():
        height = fonts["tick"] * .35
        segment = DrawingArea(2, height)
        segment.add_artist(Line2D([1, 1], [0, height], color=TEXT_COLOR,
                                  linewidth=.95, solid_capstyle="butt"))
        separator = AnnotationBbox(segment, (.5, .5), xycoords=label,
                                   frameon=False, pad=0, annotation_clip=False)
        separator.set_gid("regional-range-separator")
        ax.add_artist(separator)
    ax.set(
        ylabel="Wavenumber region (cm$^{-1}$)",
        xlabel="Cosine loss",
        xlim=(0, 0.085),
        xticks=[0, 0.02, 0.04, 0.06, 0.08],
        ylim=(4.65, -1.1),
    )
    ax.legend(
        loc="upper right", ncol=1, frameon=False, fontsize=fonts["legend"],
        handlelength=1, columnspacing=0.7
    )
    for text in ax.get_legend().get_texts():
        text.set_multialignment("center")
    ax.spines[["top", "right"]].set_visible(False)
    add_panel_label(ax, "C", inside=True)


def plot_metadata_case(ax, data, fonts):
    """Panel D: fixed molecule and harmonic spectrum, two metadata conditions."""
    wave = np.linspace(400, 4000, 1024)
    for row, item in enumerate(data["curves"]):
        offset, label = item["offset"], item["label"]
        target_d, harmonic_d, pred_d = item["curves"]
        ax.fill_between(
            wave,
            offset,
            target_d + offset,
            color=EXPERIMENT_COLOR,
            label="exp." if row == 0 else None,
        )
        ax.plot(
            wave,
            harmonic_d + offset,
            color=IR_COLOR,
            lw=1.1,
            ls="--",
            label="Harmonic" if row == 0 else None,
        )
        ax.plot(
            wave,
            pred_d + offset,
            color=HARMONET_COLOR,
            lw=1.3,
            label="HarmoNet" if row == 0 else None,
        )
        ax.text(
            0.025,
            offset + 1.08,
            label,
            transform=ax.get_yaxis_transform(),
            va="bottom",
            fontsize=fonts["value"],
        )
    ax.set(
        xlim=(400, 4000),
        ylim=(0, 3.6),
        yticks=[],
        xticks=[1000, 2000, 3000, 4000],
        xlabel="Wavenumber (cm$^{-1}$)",
        ylabel="",
    )
    ax.legend(loc="upper right", ncol=1, fontsize=fonts["legend"], frameon=False)
    add_panel_label(ax, "D", inside=True)
    ax.spines[["top", "right"]].set_visible(False)


def add_molecule_inset(ax, smiles):
    """Keep the author's structure size and position above the spectra."""
    molecule = Chem.MolFromSmiles(smiles)
    assert molecule is not None
    structure_image = Draw.MolToImage(molecule, size=(700, 240))
    structure_ax = ax.inset_axes([0.14, 0.79, 0.46, 0.19])
    structure_ax.imshow(structure_image)
    structure_ax.set_axis_off()


# =====================================================================
# Final figure and exports
# =====================================================================


def create_final_figure(inputs, fonts):
    """Arrange A/B/C/D without changing the author's axes geometry."""
    fig, gs = create_panel_grid(2, 2, row_heights=ROW_HEIGHTS, row_gap=ROW_GAP)
    gs.update(wspace=COLUMN_GAP)
    axes = [fig.add_subplot(gs[row, col]) for row in range(2) for col in range(2)]
    plot_ir_trajectory(axes[0], inputs["trajectory"], fonts)
    case_metrics = plot_complementarity_case(axes[1], inputs["case"], fonts)
    plot_regional_losses(axes[2], inputs["regional"], fonts)
    plot_metadata_case(axes[3], inputs["metadata"], fonts)
    add_molecule_inset(axes[1], "O=C1C=CC(=O)C(c2ccccc2)=C1")
    add_molecule_inset(axes[3], "O=C(O)CCCCC(=O)O")
    return fig, case_metrics + inputs["metadata"]["case_metrics"]


def export_audit(inputs, case_metrics):
    """Write compact evidence independently of rendering."""
    inputs["summary"].to_csv(SUMMARY_CSV, index=False)
    inputs["manifest"].to_csv(INPUT_MANIFEST_CSV, index=False)
    sg_source = os.environ.get("FIG3_A_SG_RESULTS", str(TRAJECTORY_SG_ROOT))
    if sg_source != "raw":
        inputs["trajectory"].to_csv(OUTPUT_DIR / "figure3a_sg14_3_summary.csv")
        manifest_path = Path(sg_source) / "manifest.json"
        (OUTPUT_DIR / "figure3a_sg14_3_provenance.json").write_text(
            json.dumps(
                {
                    "source": str(manifest_path),
                    "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "protocol": json.loads(manifest_path.read_text()),
                },
                indent=2,
            )
            + "\n"
        )
    inputs["regional"].to_csv(OUTPUT_DIR / "figure3_regional_ablation_summary.csv", index=False)
    (OUTPUT_DIR / "figure3_regional_ablation_provenance.json").write_text(
        json.dumps(inputs["regional_manifest"], indent=2) + "\n"
    )
    metadata = inputs["metadata"]
    metadata["metrics"].to_csv(OUTPUT_DIR / "figure3_metadata_case_metrics.csv", index=False)
    metadata["pair_cosines"].to_csv(OUTPUT_DIR / "figure3_metadata_case_pair_cosines.csv")
    (OUTPUT_DIR / "figure3_metadata_case_provenance.json").write_text(
        json.dumps(metadata["provenance"], indent=2) + "\n"
    )
    pd.DataFrame(case_metrics).to_csv(OUTPUT_DIR / "figure3_case_metrics.csv", index=False)


def main():
    """Render the main figure only; SI figures are generated separately."""
    fonts = apply_main_figure_style(ROOT)
    inputs = load_main_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, case_metrics = create_final_figure(inputs, fonts)
    save_main_figure(
        fig,
        OUTPUT_PNG,
        panel_labels="ABCD",
        pdf_path=ROOT / "harmony-manuscript/figures/main/fig03_ablation.pdf",
    )
    plt.close(fig)
    export_audit(inputs, case_metrics)
    print(f"Figure: {OUTPUT_PNG}")
    print(f"Summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
