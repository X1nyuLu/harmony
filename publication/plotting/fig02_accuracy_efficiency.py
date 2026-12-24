"""
Figure 2: gas-phase IR benchmark on the fixed 45-molecule test panel.

Final figure
------------
A     Accuracy–efficiency comparison
B     Cosine-similarity distributions for four representative methods
C–D   Gaussian16 spectra
E–F   MACE4IR spectra
G–H   Chemprop-IR spectra
I–J   HARMONY spectra

The molecular structures serve only as column identifiers and are not
assigned panel letters.
"""

from pathlib import Path
import json
import os
import pickle
import sys
import matplotlib as mpl

# ---------------------------------------------------------------------
# Project setup must precede project-specific / matplotlib imports.
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle, Patch
from matplotlib.ticker import FormatStrFormatter
from rdkit import Chem
from rdkit.Chem import Draw
from scipy.signal import savgol_filter

from publication.plotting.style import (
    HARMONET_COLOR, IR_COLOR, RAMAN_COLOR, GRAPH_COLOR, TEXT_COLOR,
    EXPERIMENT_COLOR, METHOD_COLORS, GRID_COLOR,
    apply_manuscript_style, add_panel_label, create_panel_grid,
    panel_grid_size, save_main_figure, apply_main_figure_style,
)
from regression_eval import load_model
from scripts.evaluation.forward_sg14 import get_timing
from scripts.harmospec.benchmark_specgnn_metadata_latency import build_single_graph
from scripts.harmospec.summarize_gas_ir_accuracy import spectrum_cosine

from matplotlib import font_manager

# =====================================================================
# Configuration
# =====================================================================

FONTS = apply_main_figure_style(ROOT)
torch.set_num_threads(1)

OUTPUT_DIR = ROOT / "publication/generated"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

COHORT_PATH = ROOT / "scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv"
TEST_LMDB_PATH = ROOT / "datasets/harmospec-v3/test.lmdb"

WORKFLOW_DIR = (
    ROOT
    / "results/gas_phase_benchmark/v3_common_45"
    / "harmony_direct_force_workflow"
)

CHEMPROP_INFO_PATH = (
    ROOT
    / "results/gas_phase_benchmark/v3_common_45"
    / "chemprop_latency/latency_summary.json"
)

MACE_ROOT = ROOT / "md_runs/gas_ir_mace4ir_single_full"

DETANET_ROOT = (
    ROOT
    / "md_runs/gas_ir_detanet_selftrained_benchmark/runs"
)

PASGEN_PATH = (
    ROOT
    / "results/harmospec-v3/external_baselines"
    / "harmospec-v3-external-baselines/test"
    / "pasgen_ir_raman/2026-08-31-11-57-e8b93b"
    / "epoch31_exp_ir_per_sample.csv"
)

EFFICIENCY_SUMMARY_PATH = OUTPUT_DIR / "figure4_efficiency_summary.csv"

MACE_FREQUENCY_SCALE = 0.965
BOOTSTRAP_SEED = 624
N_BOOTSTRAP = 10_000

# Temporarily omit Spec2Spec from the main-text comparison; retain its audit.
INCLUDE_SPEC2SPEC = False

METHODS = ["Gaussian16", "MACE4IR", "Chemprop-IR", "HARMONY"]

METHOD_MARKERS = {
    "Gaussian16": "o",
    "DetaNet": "v",
    "SpecGNN": "^",
    "Chemprop-IR": "D",
    "MACE4IR": "p",
    "DetaNet-MD": "h",
    "HARMONY": "*",
    "Spec2Spec": "s",
}

FAMILY_COLORS = {
    "Harmonic": METHOD_COLORS["Gaussian16"],
    "MLMD": METHOD_COLORS["MACE4IR"],
    "End-to-end": GRAPH_COLOR,
    "Harmonic-anchored": METHOD_COLORS["HARMONY"],
}


SEAM_CACHE = ROOT / "results/harmonet_seam_final/predictions_exp_ir_epoch99.npz"
SELECTED_RECORD_IDS = [268, 563]

# =====================================================================
# General utilities
# =====================================================================

def read_json(path):
    return json.loads(Path(path).read_text())


def load_npz(path):
    """Load an NPZ into memory and close the underlying file."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def normalize_spectrum(values, mask):
    """Non-negative min–max normalization within the valid region."""
    values = np.clip(np.asarray(values, dtype=float), 0, None).copy()
    values -= values[mask].min()
    values /= max(values[mask].max(), 1e-12)
    values[~mask] = np.nan
    return values


def clean_sparse_spectrum(frequencies, intensities):
    """Clean, sort, and de-duplicate sparse spectral data."""
    frequencies = np.asarray(frequencies, dtype=float).reshape(-1)
    intensities = np.asarray(intensities, dtype=float).squeeze()

    if intensities.ndim != 1:
        intensities = intensities.reshape(intensities.shape[0], -1).sum(axis=-1)

    finite = np.isfinite(frequencies) & np.isfinite(intensities)
    frequencies = frequencies[finite]
    intensities = np.clip(intensities[finite], 0, None)

    order = np.argsort(frequencies)
    frequencies = frequencies[order]
    intensities = intensities[order]

    frequencies, unique_idx = np.unique(frequencies, return_index=True)
    intensities = intensities[unique_idx]

    return frequencies, intensities


def bootstrap_mean_ci(values, rng, n_bootstrap=N_BOOTSTRAP):
    """95% molecule-bootstrap confidence interval of the mean."""
    values = np.asarray(values, dtype=float)
    samples = values[
        rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    ].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


# =====================================================================
# Tight ellipses for panel A
# =====================================================================

def data_to_axes_coordinates(ax, point):
    """
    Convert data coordinates to axes-fraction coordinates.

    Fitting ellipses in axes coordinates is important because panel A
    uses a logarithmic x axis.
    """
    display_xy = ax.transData.transform(point)
    return np.asarray(ax.transAxes.inverted().transform(display_xy))


def add_tight_family_ellipse(
    ax,
    points,
    label,
    color,
    major_padding=0.030,
    minor_padding=0.018,
    min_major_radius=0.050,
    min_minor_radius=0.025,
    label_gap=0.1,
    label_direction="normal",
    label_offset=(0.0, 0.0),
):
    """
    Draw a tight PCA-aligned ellipse around a family of methods.

    The ellipse is fitted to the actual plotted points in axes
    coordinates, so it naturally becomes elongated along their main
    direction instead of enclosing a large empty region.
    """
    points_axes = np.vstack([
        data_to_axes_coordinates(ax, point)
        for point in points
    ])

    center = points_axes.mean(axis=0)
    centered = points_axes - center

    if len(points_axes) >= 2:
        covariance = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(covariance)
        major_vector = eigvecs[:, np.argmax(eigvals)]
    else:
        major_vector = np.array([1.0, 0.0])

    if major_vector[0] < 0:
        major_vector *= -1

    minor_vector = np.array([-major_vector[1], major_vector[0]])

    major_projection = centered @ major_vector
    minor_projection = centered @ minor_vector

    major_radius = max(
        np.abs(major_projection).max() + major_padding,
        min_major_radius,
    )
    minor_radius = max(
        np.abs(minor_projection).max() + minor_padding,
        min_minor_radius,
    )

    angle = np.degrees(np.arctan2(major_vector[1], major_vector[0]))

    ellipse_kwargs = dict(
        xy=center,
        width=2 * major_radius,
        height=2 * minor_radius,
        angle=angle,
        transform=ax.transAxes,
    )

    ax.add_patch(Ellipse(
        **ellipse_kwargs,
        facecolor=color,
        edgecolor="none",
        alpha=0.025,
        zorder=0,
    ))

    ax.add_patch(Ellipse(
        **ellipse_kwargs,
        facecolor="none",
        edgecolor=color,
        linewidth=1.15,
        alpha=0.72,
        zorder=1,
    ))

    if not label:
        return
    # Put the family label just outside the upper side of the ellipse.
    if label_direction == "vertical":
        # Vertical half-extent of the rotated ellipse
        theta = np.radians(angle)
        vertical_radius = np.sqrt(
            (major_radius * np.sin(theta))**2
            + (minor_radius * np.cos(theta))**2
        )

        label_xy = center + np.array([
            0.0,
            vertical_radius + label_gap,
        ])

    else:
        direction = minor_vector.copy()

        if direction[1] < 0:
            direction *= -1

        label_xy = center + direction * (minor_radius + label_gap)

    label_xy += np.asarray(label_offset)

    ax.text(
        *label_xy, label,
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=FONTS["annotation"], fontweight="normal",
        color=color, zorder=5,
    )


# =====================================================================
# Main 45-molecule data
# =====================================================================

def load_main_inputs():
    cohort = pd.read_csv(COHORT_PATH)
    workflow = load_npz(WORKFLOW_DIR / "spectra.npz")
    timing = read_json(WORKFLOW_DIR / "summary.json")
    chemprop_info = read_json(CHEMPROP_INFO_PATH)

    chemprop_model = load_model(
        chemprop_info["checkpoint"],
        torch.device("cpu"),
    ).eval()

    return cohort, workflow, timing, chemprop_info, chemprop_model


def build_45_molecule_dataset(cohort, workflow, chemprop_info, chemprop_model):
    """
    Construct predictions, metrics, and normalized spectra for the fixed
    45-molecule gas-phase IR panel.
    """
    x = workflow["wavenumber_cm1"]
    # One prediction per record for all four panels, including the two examples.
    with np.load(SEAM_CACHE) as saved:
        index = pd.Index(saved["sample_index"])
        positions = index.get_indexer(cohort.record_index)
        if not index.is_unique or (positions < 0).any() or not cohort.record_index.is_unique:
            raise ValueError("Missing or duplicate gas-panel predictions")
        panel = cohort.panel_index.to_numpy()
        np.testing.assert_array_equal(panel, workflow["panel_index"])
        np.testing.assert_array_equal(saved["mask"][positions], workflow["mask"])
        np.testing.assert_allclose(saved["target"][positions], workflow["target_ir"], equal_nan=True)
        seam_ir = np.maximum(savgol_filter(saved["pred"][positions].astype(float), 14, 3), 0)

    panel_positions = {
        int(panel_index): position
        for position, panel_index in enumerate(workflow["panel_index"])
    }
    assert len(panel_positions) == len(workflow["panel_index"])

    rows = []
    spectra = []

    with lmdb.open(
        str(TEST_LMDB_PATH),
        subdir=False,
        readonly=True,
        lock=False,
    ) as env:
        with env.begin() as txn:
            for panel_row in cohort.itertuples(index=False):
                raw_record = txn.get(str(panel_row.record_index).encode())
                if raw_record is None:
                    raise KeyError(f"Missing LMDB record {panel_row.record_index}")

                record = pickle.loads(raw_record)

                assert record["experimental_id"] == panel_row.experimental_id

                position = panel_positions[int(panel_row.panel_index)]
                target = workflow["target_ir"][position].astype(float)

                assert np.allclose(
                    target,
                    record["experimental_spectrum"],
                    equal_nan=True,
                )

                # -----------------------------------------------------
                # MACE4IR
                # -----------------------------------------------------

                mace_path = (
                    MACE_ROOT
                    / panel_row.sample_id
                    / "official_mace_mlmd_ir.npz"
                )

                with np.load(mace_path) as mace_npz:
                    assert np.allclose(
                        mace_npz["experimental_ir"],
                        target,
                        equal_nan=True,
                    )
                    mace_frequency = mace_npz["frequency_raw_cm1"]
                    mace_intensity = mace_npz["intensity_raw"]

                mace_frequency, mace_intensity = clean_sparse_spectrum(
                    mace_frequency,
                    mace_intensity,
                )

                mace_frequency *= MACE_FREQUENCY_SCALE
                mace_prediction = np.interp(
                    x,
                    mace_frequency,
                    mace_intensity,
                    left=0,
                    right=0,
                )

                # -----------------------------------------------------
                # Chemprop-IR
                # -----------------------------------------------------

                with torch.inference_mode():
                    batch = build_single_graph(
                        record,
                        chemprop_info["chemprop_phase_scaler"],
                    )
                    chemprop_prediction = (
                        chemprop_model(batch, return_loss=False)["hidden_states"]
                        .clamp_min(0)
                        .numpy()
                        .reshape(-1)
                    )

                # -----------------------------------------------------
                # All four prediction routes
                # -----------------------------------------------------

                predictions = {
                    "Gaussian16": record["harmonic_spectrum"],
                    "MACE4IR": mace_prediction,
                    "Chemprop-IR": chemprop_prediction,
                    "HARMONY": seam_ir[position],
                }

                valid_mask = (
                    workflow["mask"][position].astype(bool)
                    & np.isfinite(target)
                )

                for prediction in predictions.values():
                    valid_mask &= np.isfinite(prediction)

                assert x[valid_mask].min() >= mace_frequency.min()
                assert x[valid_mask].max() <= mace_frequency.max()

                result = {
                    "panel_index": panel_row.panel_index,
                    "record_index": panel_row.record_index,
                    "sample_id": panel_row.sample_id,
                    "smiles": record["canonical_smiles"],
                }

                normalized = {
                    "Experiment": normalize_spectrum(target, valid_mask)
                }

                for method in METHODS:
                    values = np.asarray(predictions[method], dtype=float)

                    result[method] = spectrum_cosine(
                        values,
                        target,
                        valid_mask,
                    )

                    result[f"{method}_pearson"] = float(np.corrcoef(
                        np.clip(values[valid_mask], 0, None),
                        np.clip(target[valid_mask], 0, None),
                    )[0, 1])

                    normalized[method] = normalize_spectrum(
                        values,
                        valid_mask,
                    )

                rows.append(result)
                spectra.append(normalized)

    metrics = pd.DataFrame(rows)

    assert len(metrics) == 45
    assert metrics["panel_index"].is_unique

    metrics["gain_dft"] = metrics["HARMONY"] - metrics["Gaussian16"]
    metrics["gain_best_comparator"] = (
        metrics["HARMONY"] - metrics[METHODS[:-1]].max(axis=1)
    )

    metrics.to_csv(
        OUTPUT_DIR / "panel45_cases_metrics_sg14.csv",
        index=False,
    )

    return metrics, spectra, x


# =====================================================================
# Efficiency / external baselines
# =====================================================================

def load_efficiency_data(timing, chemprop_info):
    summary = pd.read_csv(EFFICIENCY_SUMMARY_PATH)
    summary = summary[
        summary["section"] == "gas_ir_pareto"
    ].set_index("method")

    method_times = {
        "Gaussian16": summary.loc[
            "Harmonic DFT",
            "seconds_per_molecule_both_modalities",
        ],
        "MACE4IR": summary.loc[
            "MACE4IR ×0.965",
            "seconds_per_molecule_both_modalities",
        ],
        "Chemprop-IR": chemprop_info[
            "components"
        ]["end_to_end_seconds"]["mean_seconds"],
        "HARMONY": timing[
            "timing_seconds"
        ]["end_to_end_seconds"]["mean"],
    }

    seam_time = get_timing(panel=True)
    if np.isfinite(seam_time):
        method_times["HARMONY"] = seam_time
    return summary, method_times


def detanet_frequency_correction(frequencies):
    """Exploratory high-frequency-only DetaNet correction."""
    u = np.clip((frequencies - 1800) / 400, 0, 1)
    corrected = frequencies * (1 - 0.035 * u**2 * (3 - 2 * u))

    assert np.all(np.diff(corrected) > 0)
    return corrected


def load_detanet_results(cohort):
    rows = []

    for panel_row in cohort.itertuples(index=False):
        run_dir = DETANET_ROOT / panel_row.sample_id
        metrics_path = run_dir / "metrics.json"

        if not metrics_path.exists():
            continue

        metadata = read_json(metrics_path)

        assert metadata["trajectory_qc_pass"]
        assert metadata["mlmd_backend"] == "detanet-selftrained"

        with np.load(run_dir / "ir_1024.npz") as data:
            grid = data["frequency_cm1"].astype(float)
            target = data["experimental_ir"].astype(float)
            mask_key = "valid_mask" if "valid_mask" in data else "mask"
            valid_mask = data[mask_key].astype(bool)

        with np.load(run_dir / "ir.npz") as data:
            frequencies = data["frequencies_cm"]
            intensities = data["intensities"]

        frequencies, intensities = clean_sparse_spectrum(
            frequencies,
            intensities,
        )

        corrected_frequency = detanet_frequency_correction(frequencies)

        prediction = np.interp(
            grid,
            corrected_frequency,
            intensities,
            left=0,
            right=0,
        )

        rows.append({
            "panel_index": panel_row.panel_index,
            "cosine": spectrum_cosine(prediction, target, valid_mask),
            "seconds": metadata["from_2d_model_warm_seconds"],
        })

    detanet = pd.DataFrame(rows)

    assert len(detanet) == 44

    detanet.to_csv(
        OUTPUT_DIR / "panel45_detanet_high_only.csv",
        index=False,
    )

    return detanet


def load_pasgen_results(cohort):
    """
    Retained as an audit table and for alternative-case analysis.
    PASGeN is not plotted in the final figure.
    """
    pasgen = pd.read_csv(PASGEN_PATH)

    panel = cohort.merge(
        pasgen[["experimental_id", "cosine"]],
        on="experimental_id",
        validate="one_to_one",
    )

    assert len(panel) == 45
    assert np.isfinite(panel["cosine"]).all()

    panel.to_csv(
        OUTPUT_DIR / "panel45_pasgen_accuracy.csv",
        index=False,
    )

    return panel


# =====================================================================
# Selected examples and panel-A overview
# =====================================================================

def get_selected_indices(metrics):
    indices = []

    for record_id in SELECTED_RECORD_IDS:
        matches = metrics.index[
            metrics["record_index"] == record_id
        ].tolist()

        if len(matches) != 1:
            raise ValueError(
                f"Expected one record with record_index={record_id}, "
                f"found {len(matches)}."
            )

        indices.append(matches[0])

    # Both displayed examples must remain HARMONY improvement cases.
    assert all(
        metrics.loc[idx, "HARMONY"]
        > metrics.loc[idx, METHODS[:-1]].max()
        for idx in indices
    )

    selected = metrics.loc[indices].copy()
    selected["selection"] = (
        "Selected chemical example; "
        "HARMONY beats all three comparators"
    )

    selected.to_csv(
        OUTPUT_DIR / "panel45_two_cases_selection_sg14.csv",
        index=False,
    )

    return indices


def build_overview(metrics, efficiency_summary, method_times, detanet):
    overview = [
        {
            "method": "Gaussian16",
            "seconds": method_times["Gaussian16"],
            "cosine": metrics["Gaussian16"].mean(),
            "n": 45,
            "family": "Harmonic",
            "offset": (0, 10),
        },
        {
            "method": "MACE4IR",
            "seconds": method_times["MACE4IR"],
            "cosine": metrics["MACE4IR"].mean(),
            "n": 45,
            "family": "MLMD",
            "offset": (-4, 10),
        },
        {
            "method": "Chemprop-IR",
            "seconds": method_times["Chemprop-IR"],
            "cosine": metrics["Chemprop-IR"].mean(),
            "n": 45,
            "family": "End-to-end",
            "offset": (8, 8),
        },
        {
            "method": "HARMONY",
            "seconds": method_times["HARMONY"],
            "cosine": metrics["HARMONY"].mean(),
            "n": 45,
            "family": "Harmonic-anchored",
            "offset": (0, 11),
        },
        {
            "method": "SpecGNN",
            "seconds": efficiency_summary.loc[
                "SpecGNN Original",
                "seconds_per_molecule_both_modalities",
            ],
            "cosine": efficiency_summary.loc[
                "SpecGNN Original",
                "ir_cosine",
            ],
            "n": 45,
            "family": "End-to-end",
            "offset": (5, -13),
        },
        {
            "method": "DetaNet-MD",
            "seconds": detanet["seconds"].mean(),
            "cosine": detanet["cosine"].mean(),
            "n": 44,
            "family": "MLMD",
            "offset": (0, -18),
        },
    ]

    detanet_harmonic_dir = ROOT / "results/gas_phase_benchmark/v3_common_45/detanet_harmonic_workflow"
    if (detanet_harmonic_dir / "summary.json").is_file():
        with (detanet_harmonic_dir / "summary.json").open() as handle:
            harmonic_summary = json.load(handle)
        harmonic_rows = pd.read_csv(detanet_harmonic_dir / "per_sample.csv")
        assert harmonic_summary["completed_molecules"] == 45
        assert harmonic_summary["failed_molecules"] == 0
        assert harmonic_summary["batch_size"] == 1
        assert harmonic_summary["configuration"]["frequency_scale"] == 0.965
        for task in ("energy_forces", "Hi", "Hij", "dedipole", "depolar"):
            assert "/detanet_grad/" in harmonic_summary["checkpoints"][task]
        assert len(harmonic_rows) == 45
        expected = pd.read_csv(ROOT / "scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv")
        assert set(harmonic_rows["record_index"]) == set(expected["record_index"])
        values = harmonic_rows[["harmonic_workflow_seconds", "eqv3_harmonic_cosine"]]
        assert np.isfinite(values.to_numpy()).all()
        assert (values["harmonic_workflow_seconds"] > 0).all()
        overview.append({
            "method": "DetaNet", "family": "Harmonic", "n": 45,
            "seconds": values["harmonic_workflow_seconds"].mean(),
            # Historical column name; checkpoint provenance is in summary.json.
            "cosine": values["eqv3_harmonic_cosine"].mean(),
            "offset": (0, -16),
        })

    if INCLUDE_SPEC2SPEC:
        spec_dir = ROOT / 'results/gas_phase_benchmark/v3_common_45/spec2spec_workflow'
        spec_accuracy = ROOT / 'results/spec2spec_xtb/full_test/harmospec-v3-xtb-spec2spec-flagged/test/spec2spec/2026-09-20-08-43-7daec4/epoch16_exp_ir_per_sample.csv'
        spec_summary = json.loads((spec_dir / 'summary.json').read_text())
        expected = pd.read_csv(ROOT / 'scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv')
        spec_rows = expected.merge(pd.read_csv(spec_accuracy), on='experimental_id',
                                   validate='one_to_one', suffixes=('_panel', '_eval'))
        spec_times = pd.read_csv(spec_dir / 'latency_per_molecule.csv')
        assert len(spec_rows) == 45 and spec_summary['complete'] and spec_summary['failed_calls'] == 0
        assert (spec_rows.canonical_smiles_panel == spec_rows.canonical_smiles_eval).all()
        assert set(spec_times.record_index) == set(expected.record_index)
        assert spec_rows.checkpoint.map(lambda x: Path(x).resolve() == Path(spec_summary['checkpoint']).resolve()).all()
        assert np.isfinite(spec_rows.cosine).all() and np.isfinite(spec_times.end_to_end_seconds).all()
        spec_rows.to_csv(OUTPUT_DIR / 'panel45_spec2spec_accuracy.csv', index=False)
        overview.append(dict(method='Spec2Spec', family='Harmonic-anchored', n=45,
                             seconds=spec_times.end_to_end_seconds.mean(), cosine=spec_rows.cosine.mean(),
                             offset=(0, -15)))
        (OUTPUT_DIR / 'panel45_spec2spec_provenance.json').write_text(json.dumps(dict(
            accuracy_source=str(spec_accuracy), timing_source=str(spec_dir / 'summary.json'),
            classification='Theory-to-experiment spectral translation; xTB harmonic input + Uni-Mol; not graph-only end-to-end',
            timing_scope=spec_summary['timing_scope'], checkpoint=spec_summary['checkpoint']), indent=2))

    pd.DataFrame(overview).drop(columns="offset").to_csv(
        OUTPUT_DIR / "panel45_all_routes_sg14.csv",
        index=False,
    )

    return overview


# =====================================================================
# Panel A
# =====================================================================

def plot_accuracy_efficiency(ax, overview):
    ax.set(
        xscale="log",
        xlim=(0.0008, 40_000),
        ylim=(0.53, 1.00),
        xlabel="Workflow time per molecule (s)",
        ylabel="Mean cosine similarity",
    )

    ax.set_axisbelow(True)
    ax.grid(alpha=0.14, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    points_by_family = {}

    for point in overview:
        method = point["method"]
        family = point["family"]
        is_harmony = method == "HARMONY"

        ax.scatter(
            point["seconds"], point["cosine"],
            s=400 if is_harmony else 72,
            color=METHOD_COLORS.get(method, FAMILY_COLORS[family]),
            marker=METHOD_MARKERS[method],
            edgecolors="white", linewidths=0.7,
            zorder=4 if is_harmony else 3,
        )

        ax.annotate(
            method,
            (point["seconds"], point["cosine"]),
            xytext=point["offset"],
            textcoords="offset points",
            ha="left" if method == "Chemprop-IR" else "center",
            va="bottom" if point["offset"][1] >= 0 else "top",
            fontsize=FONTS["annotation"],
            fontweight="bold" if is_harmony else "normal",
            color=METHOD_COLORS.get(method, TEXT_COLOR),
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
                boxstyle="square,pad=0.12",
            ),
            zorder=6,
        )

        points_by_family.setdefault(family, []).append(
            (point["seconds"], point["cosine"])
        )

    # Update coordinate transforms before fitting ellipses.
    ax.figure.canvas.draw()

    ellipse_settings = {
        "End-to-end": dict(
            major_padding=0.05,
            minor_padding=0.05,
            min_major_radius=0.035,
            min_minor_radius=0.015,
        ),

        "Harmonic": dict(
            major_padding=0.05,
            minor_padding=0.05,
            min_major_radius=0.035,
            min_minor_radius=0.015,
        ),

        "MLMD": dict(
            major_padding=0.05,
            minor_padding=0.05,
            min_major_radius=0.035,
            min_minor_radius=0.015,

            # MLMD label fixed above the ellipse
            label_direction="vertical",
        ),
    }

    # HARMONY retains the author's no-circle treatment for harmonic anchoring.
    for family in ["End-to-end", "Harmonic", "MLMD"]:
        add_tight_family_ellipse(
            ax,
            points_by_family[family],
            None,
            FAMILY_COLORS[family],
            **ellipse_settings[family],
        )

    ax.legend(handles=[Patch(facecolor=FAMILY_COLORS[key], alpha=.65,
                             label="DFT" if key == "Harmonic" else key)
                       for key in ["End-to-end", "Harmonic", "MLMD"]],
              loc="upper right", frameon=False, fontsize=FONTS["legend"],
              handlelength=1, labelspacing=.35)

    add_panel_label(ax, "A", inside=True)


# =====================================================================
# Panel B
# =====================================================================

def plot_cosine_distribution(ax, metrics):
    """Panel B: cosine-similarity distributions across the 45 molecules."""

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    positions = np.arange(len(METHODS))

    all_values = []

    for i, method in enumerate(METHODS):
        values = metrics[method].to_numpy(dtype=float)
        all_values.append(values)

        color = METHOD_COLORS[method]

        # Individual molecules
        jitter = rng.uniform(-0.11, 0.11, size=len(values))
        ax.scatter(
            values,
            i + jitter,
            s=18,
            color=color,
            alpha=0.38,
            edgecolors="none",
            zorder=2,
        )

        # Horizontal boxplot
        box = ax.boxplot(
            values,
            positions=[i],
            vert=False,
            widths=0.34,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            zorder=3,
        )

        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.16)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.4)

        for median in box["medians"]:
            median.set_color(color)
            median.set_linewidth(2.0)

        for whisker in box["whiskers"]:
            whisker.set_color(color)
            whisker.set_linewidth(1.1)

        for cap in box["caps"]:
            cap.set_color(color)
            cap.set_linewidth(1.1)

    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------

    all_values = np.concatenate(all_values)

    xmin = np.floor((all_values.min() - 0.02) * 20) / 20
    xmin = max(0.0, xmin)

    ax.set_xlim(xmin, 1.01)
    ax.set_ylim(len(METHODS) - 0.5, -0.5)

    ax.set_xlabel("Cosine similarity distribution")
    ax.set_ylabel("")

    # Method identities are shown by legend, not y tick labels
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False)

    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.14, linewidth=0.7)

    ax.spines[["top", "right"]].set_visible(False)

    # ---------------------------------------------------------
    # Legend
    # ---------------------------------------------------------

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="-",
            color=METHOD_COLORS[method],
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor="none",
            linewidth=1.4,
            markersize=6,
            label=method,
        )
        for method in METHODS
    ]

    ax.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=False,
        fontsize=FONTS["legend"],
        handlelength=1.6,
        handletextpad=0.6,
        borderaxespad=0.5,
    )

    add_panel_label(ax, "B", inside=True)


# =====================================================================
# Molecular structures
# =====================================================================

def plot_stacked_spectra(
    ax,
    *,
    x,
    experiment,
    spectrum_set,
    metrics_row,
    panel_label,
):
    """Four vertically offset spectra; structures occupy a separate row."""

    # ---------------------------------------------------------
    # Layout in y direction
    # ---------------------------------------------------------

    offsets = {
        "Gaussian16": 3.3,
        "MACE4IR": 2.2,
        "Chemprop-IR": 1.1,
        "HARMONY": 0.0,
    }

    # Keep a clear label band above each spectrum at the shared panel height.
    amplitude = 0.65

    panel_top = 4.1

    # ---------------------------------------------------------
    # Spectra
    # ---------------------------------------------------------

    for method in METHODS:
        offset = offsets[method]
        color = METHOD_COLORS[method]

        exp = amplitude * experiment + offset
        pred = amplitude * spectrum_set[method] + offset

        # Experiment
        ax.fill_between(
            x,
            offset,
            exp,
            color=EXPERIMENT_COLOR,
            alpha=0.72,
            linewidth=0,
            zorder=1,
        )

        # Prediction
        ax.plot(
            x,
            pred,
            color=color,
            linewidth=1.35,
            zorder=3,
        )

        # Method name
        ax.text(
            0.98,
            offset + 0.8,
            f"{method} (Cos = {metrics_row[method]:.3f}, "
            f"$r$ = {metrics_row[f'{method}_pearson']:.3f})",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="top",
            fontsize=FONTS["annotation"],
            color=color,
            fontweight="bold",
            zorder=6,
        )

    # ---------------------------------------------------------
    # Row separators
    # ---------------------------------------------------------

    for y in [1.1, 2.2, 3.3]:
        ax.axhline(
            y,
            color=GRID_COLOR,
            linewidth=0.6,
            zorder=0,
        )

    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------

    ax.set(
        xlim=(400, 4000),
        ylim=(0, panel_top),
        xticks=[1000, 2000, 3000, 4000],
        yticks=[],
    )

    ax.set_xlabel(
        r"Wavenumber ($\mathrm{cm}^{-1}$)",
    )

    ax.set_ylabel(
        "",
    )

    ax.tick_params(
        axis="y",
        left=False,
    )

    ax.tick_params(
        axis="x",
        labelsize=FONTS["tick"],
        length=3,
    )

    # Now the four spines ARE the panel frame
    for name, spine in ax.spines.items():
        spine.set_visible(name in ("left", "bottom"))

    # add_panel_label(ax, panel_label, inside=True)
    x, y = (.02, 1)
    ax.text(x, y, panel_label, transform=ax.transAxes, ha="left", va="top" ,
            fontsize=mpl.rcParams["figure.titlesize"],
            fontweight="bold",
            color=TEXT_COLOR, clip_on=False, zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", pad=.4))

# =====================================================================
# Final figure
# =====================================================================

def add_composite_panel_frame(
    fig,
    molecule_ax,
    spectrum_ax,
    label,
    pad_x=0.010,
    pad_top=0.008,
    pad_bottom=0.010,
):
    """Frame molecule + stacked spectra as one composite panel."""

    fig.canvas.draw()

    mol_pos = molecule_ax.get_position()
    spec_pos = spectrum_ax.get_position()

    x0 = min(mol_pos.x0, spec_pos.x0) - pad_x
    x1 = max(mol_pos.x1, spec_pos.x1) + pad_x
    y0 = spec_pos.y0 - pad_bottom
    y1 = mol_pos.y1 + pad_top

    # Outer frame
    frame = Rectangle(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        transform=fig.transFigure,
        fill=False,
        edgecolor="#777777",
        linewidth=0.9,
        zorder=30,
        clip_on=False,
    )

    fig.add_artist(frame)

    # C / D next to the molecule, at the upper-left of the composite panel
    fig.text(
        x0 + 0.012,
        mol_pos.y0 + 0.5 * mol_pos.height,
        label,
        ha="left",
        va="center",
        fontsize=FONTS["panel"],
        fontweight="bold",
        color="black",
        zorder=31,
    )



def create_final_figure(
    metrics,
    spectra,
    wavenumbers,
    selected_indices,
    overview,
):
    # Content rows 0/2/4; blank rows 1/3 set the two gaps independently (inches).
    fig, gs = create_panel_grid(
        5, 2, row_heights=[4.5, 1, 1.5, 0.3, 6], row_gap=0,
    )
    gs.update(wspace=0.15)

    # ---------------------------------------------------------
    # A / B
    # ---------------------------------------------------------

    ax_a = fig.add_subplot(gs[0, 0])
    plot_accuracy_efficiency(ax_a, overview)

    ax_b = fig.add_subplot(gs[0, 1])
    plot_cosine_distribution(ax_b, metrics)
    selected_metrics = metrics.loc[selected_indices].copy()
    selected_metrics["harmony_model"] = "seam_epoch99; direct-force FullML; SG(14,3) once"
    selected_metrics.to_csv(OUTPUT_DIR / "panel45_two_cases_seam_metrics_sg14.csv", index=False)

    # ---------------------------------------------------------
    # C / D
    # ---------------------------------------------------------

    for col, idx in enumerate(selected_indices):
        row = metrics.loc[idx]
        spectrum_set = spectra[idx]

        molecule_ax = fig.add_subplot(gs[2, col])
        molecule = Chem.MolFromSmiles(row["smiles"])
        if molecule is None:
            raise ValueError(f"Invalid SMILES: {row['smiles']}")
        molecule_ax.imshow(Draw.MolToImage(molecule, size=(700, 300)))
        molecule_ax.set_axis_off()

        ax = fig.add_subplot(gs[4, col])

        plot_stacked_spectra(
            ax,
            x=wavenumbers,
            experiment=spectrum_set["Experiment"],
            spectrum_set=spectrum_set,
            metrics_row=row,
            panel_label=chr(ord("C") + col),
        )


    # ---------------------------------------------------------
    # Align A/C and B/D
    # ---------------------------------------------------------

    # fig.align_ylabels()


    output_path = OUTPUT_DIR / "fig02_accuracy_efficiency.png"

    save_main_figure(fig, output_path,
                     pdf_path=ROOT / "harmony-manuscript/figures/main/fig02_dl_accuracy.pdf")

    plt.close(fig)
    return output_path



# =====================================================================
# Main
# =====================================================================

def main():
    cohort, workflow, timing, chemprop_info, chemprop_model = (
        load_main_inputs()
    )

    metrics, spectra, wavenumbers = build_45_molecule_dataset(
        cohort,
        workflow,
        chemprop_info,
        chemprop_model,
    )

    efficiency_summary, method_times = load_efficiency_data(
        timing,
        chemprop_info,
    )

    detanet = load_detanet_results(cohort)

    # Retained for auditing / downstream alternative-case analysis.
    load_pasgen_results(cohort)

    selected_indices = get_selected_indices(metrics)

    overview = build_overview(
        metrics,
        efficiency_summary,
        method_times,
        detanet,
    )

    for idx in selected_indices:
        record = metrics.loc[idx, "record_index"]
        pd.DataFrame({"wavenumber": wavenumbers, **spectra[idx]}).to_csv(
            OUTPUT_DIR / f"panel45_case_{record}_sg14.csv", index=False)
    output_path = create_final_figure(
        metrics,
        spectra,
        wavenumbers,
        selected_indices,
        overview,
    )

    print(output_path)


if __name__ == "__main__":
    main()
