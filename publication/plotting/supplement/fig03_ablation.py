"""Independent SI figures accompanying Fig. 3.

Run: python -m publication.plotting.supplement.fig03_ablation
The metadata/token statistics use SG(14,3)-smoothed predictions;
the crossed graph/harmonic diagnostic retains its frozen SG(19,4) outputs.
No SI figure is generated as a side effect of rendering the main figure.
"""

from pathlib import Path
import hashlib
import json
import pickle
import os

# Configure Matplotlib before importing pyplot (also works on headless VPSs).
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[3] / ".matplotlib"))

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rdkit import Chem
from rdkit.Chem import Draw
from scipy.signal import savgol_filter

from publication.plotting.fig03_ablation import (
    ROOT,
    OUTPUT_DIR,
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    DPI,
    METADATA_ORDER,
    TOKEN_ORDER,
    MODEL_FACTORIES,
    load_smoothed_ir_predictions,
    summarize_ir_predictions,
)
from publication.plotting.style import (
    GRID_COLOR,
    HARMONET_COLOR,
    IR_COLOR,
    RAMAN_COLOR,
    MUTED_COLOR,
    TEXT_COLOR,
    BASELINE_COLOR,
    apply_main_figure_style,
    apply_manuscript_style,
)


# =====================================================================
# Loading and statistics
# =====================================================================


def load_raman_summaries(results, input_manifest, seed=BOOTSTRAP_SEED):
    """Use the exact IR checkpoint partners and preserve bootstrap seeds."""
    raman_rows, raman_manifest, combined_rows = [], [], []
    raman_reference = None
    trajectory_keys = [
        "specgnn",
        "graph_only_matched",
        "theory",
        "graph_no_theory",
        "matrix",
        "graph_global",
        "all_heavy",
        "phase",
        "preparation",
    ]
    for model_index, model_key in enumerate(trajectory_keys):
        ir_path = Path(input_manifest.set_index("model_key").loc[model_key, "path"])
        raman_path = ir_path.with_name(ir_path.name.replace("exp_ir", "exp_raman"))
        frame = pd.read_csv(raman_path).sort_values("sample_index")
        assert frame["sample_index"].is_unique and np.isfinite(frame["cosine"]).all()
        keys = frame[["sample_index", "record_id"]].reset_index(drop=True)
        if raman_reference is None:
            raman_reference = keys
        assert keys.equals(raman_reference), "Raman records are not paired"
        values = frame["cosine"].to_numpy(float)
        rng = np.random.default_rng(seed + model_index)
        means = np.mean(
            values[rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))], axis=1
        )
        low, high = np.quantile(means, [0.025, 0.975])
        raman_rows.append(
            dict(
                model_key=model_key,
                model_factory=MODEL_FACTORIES[model_key],
                task="exp_raman",
                n=len(values),
                cosine_mean=values.mean(),
                bootstrap_ci_low=low,
                bootstrap_ci_high=high,
            )
        )
        raman_manifest.append(
            dict(model_key=model_key, task="exp_raman", rows=len(frame), path=str(raman_path))
        )
        combined = np.concatenate([results[model_key]["cosine"].to_numpy(float), values])
        assert len(combined) == 3595
        rng = np.random.default_rng(seed + model_index)
        boot = np.array(
            [rng.choice(combined, len(combined), replace=True).mean() for _ in range(N_BOOTSTRAP)]
        )
        combined_low, combined_high = np.quantile(boot, [0.025, 0.975])
        combined_rows.append(
            dict(
                model_key=model_key,
                n=len(combined),
                cosine_mean=combined.mean(),
                bootstrap_ci_low=combined_low,
                bootstrap_ci_high=combined_high,
            )
        )
    raman_summary = pd.DataFrame(raman_rows)
    raman_index = raman_summary.set_index("model_key")
    combined_summary = pd.DataFrame(combined_rows)
    return raman_summary, pd.DataFrame(raman_manifest), combined_summary, raman_reference


def load_metadata_coverage(reference_keys, raman_reference):
    """Count known/inferred fields without treating none as unknown."""
    coverage_rows = []
    with lmdb.open(
        str(ROOT / "datasets/harmospec-v3/test.lmdb"), readonly=True, lock=False, subdir=False
    ) as env:
        with env.begin() as txn:
            for modality, records in [("IR", reference_keys), ("Raman", raman_reference)]:
                counts = {key: 0 for key in METADATA_ORDER}
                inferred_counts = {key: 0 for key in METADATA_ORDER}
                for item in records.itertuples(index=False):
                    record = pickle.loads(txn.get(str(item.sample_index).encode()))
                    assert record["record_id"] == item.record_id
                    availability = record.get("metadata_available", {})
                    inferred = record.get("metadata_inferred", {})
                    for key, fields in [
                        ("phase", ["sample_phase"]),
                        ("preparation", ["preparation"]),
                        ("matrix", ["matrix_high", "matrix_low"]),
                    ]:
                        # Both spectral regions must have known matrix semantics;
                        # explicit 'none' is valid. Canonically inferred values count.
                        known = all(
                            bool(availability.get(field, False))
                            and record.get(field) not in (None, "", "unknown")
                            for field in fields
                        )
                        counts[key] += int(known)
                        inferred_counts[key] += int(
                            known and any(inferred.get(field, False) for field in fields)
                        )
                for key in METADATA_ORDER:
                    coverage_rows.append(
                        dict(
                            modality=modality,
                            field=key,
                            n_total=len(records),
                            n_available=counts[key],
                            n_available_inferred=inferred_counts[key],
                            coverage_percent=100 * counts[key] / len(records),
                        )
                    )
    coverage = pd.DataFrame(coverage_rows)
    return coverage


# =====================================================================
# Independent SI figures
# =====================================================================


def plot_metadata_ablation(summary_index, raman_index, fonts):
    """Ordered metadata additions, separate IR and Raman trajectories."""
    metadata_fig, ax_b = plt.subplots(figsize=(15.6, 8))
    metadata_fig.subplots_adjust(left=0.13, right=0.96, bottom=0.22, top=0.94)
    metadata_point_order = ["theory", *METADATA_ORDER]
    metadata_x = np.arange(len(metadata_point_order))
    metadata_limits = []
    for i, (modality, stats, color) in enumerate(
        [("IR", summary_index, IR_COLOR), ("Raman", raman_index, RAMAN_COLOR)]
    ):
        means = np.array([stats.loc[key, "cosine_mean"] for key in metadata_point_order])
        lows = np.array([stats.loc[key, "bootstrap_ci_low"] for key in metadata_point_order])
        highs = np.array([stats.loc[key, "bootstrap_ci_high"] for key in metadata_point_order])
        xpos = metadata_x + (i - 0.5) * 0.28
        ax_b.errorbar(
            xpos,
            means,
            yerr=np.vstack([means - lows, highs - means]),
            fmt="o-" if modality == "IR" else "s-",
            color=color,
            label=modality,
            markersize=7,
            markeredgecolor="white",
            capsize=3,
            elinewidth=1.3,
            zorder=3,
        )
        for xval, mean, low, high in zip(xpos, means, lows, highs):
            ax_b.text(
                xval,
                low - 0.003 if modality == "IR" else high + 0.003,
                f"{mean:.3f}",
                ha="center",
                va="top" if modality == "IR" else "bottom",
                fontsize=fonts["value"],
                color=color,
            )

        metadata_limits.extend([*lows, *highs])
    ax_b.set_xticks(metadata_x, ["Baseline\n(harmonic)", "+ Phase", "+ Prep.", "+ Matrix"])
    ax_b.set_ylabel("Mean cosine similarity")
    ax_b.set(xlim=(-0.55, 3.55), ylim=(min(metadata_limits) - 0.02, max(metadata_limits) + 0.023))
    ax_b.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax_b.set_axisbelow(True)
    ax_b.legend(frameon=False, loc="lower right", ncol=2)
    ax_b.spines[["top", "right"]].set_visible(False)
    metadata_fig.savefig(OUTPUT_DIR / "supp_metadata_ablation.png", dpi=DPI, bbox_inches=None)
    plt.close(metadata_fig)


def plot_crossed_inputs(fonts):
    """Frozen acid/ester four-way crossing with graph-donor experimental fill."""
    cross_root = ROOT / "results/harmonet_acid_ester_crossing"
    cross_manifest = json.loads((cross_root / "summary.json").read_text())
    cross_specs = pd.read_csv(cross_root / "experiments.csv")
    assert cross_manifest["record_indices"] == [2690, 2034]
    assert cross_manifest["metadata"]["preparation"] == "film"
    assert max(cross_manifest["checks"].values()) < 2e-5
    cross_lookup = {
        (int(r.graph_record), int(r.harmonic_record)): int(r.run_id)
        for r in cross_specs.itertuples()
    }
    assert len(cross_lookup) == 4 and cross_specs.metadata_record.nunique() == 1
    cross_fig, ax_cross = plt.subplots(figsize=(7.8, 7.5))
    cross_fig.subplots_adjust(left=0.10, right=0.98, bottom=0.14, top=0.98)
    cross_metrics = []
    cross_target_colors = [BASELINE_COLOR, RAMAN_COLOR]
    cross_target_alpha = 0.3
    with np.load(cross_root / "spectra.npz") as cross:
        assert list(cross["record_indices"]) == [2690, 2034]
        np.testing.assert_allclose(
            cross["pred_sg"],
            np.maximum(savgol_filter(cross["pred_raw"].astype(float), 19, 4, axis=-1), 0),
            rtol=1e-10,
            atol=1e-12,
        )
        mask = cross["masks"].astype(bool).all(axis=0)
        x = cross["wavenumber"]
        predictions = cross["pred_sg"]
        scale = predictions[cross_lookup[2690, 2690]][mask].max()
        targets = [np.where(mask, t / t[mask].max(), np.nan) for t in cross["targets"]]
        for row, (g, h) in enumerate([(2690, 2690), (2690, 2034), (2034, 2690), (2034, 2034)]):
            offset = (3 - row) * 1.45
            y = predictions[cross_lookup[g, h]]
            target_index = [2690, 2034].index(g)
            ax_cross.fill_between(
                x,
                offset,
                targets[target_index] + offset,
                color=cross_target_colors[target_index],
                alpha=cross_target_alpha,
                linewidth=0,
                zorder=1,
            )
            ax_cross.plot(
                x, np.where(mask, y / scale + offset, np.nan), color=HARMONET_COLOR, lw=1.3
            )
            gi, hi = [2690, 2034].index(g) + 1, [2690, 2034].index(h) + 1
            ax_cross.text(
                0.025,
                offset + 1.06,
                f"G{gi} + H{hi}",
                transform=ax_cross.get_yaxis_transform(),
                va="bottom",
                fontsize=fonts["annotation"],
            )
            scores = []
            for t in cross["targets"]:
                yn, tn = y[mask] - y[mask].min(), t[mask] - t[mask].min()
                scores.append(float(yn @ tn / (np.linalg.norm(yn) * np.linalg.norm(tn))))
            cross_metrics.append(
                dict(
                    graph_record=g,
                    harmonic_record=h,
                    cosine_M1=scores[0],
                    cosine_M2=scores[1],
                    postprocessing="sg19_4",
                )
            )
    ax_cross.set(
        xlim=(400, 4000),
        ylim=(0, 7.15),
        yticks=[],
        xticks=[1000, 2000, 3000, 4000],
        xlabel="Wavenumber (cm$^{-1}$)",
    )
    ax_cross.legend(
        handles=[
            Patch(
                facecolor=cross_target_colors[0],
                alpha=cross_target_alpha,
                edgecolor="none",
                label="M1 exp.",
            ),
            Patch(
                facecolor=cross_target_colors[1],
                alpha=cross_target_alpha,
                edgecolor="none",
                label="M2 exp.",
            ),
            Line2D([], [], color=HARMONET_COLOR, label="HarmoNet"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=fonts["value"],
        handlelength=1.1,
    )
    for j, smiles in enumerate(cross_manifest["smiles"]):
        structure_ax = ax_cross.inset_axes([0.13 + j * 0.23, 0.825, 0.22, 0.10])
        structure_ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(smiles), size=(450, 190)))
        structure_ax.set_axis_off()
        ax_cross.text(
            0.24 + j * 0.23,
            0.965,
            f"M{j+1}",
            transform=ax_cross.transAxes,
            ha="center",
            va="top",
            fontsize=fonts["value"],
        )
    ax_cross.spines[["top", "right"]].set_visible(False)
    cross_fig.savefig(
        OUTPUT_DIR / "supp_graph_harmonic_cross_inputs.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(cross_fig)
    pd.DataFrame(cross_metrics).to_csv(OUTPUT_DIR / "figure3_cross_input_metrics.csv", index=False)
    (OUTPUT_DIR / "figure3_cross_input_provenance.json").write_text(
        json.dumps(
            dict(
                source=str(cross_root),
                summary=cross_manifest,
                spectra_sha256=hashlib.sha256(
                    (cross_root / "spectra.npz").read_bytes()
                ).hexdigest(),
                normalization="Shared M1 full-spectrum prediction peak; each experiment separately full-spectrum peak normalized",
                ordering="Top to bottom G1H1, G1H2, G2H1, G2H2; G=graph, H=harmonic",
                experimental_reference="Graph-donor experiment only: M1 fill for G1; M2 fill for G2; targets unsmoothed",
                caveat="Exploratory selected pair; crossed inputs do not have a physical experimental target",
            ),
            indent=2,
        )
        + "\n"
    )


def plot_graph_token_pooling(summary_index):
    """Historical token-count diagnostic with its independent typography."""
    apply_manuscript_style(ROOT)
    token_fig, ax_d = plt.subplots(figsize=(7, 5), constrained_layout=True)
    token_x = np.arange(len(TOKEN_ORDER))
    token_means = np.array([summary_index.loc[key, "cosine_mean"] for key in TOKEN_ORDER])
    token_lows = np.array([summary_index.loc[key, "bootstrap_ci_low"] for key in TOKEN_ORDER])
    token_highs = np.array([summary_index.loc[key, "bootstrap_ci_high"] for key in TOKEN_ORDER])
    global_mean = summary_index.loc["all_heavy", "cosine_mean"]

    token_colors = ["#9FBAD0"] * len(TOKEN_ORDER)
    token_colors[TOKEN_ORDER.index("tokens4")] = IR_COLOR
    bars = ax_d.bar(
        token_x,
        token_means,
        width=0.66,
        color=token_colors,
        edgecolor="white",
        linewidth=1.0,
        zorder=2,
    )
    ax_d.errorbar(
        token_x,
        token_means,
        yerr=np.vstack([token_means - token_lows, token_highs - token_means]),
        fmt="none",
        ecolor=TEXT_COLOR,
        elinewidth=1.0,
        capsize=3.0,
        zorder=3,
    )
    ax_d.axhline(
        global_mean,
        color=MUTED_COLOR,
        linestyle=(0, (4, 3)),
        linewidth=1.4,
        label=f"All heavy atoms: {global_mean:.3f}",
        zorder=1,
    )

    for bar, value in zip(bars, token_means):
        ax_d.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.00035,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=TEXT_COLOR,
        )

    ax_d.set_xticks(token_x, ["1", "2", "4", "8", "16"])
    ax_d.set_xlabel("Number of pooled graph tokens (K)")
    ax_d.set_ylabel("Mean cosine similarity ↑")
    ax_d.set_title("IR graph-token pooling", loc="left", fontweight="bold", pad=7)
    token_ymin = min(global_mean, token_lows.min()) - 0.0015
    token_ymax = token_highs.max() + 0.0018
    ax_d.set_ylim(token_ymin, token_ymax)
    ax_d.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax_d.set_axisbelow(True)
    ax_d.legend(frameon=False, loc="lower right")
    token_fig.savefig(OUTPUT_DIR / "supp_graph_token_pooling.png", dpi=DPI)
    plt.close(token_fig)


def main():
    """Generate SI figures and their compact evidence, not the main figure."""
    fonts = apply_main_figure_style(ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results, input_manifest, reference_keys = load_smoothed_ir_predictions()
    summary = summarize_ir_predictions(results)
    summary.to_csv(OUTPUT_DIR / "figure3_fusion_sg14_3_summary.csv", index=False)
    input_manifest.to_csv(OUTPUT_DIR / "figure3_fusion_sg14_3_inputs.csv", index=False)
    protocol_path = ROOT / "results/fusion_ablation_sg14_3_v1/manifest.json"
    (OUTPUT_DIR / "figure3_fusion_sg14_3_provenance.json").write_text(
        json.dumps({"source": str(protocol_path), "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                    "protocol": json.loads(protocol_path.read_text())}, indent=2) + "\n")
    raman, raman_manifest, combined, raman_reference = load_raman_summaries(results, input_manifest)
    coverage = load_metadata_coverage(reference_keys, raman_reference)
    raman.to_csv(OUTPUT_DIR / "figure3_ablation_raman_summary.csv", index=False)
    raman_manifest.to_csv(OUTPUT_DIR / "figure3_ablation_raman_inputs.csv", index=False)
    combined.to_csv(OUTPUT_DIR / "figure3_ablation_combined_summary.csv", index=False)
    coverage.to_csv(OUTPUT_DIR / "figure3_metadata_coverage.csv", index=False)
    plot_metadata_ablation(summary.set_index("model_key"), raman.set_index("model_key"), fonts)
    plot_crossed_inputs(fonts)
    plot_graph_token_pooling(summary.set_index("model_key"))
    print(f"SI figures and audit tables: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
