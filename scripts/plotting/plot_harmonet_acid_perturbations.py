"""Visualize fixed-model acid-series interventions.

Use saved diagnostic arrays only. Cross-input cosine matrices are sensitivity
to the row molecule's experimental target, not accuracy on physical hybrids.
Harmonic-shift, metadata and structure overlays use SG(19,4), with raw companions.
Other diagnostic panels retain their explicitly labelled raw/SG conventions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE, EXPERIMENT_COLOR

GROUPS = [[1368, 2894, 2893], [878, 2692, 2693], [1153, 3255]]
METADATA_GROUPS = [[1368, 2894], [878, 2692], [1153, 3255]]
NAMES = ["Cyclohexanecarboxylic acid", "Cyclohexylacetic acid", "3-Cyclohexylpropanoic acid"]
RECORD_CONDITION = {1368: "Gas", 878: "Gas", 1153: "Gas", 2894: "KBr", 2692: "KBr",
                    2893: "CCl4", 2693: "CCl4", 3255: "Film"}
CONDITION_COLORS = dict(zip(["Gas", "KBr", "CCl4", "Film"],
                          [MAIN_PALETTE[k] for k in ["blue", "green", "orange", "gray"]]))
MARKERS = ["o", "s", "^"]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)


def cosine(a, b, mask):
    a, b = a[mask].astype(float), b[mask].astype(float)
    a, b = a-a.min(), b-b.min()
    return float(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)))


def baseline_lookup(specs):
    return dict(zip(specs.loc[specs.kind == "baseline", "base_record"],
                    specs.loc[specs.kind == "baseline", "run_id"]))


def harmonic_overlays(specs, bundle, out, postprocessing="sg19_4"):
    if postprocessing not in {"raw", "sg19_4"}:
        raise ValueError(postprocessing)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.5))
    fig.subplots_adjust(left=.065, right=.98, bottom=.13, top=.86, hspace=.38, wspace=.24)
    wave = bundle["wavenumber"]
    predictions = bundle["pred_sg" if postprocessing == "sg19_4" else "pred_raw"]
    baseline = baseline_lookup(specs)
    ids = list(bundle["record_indices"])
    colors = [MAIN_PALETTE[k] for k in ["blue", "green", "gray", "orange", "red"]]
    for col, idx in enumerate(GROUPS[0]):
        rows = specs[(specs.kind == "harmonic") & (specs.base_record == idx)
                     & (specs.operation == "shift") & (specs.region == "carbonyl")].sort_values("value")
        j = ids.index(idx)
        mask = bundle["masks"][j]
        target = bundle["targets"][j]
        scale = predictions[baseline[idx]].max()
        axes[1, col].fill_between(wave, 0, np.where(mask, target/target[mask].max(), np.nan),
                                 color=EXPERIMENT_COLOR, lw=0)
        for color, row in zip(colors, rows.itertuples()):
            h = bundle["harmonic"][row.run_id]
            axes[0, col].plot(wave, h/h.max(), color=color, lw=1.5)
            axes[1, col].plot(wave, predictions[row.run_id]/scale, color=color, lw=1.5)
        axes[0, col].set_title(f"{RECORD_CONDITION[idx]} · record {idx}", fontsize=12)
        for row in range(2):
            axes[row, col].set(xlim=(1550, 1900), ylim=(0, 1.3),
                               xlabel=r"Wavenumber (cm$^{-1}$)")
            clean(axes[row, col])
    axes[0, 0].set_ylabel("Effective harmonic input")
    axes[1, 0].set_ylabel("Predicted intensity / baseline peak")
    fig.legend([Line2D([], [], color=c) for c in colors],
               [f"{d:+d} cm$^{{-1}}$" for d in [-20, -10, 0, 10, 20]],
               loc="upper center", ncol=5, frameon=False)
    mode_label = "predictions: SG(19, 4)" if postprocessing == "sg19_4" else "raw model outputs"
    fig.text(.5, .94, f"Local harmonic-band shifts · fixed graph and metadata · {mode_label}",
             ha="center", fontsize=12)
    fig.text(.5, .035, "Gray: original experimental spectrum (reference only). "
             "Perturbed inputs have no new experimental target.\n"
             "Harmonic inputs and experiments are not smoothed; predictions share the unperturbed output's full-spectrum peak scale.",
             ha="center", fontsize=10)
    name = "harmonic_shift_overlays.png" if postprocessing == "sg19_4" else "harmonic_shift_overlays_raw.png"
    fig.savefig(out / name, dpi=180)
    plt.close(fig)


def response_curves(metrics, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(left=.1, right=.97, bottom=.12, top=.82, hspace=.4, wspace=.3)
    handles = []
    for g, group in enumerate(GROUPS):
        for idx in group:
            color = CONDITION_COLORS[RECORD_CONDITION[idx]]
            handles.append(Line2D([], [], color=color, marker=MARKERS[g],
                                  label=f"M{g+1} {RECORD_CONDITION[idx]} ({idx})"))
            for col, region in enumerate(["carbonyl", "fingerprint"]):
                for row, operation in enumerate(["shift", "scale"]):
                    for mode, ls in [("raw", "-"), ("sg19_4", ":")]:
                        d = metrics[(metrics.kind == "harmonic") & (metrics.base_record == idx)
                                    & (metrics.operation == operation) & (metrics.region == region)
                                    & (metrics.postprocessing == mode)].sort_values("value")
                        if operation == "shift":
                            x, y = d[region+"_input_centroid_change_cm1"], d[region+"_centroid_change_cm1"]
                        else:
                            x, y = d.value, d[region+"_area_fraction_change"]*100
                        axes[row, col].plot(x, y, color=color, marker=MARKERS[g] if mode == "raw" else None,
                                            ls=ls, lw=1.3, ms=4, alpha=1 if mode == "raw" else .65)
    for col, title in enumerate(["Carbonyl region (1600–1850)", "Fingerprint region (950–1300)"]):
        axes[0, col].set_title(title, fontsize=12)
        axes[0, col].set(xlabel=r"Effective input centroid change (cm$^{-1}$)",
                         ylabel=r"Output centroid change (cm$^{-1}$)")
        axes[1, col].set(xlabel="Local input intensity multiplier (0 = tapered removal)",
                         ylabel="Output band-area fraction change (pp)")
        for row in range(2):
            axes[row, col].axhline(0, color=".7", lw=.6, zorder=0)
            clean(axes[row, col])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995),
               ncol=4, frameon=False, fontsize=10)
    fig.text(.5, .89, "Solid: raw output; dotted: SG(19,4). No per-perturbation output renormalization.",
             ha="center", fontsize=10)
    fig.text(.5, .025, "Exploratory sensitivity, not physical mode tracking. "
             "Area fraction uses the full valid spectrum; peaks are not mode-matched.",
             ha="center", fontsize=10)
    fig.savefig(out / "harmonic_response_curves.png", dpi=180)
    plt.close(fig)


def matrix(ax, values, xlabels, ylabels):
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=10)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=10)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                color="white" if value > .65 else "black", fontsize=12)


def metadata_figure(specs, bundle, out, postprocessing="sg19_4"):
    if postprocessing not in {"raw", "sg19_4"}:
        raise ValueError(postprocessing)
    predictions = bundle["pred_sg" if postprocessing == "sg19_4" else "pred_raw"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.subplots_adjust(left=.08, right=.97, top=.91, bottom=.13, hspace=.6, wspace=.38)
    baseline = baseline_lookup(specs)
    ids = list(bundle["record_indices"])
    wave = bundle["wavenumber"]
    comparison = []
    for col, group in enumerate(METADATA_GROUPS):
        common = np.logical_and.reduce([bundle["masks"][ids.index(idx)] for idx in group])
        for idx in group:
            condition = RECORD_CONDITION[idx]
            color = CONDITION_COLORS[condition]
            y = predictions[baseline[idx]]
            t = bundle["targets"][ids.index(idx)]
            axes[0, col].plot(wave, y/y[common].max(), color=color, lw=1.5, label=condition)
            axes[0, col].plot(wave, np.where(common, t/t[common].max(), np.nan),
                              color=color, lw=1, ls="--")
        axes[0, col].set(title=NAMES[col], xlim=(1550, 1900), ylim=(0, 1.2),
                         xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Peak-normalized intensity")
        axes[0, col].legend(frameon=False, fontsize=9, loc="upper left")
        clean(axes[0, col])
        values = np.array([[cosine(predictions[baseline[a]],
                                   bundle["targets"][ids.index(b)], common)
                            for b in group] for a in group])
        for a, i in enumerate(group):
            for b, j in enumerate(group):
                comparison.append(dict(prediction_condition_record=i, target_condition_record=j,
                                       cosine=values[a,b], common_valid_points=int(common.sum()),
                                       postprocessing=postprocessing))
        matrix(axes[1, col], values, [RECORD_CONDITION[i] for i in group],
               [RECORD_CONDITION[i] for i in group])
        axes[1, col].set(xlabel="Experimental condition", ylabel="Prediction condition")
    fig.text(.5, .98, "Metadata intervention: graph and harmonic fixed within each molecule",
             ha="center", fontsize=13)
    mode_label = "SG(19,4) prediction" if postprocessing == "sg19_4" else "raw prediction"
    fig.text(.5, .03, f"Top: {mode_label} (solid) and unchanged experiment (dashed). "
             "Bottom: full-range cosine, common mask within each molecule; color scale 0–1.\n"
             "KBr and film phase labels remain unknown. Acquisition/source effects are not isolated.",
             ha="center", fontsize=10)
    suffix = "" if postprocessing == "sg19_4" else "_raw"
    fig.savefig(out / f"metadata_response{suffix}.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(comparison).to_csv(out / f"metadata_common_mask_cosines{suffix}.csv", index=False)


def structure_figures(specs, metrics, bundle, out):
    groups = {"gas": [1368, 878, 1153], "kbr": [2894, 2692], "ccl4": [2893, 2693]}
    raw = bundle["pred_raw"]
    wave = bundle["wavenumber"]
    ids = list(bundle["record_indices"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.subplots_adjust(left=.085, right=.98, bottom=.27, top=.83, wspace=.4)
    contrast_rows = []
    for col, (condition, group) in enumerate(groups.items()):
        common = np.logical_and.reduce([bundle["masks"][ids.index(i)] for i in group])
        runs = specs[(specs.kind == "structure") & (specs.condition == condition)]
        lookup = {(r.graph_record, r.harmonic_record): r.run_id for r in runs.itertuples()}
        values = np.array([[cosine(raw[lookup[g,h]], bundle["targets"][ids.index(g)], common)
                            for h in group] for g in group])
        labels = [f"M{i+1} ({idx})" for i, idx in enumerate(group)]
        matrix(axes[col], values, labels, labels)
        axes[col].set(title=condition.upper(), xlabel="Harmonic donor", ylabel="Graph / target molecule")
        for pair in range(len(group)-1):
            a, b = group[pair:pair+2]
            y00, y10 = raw[lookup[a,a]], raw[lookup[b,a]]
            y01, y11 = raw[lookup[a,b]], raw[lookup[b,b]]
            rms = lambda y: float(np.sqrt(np.mean(y[common]**2)))
            contrast_rows.append(dict(condition=condition, molecule_a=a, molecule_b=b,
                graph_only_rms=rms(y10-y00), harmonic_only_rms=rms(y01-y00),
                coherent_change_rms=rms(y11-y00), interaction_rms=rms(y11-y10-y01+y00),
                common_valid_points=int(common.sum())))
    fig.text(.5, .96, "Graph × harmonic donor: full-spectrum cosine to the row molecule's experiment",
             ha="center", fontsize=12)
    fig.text(.5, .04, "Diagonal: consistent molecule inputs. Off-diagonal: deliberately inconsistent diagnostic inputs, "
             "not physical predictions.\nCommon mask within each condition; color scale 0–1. Raw model outputs.",
             ha="center", fontsize=10)
    fig.savefig(out / "structure_cross_input_cosines.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(contrast_rows).to_csv(out / "structure_effects.csv", index=False)

    structure_overlays(specs, bundle, out)
    structure_overlays(specs, bundle, out, postprocessing="raw")


def structure_overlays(specs, bundle, out, postprocessing="sg19_4"):
    """Compare four crossed inputs with the two physically matched experiments."""
    if postprocessing not in {"raw", "sg19_4"}:
        raise ValueError(postprocessing)
    groups = {"Gas": [1368, 878], "KBr": [2894, 2692], "CCl4": [2893, 2693]}
    predictions = bundle["pred_sg" if postprocessing == "sg19_4" else "pred_raw"]
    wave = bundle["wavenumber"]
    ids = list(bundle["record_indices"])
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.subplots_adjust(left=.065, right=.98, bottom=.15, top=.81, hspace=.32, wspace=.22)
    colors = [MAIN_PALETTE[k] for k in ["gray", "green", "blue", "red"]]
    target_colors = [".25", MAIN_PALETTE["orange"]]
    target_styles = ["--", ":"]
    for col, (condition, group) in enumerate(groups.items()):
        a, b = group[:2]
        common = bundle["masks"][ids.index(a)] & bundle["masks"][ids.index(b)]
        runs = specs[(specs.kind == "structure") & (specs.condition == condition.lower())]
        lookup = {(r.graph_record, r.harmonic_record): r.run_id for r in runs.itertuples()}
        scale = predictions[lookup[a,a]][common].max()
        assert np.isfinite(scale) and scale > 0
        for target_id, target_color, target_style in zip(group, target_colors, target_styles):
            target = bundle["targets"][ids.index(target_id)]
            target_scale = target[common].max()
            assert np.isfinite(target[common]).all() and target_scale > 0
            target_y = np.where(common, target / target_scale, np.nan)
            for row in range(2):
                if target_id == a:
                    axes[row, col].fill_between(wave, 0, target_y,
                                               color=EXPERIMENT_COLOR, alpha=.35, lw=0, zorder=0)
                axes[row, col].plot(wave, target_y, color=target_color,
                                   ls=target_style, lw=1.4, zorder=2)
        for color, (g, h) in zip(colors, [(a,a), (b,a), (a,b), (b,b)]):
            for row in range(2):
                axes[row,col].plot(wave, np.where(common,predictions[lookup[g,h]]/scale,np.nan),
                                    lw=1.4, color=color, zorder=3)
        for row, limits in enumerate([(400,4000), (1550,1900)]):
            axes[row,col].set(xlim=limits, ylim=(0,1.35), xlabel=r"Wavenumber (cm$^{-1}$)")
            clean(axes[row,col])
        axes[0,col].set_title(condition, fontsize=12)
    axes[0,0].set_ylabel("Relative intensity")
    axes[1,0].set_ylabel("Relative intensity")
    handles = [Line2D([], [], color=c) for c in colors]
    handles.extend(Line2D([], [], color=c, ls=ls) for c, ls in zip(target_colors, target_styles))
    fig.legend(handles,
               ["M1 graph + harmonic", "Graph only changed", "Harmonic only changed", "M2 graph + harmonic",
                "M1 experiment", "M2 experiment"],
               loc="upper center", ncol=3, frameon=False, fontsize=10)
    mode_label = "SG(19,4) predictions" if postprocessing == "sg19_4" else "raw predictions"
    fig.text(.5,.905,f"M1 → M2: insert one CH2 between the ring and carboxyl group · metadata fixed · {mode_label}",
             ha="center",fontsize=12)
    fig.text(.5,.025,"Predictions share the original prediction's full-range peak scale; each experiment uses its own full-range peak.\n"
             "Experiments are not smoothed. Crossed graph/harmonic inputs have no experimental target.\n"
             "M1: cyclohexanecarboxylic acid; M2: cyclohexylacetic acid.",
             ha="center",fontsize=10)
    suffix = "" if postprocessing == "sg19_4" else "_raw"
    fig.savefig(out / f"structure_cross_input_overlays{suffix}.png",dpi=180)
    plt.close(fig)


def structure_quadrants(specs, bundle, out, groups=None, molecule_names=None):
    """Rows select graph, columns select harmonic; metadata is fixed per figure."""
    if groups is None:
        groups = {"Gas": [1368, 878], "KBr": [2894, 2692], "CCl4": [2893, 2693]}
    if molecule_names is None:
        molecule_names = ["cyclohexanecarboxylic acid", "cyclohexylacetic acid"]
    wave, predictions = bundle["wavenumber"], bundle["pred_sg"]
    ids = list(bundle["record_indices"])
    prediction_color = MAIN_PALETTE["red"]
    target_colors, target_styles = [".25", MAIN_PALETTE["orange"]], ["--", ":"]
    for condition, group in groups.items():
        common = np.logical_and.reduce([bundle["masks"][ids.index(i)] for i in group])
        runs = specs[(specs.kind == "structure") & (specs.condition == condition.lower())]
        lookup = {(r.graph_record, r.harmonic_record): r.run_id for r in runs.itertuples()}
        assert all((g, h) in lookup for g in group for h in group)
        scale = predictions[lookup[group[0], group[0]]][common].max()
        assert np.isfinite(scale) and scale > 0
        targets = []
        for idx in group:
            target = bundle["targets"][ids.index(idx)]
            assert np.isfinite(target[common]).all() and target[common].max() > 0
            targets.append(np.where(common, target / target[common].max(), np.nan))
        ymax = max(1., max(predictions[lookup[g, h]][common].max() / scale
                          for g in group for h in group)) * 1.2
        for suffix, limits in [("", (400, 4000)), ("_carbonyl", (1550, 1900))]:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.subplots_adjust(left=.09, right=.98, bottom=.16, top=.84,
                                hspace=.32, wspace=.22)
            for row, g in enumerate(group):
                for col, h in enumerate(group):
                    ax = axes[row, col]
                    for target, color, ls in zip(targets, target_colors, target_styles):
                        ax.plot(wave, target, color=color, ls=ls, lw=1.4)
                    ax.plot(wave, np.where(common, predictions[lookup[g, h]] / scale, np.nan),
                            color=prediction_color, lw=1.7)
                    ax.set(xlim=limits, ylim=(0, ymax), xlabel=r"Wavenumber (cm$^{-1}$)",
                           ylabel="Relative intensity")
                    ax.text(.025, .96, f"M{row+1} graph + M{col+1} harmonic", transform=ax.transAxes,
                            va="top", fontsize=11)
                    ax.text(.025, .87, "Matched inputs" if row == col else "Crossed inputs: no physical target",
                            transform=ax.transAxes, va="top", fontsize=9, color=".4")
                    clean(ax)
            handles = [Line2D([], [], color=prediction_color, label="Prediction · SG(19,4)")]
            handles.extend(Line2D([], [], color=c, ls=ls, label=f"M{i+1} experiment")
                           for i, (c, ls) in enumerate(zip(target_colors, target_styles)))
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .94),
                       ncol=3, frameon=False, fontsize=10)
            fig.text(.5, .975, f"{condition} · fixed metadata · rows: graph donor · columns: harmonic donor",
                     ha="center", fontsize=12)
            fig.text(.5, .03, f"M1: {molecule_names[0]}; M2: {molecule_names[1]}.\n"
                     "Predictions share the M1 prediction's full-range peak scale; each experiment uses its own full-range peak.\n"
                     "Experiments are unsmoothed references; only diagonal inputs have a matched experimental target.",
                     ha="center", fontsize=9)
            fig.savefig(out / f"structure_quadrants_{condition.lower()}{suffix}.png", dpi=180)
            plt.close(fig)


def interaction_summary(specs, bundle, out):
    """Mixed finite differences: zero for a purely additive metadata template."""
    ids = list(bundle["record_indices"])
    baselines = baseline_lookup(specs)
    rows = []
    for predictions, label in [(bundle["pred_raw"], "raw"), (bundle["pred_sg"], "sg19_4")]:
        for group in GROUPS:
            a = group[0]
            for b in group[1:]:
                common = bundle["masks"][ids.index(a)] & bundle["masks"][ids.index(b)]
                for region in ["carbonyl", "fingerprint"]:
                    for delta in [-20., -10., 10., 20.]:
                        runs = []
                        for idx in [a, b]:
                            selected = specs[(specs.kind == "harmonic") & (specs.base_record == idx)
                                             & (specs.operation == "shift") & (specs.region == region)
                                             & (specs.value == delta)]
                            assert len(selected) == 1
                            runs.append(int(selected.run_id.iloc[0]))
                        da = predictions[runs[0]]-predictions[baselines[a]]
                        db = predictions[runs[1]]-predictions[baselines[b]]
                        rows.append(dict(postprocessing=label, gas_record=a, other_record=b,
                                         region=region, shift_cm1=delta,
                                         mixed_difference_rms=float(np.sqrt(np.mean((da[common]-db[common])**2))),
                                         gas_response_rms=float(np.sqrt(np.mean(da[common]**2))),
                                         other_response_rms=float(np.sqrt(np.mean(db[common]**2)))))
    pd.DataFrame(rows).to_csv(out / "harmonic_metadata_interactions.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/harmonet_acid_perturbations")
    parser.add_argument("--output", type=Path, default=ROOT / "publication/generated/metadata_cases/cyclohexyl_acid_series/perturbations")
    args = parser.parse_args()
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"savefig.bbox": None, "font.size": 11, "axes.titlesize": 12})
    specs = pd.read_csv(args.input / "experiments.csv")
    metrics = pd.read_csv(args.input / "metrics.csv")
    assert np.array_equal(specs.run_id, np.arange(len(specs)))
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.input / "spectra.npz") as bundle:
        assert bundle["pred_raw"].shape[0] == len(specs)
        # Validate the cached one-pass SG output; do not smooth it a second time.
        expected_sg = np.maximum(savgol_filter(bundle["pred_raw"].astype(float),
                                              19, 4, axis=-1, mode="interp"), 0)
        np.testing.assert_allclose(bundle["pred_sg"], expected_sg, rtol=1e-10, atol=1e-12)
        harmonic_overlays(specs, bundle, args.output)
        harmonic_overlays(specs, bundle, args.output, postprocessing="raw")
        response_curves(metrics, args.output)
        metadata_figure(specs, bundle, args.output)
        metadata_figure(specs, bundle, args.output, postprocessing="raw")
        structure_figures(specs, metrics, bundle, args.output)
        structure_quadrants(specs, bundle, args.output)
        interaction_summary(specs, bundle, args.output)
    audit = {"input": str(args.input), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "source_summary_sha256": hashlib.sha256((args.input / "summary.json").read_bytes()).hexdigest(),
             "primary": "Default harmonic-shift, metadata and structure overlays use SG(19,4); raw companions retained",
             "harmonic_shift_overlays.png": "One SG pass: window=19, order=4, mode=interp, nonnegative clamp; no smoothing of inputs/targets",
             "harmonic_shift_overlays_raw.png": "Raw predictions retained as comparison",
             "metadata_response.png": "Cached one-pass SG(19,4) predictions for curves and full-range cosine matrices; experiments unchanged",
             "metadata_response_raw.png": "Raw predictions and raw cosine matrices retained as comparison",
             "metadata_groups": METADATA_GROUPS,
             "structure_cross_input_overlays.png": "Cached one-pass SG(19,4) predictions; unsmoothed M1/M2 experimental references; shared prediction scaling and separate full-range experimental peak normalization on common valid mask",
             "structure_cross_input_overlays_raw.png": "Raw companion with the same experimental references and normalization protocol",
             "structure_quadrants": {"groups": {"gas": [1368, 878], "kbr": [2894, 2692], "ccl4": [2893, 2693]},
                                     "rows": "graph donor", "columns": "harmonic donor", "predictions": "cached SG(19,4)",
                                     "normalization": "same as structure_cross_input_overlays.png", "views": ["full", "carbonyl"]},
             "other_panels": "Unchanged: raw outputs, with SG dotted lines in harmonic_response_curves"}
    (args.output / "plot_provenance.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(args.output)


if __name__ == "__main__":
    main()
