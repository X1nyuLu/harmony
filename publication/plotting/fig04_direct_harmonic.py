"""Figure 4: accuracy, frequency fidelity and deployment latency (2 x 2).

A/B: QM9S derivative accuracy/latency; C: QM9S frequency parity.
D: progressive DFT replacement latency on 1,921 HarmoSpec molecules and
route-matched experimental-spectrum cosine on 3,343 IR / 252 Raman records.
Property comparisons, training costs and detailed downstream accuracy are
exported as CSV/LaTeX tables, not additional panels. Historical baseline aggregates
are explicitly marked as not controlled reproductions.
"""

from pathlib import Path
import ast
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from publication.plotting.style import (
    IR_COLOR,
    RAMAN_COLOR,
    BASELINE_COLOR,
    LATENCY_COLOR,
    METHOD_COLORS,
    TEXT_COLOR,
    add_panel_label,
    create_panel_grid,
    save_main_figure,
    apply_main_figure_style,
)

# =====================================================================
# Configuration
# =====================================================================

OUT = ROOT / "publication/generated/direct_harmonic"
OUTPUT_PNG = OUT.parent / "fig04_direct_harmonic.png"
PROPERTY_SOURCE = ROOT / "archive/plotting_20260916/history/scripts/plotting/plot_stage1_summary.py"
FREQUENCY_SOURCE = ROOT / "physical_validation/results/qm9s_direct_parity/frequency_pairs.csv"
MODEL_LABELS = ["DetaNet", "EnviroDetaNet", "XPaiNN", "EqV3-direct"]
PROPERTY_INDICES = [1, 3, 4, 5, 6, 7]
PROPERTY_LABELS = [
    "Polarizability\nderivative",
    "Dipole",
    "Polarizability",
    "Hyperpolarizability",
    "Quadrupole",
    "Octupole",
]
ROUTES = ["dft", "grad", "direct"]
ROUTE_LABELS = {"dft": "DFT", "grad": "Grad-EqV3", "direct": "Direct-EqV3"}
WORKFLOW_LABELS = [
    "DFT baseline",
    "ML frequencies",
    "ML gradient forces",
    "ML direct forces",
    "Direct + SEAM",
]
# Shared blue/gold hues: pale fills in A, opaque lines and labels in B.
COLORS = {"Grad": RAMAN_COLOR, "Direct": METHOD_COLORS["DetaNet"]}
ACCURACY_FILL_ALPHA = .16
SIMILARITY_SERIES = [
    ("exp_ir", "IR cosine", IR_COLOR, "o"),
    ("exp_raman", "Raman cosine", RAMAN_COLOR, "s"),
]
SIMILARITY_LIMITS = (0.88, 0.94)
ROW_HEIGHTS = [4.5, 4.5]
ROW_GAP = 1.7
COLUMN_GAP = 0.25
BOTTOM_MARGIN = 2.0
OUTPUT_PDF = ROOT / "harmony-manuscript/figures/main/fig04_efficiency.pdf"
COST_SOURCE = (
    ROOT / "archive/plotting_20260916/supplement/scripts/plotting/plot_stage1_ablation_tables.py"
)


# =====================================================================
# Loading and validation
# =====================================================================


def load_costs():
    """Read the ten frozen backbone comparisons without executing archived code."""
    source = COST_SOURCE
    wanted = {
        "short_labels",
        "grad_mae",
        "direct_mae",
        "grad_train_h",
        "direct_train_h",
        "grad_infer_s",
        "direct_infer_s",
    }
    values = {}
    for node in ast.parse(source.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            if name in wanted:
                values[name] = ast.literal_eval(node.value)
    assert set(values) == wanted
    frame = pd.DataFrame({key: value for key, value in values.items() if key != "short_labels"})
    frame.insert(0, "configuration", values["short_labels"])
    if len(frame) != 10 or frame.configuration.duplicated().any():
        raise ValueError("Expected ten unique backbone configurations")
    if (
        not np.isfinite(frame.iloc[:, 1:].to_numpy(float)).all()
        or (frame.iloc[:, 1:] <= 0).any().any()
    ):
        raise ValueError("Derivative costs and errors must be positive and finite")
    return values


def load_property_comparison():
    values = None
    for node in ast.parse(PROPERTY_SOURCE.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "all_data":
                values = ast.literal_eval(node.value)
    if values is None:
        raise ValueError("Missing historical property table")
    rows = []
    for index, label in zip(PROPERTY_INDICES, PROPERTY_LABELS):
        baseline = min(v for v in values[index][:3] if v is not None)
        for model, value in zip(MODEL_LABELS, values[index]):
            if value is not None:
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid metric for {model}/{label}")
                rows.append(
                    dict(
                        property=label.replace("\n", " "),
                        model=model,
                        mae=value,
                        best_baseline_mae=baseline,
                        relative_mae=value / baseline,
                    )
                )
    return pd.DataFrame(rows)


def load_pooled_cross_routes(frame):
    if frame.duplicated(["task", "train", "test"]).any() or len(frame) != 18:
        raise ValueError("Cross-route input must contain two complete 3x3 matrices")
    rows, reference_ids = [], {}
    for train in ROUTES:
        for test in ROUTES:
            scores, counts = [], {}
            for task, count in [("exp_ir", 3343), ("exp_raman", 252)]:
                row = frame[(frame.train == train) & (frame.test == test) & (frame.task == task)]
                if len(row) != 1 or int(row.n.iloc[0]) != count:
                    raise ValueError(f"Changed cross-route cohort: {task}/{train}/{test}")
                source = row.source.iloc[0]
                data = pd.read_csv(ROOT / source).sort_values("sample_index")
                if (
                    len(data) != count
                    or data.sample_index.duplicated().any()
                    or not np.isfinite(data.cosine).all()
                ):
                    raise ValueError(f"Invalid per-record cross-route metrics: {source}")
                identity = data[["sample_index", "experimental_id", "canonical_smiles"]].fillna("")
                if task in reference_ids and not identity.equals(reference_ids[task]):
                    raise ValueError(f"Cross-route record identity changed: {source}")
                reference_ids.setdefault(task, identity)
                if not np.isclose(data.cosine.mean(), row.mean_cosine.iloc[0], atol=1e-12, rtol=0):
                    raise ValueError(
                        f"Stored cross-route summary differs from record metrics: {source}"
                    )
                scores.extend(data.cosine.tolist())
                counts[task] = count
            rows.append(
                dict(
                    train=train,
                    test=test,
                    n=len(scores),
                    n_ir=counts["exp_ir"],
                    n_raman=counts["exp_raman"],
                    mean_cosine=float(np.mean(scores)),
                )
            )
    return pd.DataFrame(rows)


def load_progressive():
    frame = pd.read_csv(OUT / "progressive_replacement_sg14.csv")
    expected = {(task, step) for task in ["exp_ir", "exp_raman"] for step in range(1, 6)}
    if (
        len(frame) != 10
        or set(zip(frame.task, frame.step)) != expected
        or not np.isfinite(frame.mean_cosine).all()
        or not np.isfinite(frame.loc[frame.step < 5, "seconds"]).all()
        or not frame.loc[frame.seconds.notna(), "timing_molecules"].eq(1921).all()
        or frame.loc[frame.step == 5, "seconds"].isna().sum() == 1
    ):
        raise ValueError("Changed progressive-replacement cohort")
    timing = frame.groupby("step").seconds.agg(["min", "max"])
    if not np.allclose(timing["min"], timing["max"], atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("IR/Raman report different latencies for the joint workflow")
    latency = timing["min"].to_numpy(float)
    if np.isinf(latency).any() or np.any(latency < 1):
        raise ValueError("Latency bar log-axis floor exceeds a measured latency")
    if not frame.mean_cosine.between(0, 1).all():
        raise ValueError("Experimental-spectrum cosines must lie in [0, 1]")
    if not frame.mean_cosine.between(*SIMILARITY_LIMITS).all():
        raise ValueError("A measured cosine lies outside the configured similarity axis")
    return frame


def load_frequencies():
    pairs = pd.read_csv(FREQUENCY_SOURCE)
    if (
        pairs.sample_index.nunique() != 6491
        or not np.isfinite(pairs[["target_frequency_cm1", "pred_frequency_cm1"]]).all().all()
    ):
        raise ValueError("Invalid frequency pairs or changed QM9S cohort")
    return pairs


def load_main_inputs():
    """Read and validate inputs without writing tables or creating figures."""
    data = load_costs()
    properties = load_property_comparison()
    cross = pd.read_csv(OUT / "cross_route_means_sg14.csv")
    pooled = load_pooled_cross_routes(cross)
    progressive = load_progressive()
    pairs = load_frequencies()
    return dict(
        costs=data,
        properties=properties,
        cross=cross,
        pooled=pooled,
        progressive=progressive,
        frequencies=pairs,
    )


# =====================================================================
# Panel rendering
# =====================================================================


def plot_accuracy(ax, data, fonts):
    x = np.arange(len(data["short_labels"]))
    for values, offset, label in [
        (data["grad_mae"], -0.18, "Grad"),
        (data["direct_mae"], 0.18, "Direct"),
    ]:
        color = COLORS[label]
        values = np.asarray(values) * 1000
        ax.bar(x + offset, values, width=0.36,
               color=to_rgba(color, ACCURACY_FILL_ALPHA), edgecolor=color,
               linewidth=1.2, label=label)
        for xx, value in zip(x + offset, values):
            ax.annotate(
                f"{value:.1f}",
                (xx, value),
                xytext=(-3 if offset < 0 else 3, 4),
                textcoords="offset points",
                ha="center",
                fontsize=fonts["value"],
                color=color,
                rotation=90,
                va="bottom",
            )
    ax.set(yscale="log", ylim=(2, 400), ylabel="Mean absolute error (mD)")
    ax.legend(frameon=False)


def plot_inference_latency(ax, data, fonts):
    x = np.arange(len(data["short_labels"]))
    for key, marker, label in [("grad_infer_s", "o", "Grad"), ("direct_infer_s", "s", "Direct")]:
        color = COLORS[label]
        values = np.asarray(data[key]) * 1000
        ax.plot(x, values, color=color, marker=marker, lw=1.8, label=label)
        for xx, value in zip(x, values):
            ax.annotate(
                f"{value:.1f}",
                (xx, value),
                xytext=(0, 6 if label == "Grad" else -13),
                textcoords="offset points",
                ha="center",
                fontsize=fonts["value"],
                color=color,
            )
    ax.set(ylabel="Latency (ms / molecule)", ylim=(-0.6, 18), yticks=np.arange(0, 19, 2))
    ax.legend(frameon=False, loc="upper right")


def plot_frequency_parity(ax, pairs, fonts):
    target = pairs.target_frequency_cm1.to_numpy(float)
    prediction = pairs.pred_frequency_cm1.to_numpy(float)
    limits = [min(target.min(), prediction.min()) - 30, max(target.max(), prediction.max()) + 30]
    ax.scatter(target, prediction, s=2, alpha=0.16, color=IR_COLOR, edgecolors="none")
    ax.plot(limits, limits, ls="--", color=".35", lw=1)
    errors = pairs.assign(
        abs_error=np.abs(prediction - target), squared_error=(prediction - target) ** 2
    )
    per_molecule = errors.groupby("sample_index")[["abs_error", "squared_error"]].mean()
    ax.text(
        0.04,
        0.86,
        f"MAE {per_molecule.abs_error.mean():.3f} cm$^{{-1}}$\nRMSE {np.sqrt(per_molecule.squared_error).mean():.3f} cm$^{{-1}}$",
        transform=ax.transAxes,
        va="top",
        fontsize=fonts["annotation"],
    )
    ax.set(
        xlim=limits,
        ylim=limits,
        xlabel="DFT frequency (cm$^{-1}$)",
        ylabel="Predicted frequency (cm$^{-1}$)",
    )
    ax.spines[["top", "right"]].set_visible(False)


def plot_workflow_tradeoff(ax, frame, fonts):
    """Keep deployment latency and route-matched accuracy on separate y axes."""
    latency = frame.groupby("step").seconds.first().sort_index().to_numpy(float)
    x = np.arange(len(WORKFLOW_LABELS))
    measured = np.isfinite(latency)
    bars = ax.bar(
        x[measured],
        latency[measured] - 1,
        bottom=1,
        width=0.57,
        color=LATENCY_COLOR,
        alpha=0.6,
        label="Latency",
        zorder=3,
    )
    for xx, value in zip(x[measured], latency[measured]):
        ax.annotate(
            f"{value:,.0f} s" if value >= 100 else f"{value:.1f} s",
            (xx, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=fonts["annotation"],
        )
    display_labels = [label.replace("\n", " ") for label in WORKFLOW_LABELS]
    ax.set(
        yscale="log",
        ylim=(1, 10000),
        xlim=(-0.5, len(x) - 0.5),
        xticks=x,
        xticklabels=display_labels,
        xlabel="",
        ylabel="Mean latency (s / molecule)",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="center",
        multialignment="center",
    )
    similarity_ax = ax.twinx()
    similarity_ax.set(
        ylabel="Cosine similarity", ylim=SIMILARITY_LIMITS, yticks=[0.88, 0.90, 0.92, 0.94]
    )
    similarity_ax.spines[["top", "left", "bottom"]].set_visible(False)
    similarity_ax.spines["right"].set_visible(True)
    handles = [bars]
    for task, label, color, marker in SIMILARITY_SERIES:
        values = frame[frame.task == task].sort_values("step").mean_cosine.to_numpy(float)
        (line,) = similarity_ax.plot(
            x, values, color=color, marker=marker, lw=1.8, markersize=5, label=label
        )
        handles.append(line)
        for xx, value in zip(x, values):
            similarity_ax.annotate(
                f"{value:.3f}",
                (xx, value),
                xytext=(0, 8 if task == "exp_ir" else -19),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=fonts["value"],
            )
    similarity_ax.legend(handles=handles, loc="upper right", fontsize=fonts["value"], frameon=False)
    return similarity_ax


# =====================================================================
# Final figure
# =====================================================================


def create_final_figure(data, pairs, progressive, fonts):
    # Fig. 2 column spacing; extra row clearance for rotated model names.
    fig, grid = create_panel_grid(2, 2, row_heights=ROW_HEIGHTS, row_gap=ROW_GAP)
    # Reserve 2 inches below the axes for single-line, rotated workflow labels.
    grid.update(wspace=COLUMN_GAP, bottom=BOTTOM_MARGIN / fig.get_figheight())
    axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(2)]
    plot_accuracy(axes[0], data, fonts)
    plot_inference_latency(axes[1], data, fonts)
    plot_frequency_parity(axes[2], pairs, fonts)
    plot_workflow_tradeoff(axes[3], progressive, fonts)
    x = np.arange(len(data["short_labels"]))
    for ax in axes[:2]:
        ax.set_xticks(x, data["short_labels"], rotation=45, ha="right", fontsize=fonts["tick"])
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
    for ax, letter in zip(axes, "ABCD"):
        add_panel_label(ax, letter, inside=True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


# =====================================================================
# Supplementary tables and audit exports
# =====================================================================


def write_latex_table(path, caption, label, headers, rows):
    """Write a booktabs fragment; cells are deliberately supplied as LaTeX."""
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}\\label{{{label}}}",
        r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"Wrong number of cells in {path.name}")
        lines.append(" & ".join(map(str, row)) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n")


def export_tables(data, properties, cross, pooled, progressive):
    """Preserve metrics removed from the figure in auditable CSV/TeX tables."""
    directory = OUT / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    costs = pd.DataFrame({key: value for key, value in data.items() if key != "short_labels"})
    costs.insert(0, "configuration", data["short_labels"])
    costs.to_csv(OUT / "dipole_derivative_costs.csv", index=False)
    costs["training_cost_ratio"] = costs.grad_train_h / costs.direct_train_h
    costs.to_csv(directory / "training_costs.csv", index=False)
    write_latex_table(
        directory / "training_costs.tex",
        "Recorded dipole-derivative training costs on QM9S. Ratios compare "
        "the tested protocols, not equal-accuracy models.",
        "si-tab:fig4-training-costs",
        ["Configuration", "Grad (GPU h)", "Direct (GPU h)", "Grad/Direct"],
        [
            [
                r.configuration,
                f"{r.grad_train_h:.2f}",
                f"{r.direct_train_h:.2f}",
                f"{r.training_cost_ratio:.2f}",
            ]
            for r in costs.itertuples()
        ],
    )

    labels = [v.replace("\n", " ") for v in PROPERTY_LABELS]
    comparison = properties.pivot(index="property", columns="model", values="mae").reindex(
        index=labels, columns=MODEL_LABELS
    )
    comparison.to_csv(directory / "qm9s_property_mae.csv", index_label="property")
    write_latex_table(
        directory / "qm9s_property_mae.tex",
        "Historical QM9S multi-property MAEs, in the original reporting units. "
        "External baseline units, splits and protocols require source verification; "
        "these are not controlled reproductions. Missing values are not imputed. "
        "Hessian aggregates are omitted because their reporting convention is ambiguous.",
        "si-tab:fig4-qm9s-properties",
        ["Property"] + MODEL_LABELS,
        [
            [prop] + ["---" if pd.isna(v) else f"{v:.6f}" for v in comparison.loc[prop]]
            for prop in labels
        ],
    )

    cross_table = pooled.merge(
        cross[cross.task == "exp_ir"][["train", "test", "mean_cosine"]].rename(
            columns={"mean_cosine": "ir_cosine"}
        ),
        on=["train", "test"],
        validate="one_to_one",
    )
    cross_table = cross_table.merge(
        cross[cross.task == "exp_raman"][["train", "test", "mean_cosine"]].rename(
            columns={"mean_cosine": "raman_cosine"}
        ),
        on=["train", "test"],
        validate="one_to_one",
    )
    cross_table.to_csv(directory / "cross_route_accuracy.csv", index=False)
    write_latex_table(
        directory / "cross_route_accuracy.tex",
        "Cross-route experimental-spectrum accuracy on the same 3,343 IR and 252 Raman "
        "records. The pooled cosine is the arithmetic mean over all 3,595 records, "
        "not an equal-modality average. Grad and Direct differ in relaxation forces; "
        "both use directly predicted spectroscopic tensors.",
        "si-tab:fig4-cross-route",
        ["Training input", "Test input", "IR cosine", "Raman cosine", "Pooled cosine"],
        [
            [
                ROUTE_LABELS[r.train],
                ROUTE_LABELS[r.test],
                f"{r.ir_cosine:.5f}",
                f"{r.raman_cosine:.5f}",
                f"{r.mean_cosine:.5f}",
            ]
            for r in cross_table.itertuples()
        ],
    )

    routes = progressive.pivot(index="step", columns="task", values="mean_cosine").sort_index()
    routes["latency_seconds"] = progressive.groupby("step").seconds.first()
    routes["route"] = [label.replace("\n", " ") for label in WORKFLOW_LABELS]
    routes["timing_molecules"] = progressive.groupby("step").timing_molecules.first()
    routes.to_csv(directory / "progressive_replacement.csv", index_label="step")
    write_latex_table(
        directory / "progressive_replacement.tex",
        "Progressive replacement of DFT: route-matched experimental-spectrum accuracy "
        "and mean assembled latency. Accuracy uses 3,343 IR and 252 Raman records; "
        "timing uses 1,921 distinct molecules, producing both modalities. "
        "DFT stages use CPU logs and learned stages GPU measurements; "
        "these are deployment costs, not hardware-normalized speedups.",
        "si-tab:fig4-progressive",
        ["Geometry / tensors", "IR cosine", "Raman cosine", "Time (s)"],
        [
            [r.route, f"{r.exp_ir:.5f}", f"{r.exp_raman:.5f}", f"{r.latency_seconds:,.2f}" if pd.notna(r.latency_seconds) else "--"]
            for r in routes.itertuples()
        ],
    )

    from scripts.plotting.plot_qme14s_property_comparison import load_inputs

    qme = load_inputs()
    pd.DataFrame(qme).to_csv(directory / "qme14s_property_mae.csv", index=False)
    units = {"energy": r"eV", "Forces": r"eV\,\AA$^{-1}$", "Dipole": "D", "Polar": r"\AA$^3$"}
    write_latex_table(
        directory / "qme14s_property_mae.tex",
        "Historical QMe14S-SP property MAEs. Original checkpoints, test splits and "
        "units require verification. The DetaNet force aggregate (0.03618) differs "
        "from the separate gradient/direct comparison (0.035621); do not interchange them. "
        "This is not the QMe14S-opt production tensor benchmark.",
        "si-tab:fig4-qme14s-properties",
        ["Property / unit", "DetaNet", "EqV3"],
        [
            [
                f"{r['property']} / {units[r['property']]}",
                f"{r['detanet_mae']:.6f}",
                f"{r['eqv3_mae']:.6f}",
            ]
            for r in qme
        ],
    )
    fragments = [
        "training_costs",
        "qm9s_property_mae",
        "cross_route_accuracy",
        "progressive_replacement",
        "qme14s_property_mae",
    ]
    combined = directory / "fig4_supplementary_tables.tex"
    combined.write_text(
        "% Generated table fragments; requires booktabs and amsmath.\n"
        + "\n".join((directory / f"{name}.tex").read_text() for name in fragments)
    )
    return [str((directory / f"{name}.tex").relative_to(ROOT)) for name in fragments]


def export_audit(inputs):
    """Keep all existing CSV/LaTeX evidence and provenance intact."""
    data, properties = inputs["costs"], inputs["properties"]
    cross, pooled = inputs["cross"], inputs["pooled"]
    progressive = inputs["progressive"]
    pooled.to_csv(OUT / "cross_route_pooled_means.csv", index=False)
    properties.to_csv(OUT / "multi_property_comparison.csv", index=False)
    tables = export_tables(data, properties, cross, pooled, progressive)
    audit = {
        "layout": "2 x 2; D uses latency bars and IR/Raman experimental-cosine curves on twin y axes; no heatmaps or colorbars",
        "panels": {
            "A/B": "QM9S derivative accuracy/latency",
            "C": "QM9S test, 6491 molecules",
            "D": "HarmoSpec joint IR/Raman workflow latency across 1921 molecules; route-matched experimental accuracy on 3343 IR / 252 Raman records",
        },
        "tables": tables,
        "sources": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                PROPERTY_SOURCE,
                FREQUENCY_SOURCE,
                OUT / "cross_route_means_sg14.csv",
                OUT / "progressive_replacement_sg14.csv",
                ROOT / "docs/results.md",
                ROOT
                / "archive/plotting_20260916/supplement/scripts/plotting/plot_stage1_ablation_tables.py",
            ]
        },
        "property_normalization": "Per-property MAE divided by best available non-EqV3 baseline MAE",
        "cross_route_aggregation": "Arithmetic mean of all 3595 per-record cosines; record-weighted, not equal-modality macro mean",
        "latency_axis": "Left log y axis in D; latency bars start at 1 s, not zero",
        "similarity_axis": "Right linear y axis in D, truncated to 0.88--0.94; separate route-matched IR and Raman means, not harmonic fidelity or an unweighted modality average",
        "caveats": [
            "EqV3 does not win hyperpolarizability or octupole; both are retained.",
            "Missing XPaiNN depolar result is not imputed.",
            "Hessian excluded from the property table because historical aggregation is ambiguous.",
            "External baseline units, split and protocol require source audit before publication.",
            "C uses unscaled frequencies and molecule-averaged errors.",
            "D uses HarmoSpec deployment costs, not QM9S tensor-only timings.",
            "DFT CPU versus learned GPU timings are not hardware-normalized speedups.",
            "Accuracy uses the complete 3343 IR / 252 Raman test records, not the 1921-molecule timing cohort.",
            "SG(14,3) applied once to each raw HarmoNet output. Step five uses SEAM epoch99. Only measured latencies are shown.",
        ],
    }
    (OUT / "figure_direct_harmonic_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


# =====================================================================
# Main
# =====================================================================


def main():
    fonts = apply_main_figure_style(ROOT)
    inputs = load_main_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = create_final_figure(inputs["costs"], inputs["frequencies"], inputs["progressive"], fonts)
    save_main_figure(fig, OUTPUT_PNG, pdf_path=OUTPUT_PDF)
    plt.close(fig)
    export_audit(inputs)
    print(OUTPUT_PNG)


if __name__ == "__main__":
    main()
