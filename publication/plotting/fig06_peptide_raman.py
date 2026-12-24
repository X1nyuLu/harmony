"""Peptide Raman preview, five held-out folds with SG(14,3) model outputs.

A shows adaptation by measurement condition. B compares experimental
pair similarity, a training mean-spectrum baseline and HarmoNet by length.
C shows deviations from the training mean for three high-gain powder cases.
D shows the paired cosine loss for different composition or permuted order on
90 measurements with both controls. The alternate preview retains sequencing.
Run from the repository root with python -m publication.plotting.fig06_peptide_raman.
"""
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np

from publication.plotting.style import (
    BASELINE_COLOR, EXPERIMENT_COLOR, GRAPH_COLOR, HARMONET_COLOR,
    IR_COLOR, RAMAN_COLOR, add_panel_label, apply_main_figure_style,
    create_panel_grid, save_main_figure,
)
from scripts.peptide.analyze_length_cv import cosine, normalized, training_mean
from scripts.peptide.diagnose_mean_spectra import evaluate_swaps
from publication.plotting.supplement import fig06_sequencing as inverse


ROOT = Path(__file__).resolve().parents[2]
RUN = "peptide-raman-powder-solution-cv5-v1"
DATA = ROOT / "datasets" / RUN
RESULTS = ROOT / "results" / RUN
OUTPUT = ROOT / "publication/generated/fig06_peptide_raman_preview.png"
PHASES = {"solid": "Powder", "liquid": "Solution"}
PHASE_COLORS = {"solid": IR_COLOR, "liquid": GRAPH_COLOR}
STAGES = ("harmonic", "pretrained", "fine_tuned")
LENGTH_LABELS = {2: "Dipeptides", 3: "Tripeptides", 4: "Tetrapeptides"}
EXAMPLES = ("FY", "WMT", "YFYP")
CONTRASTS = {
    "different_composition": ("Different composition", IR_COLOR, "o"),
    "other_order": ("Order only", GRAPH_COLOR, "s"),
}
BOOTSTRAP_SEED = 624
BOOTSTRAP_DRAWS = 10000
DISPLAY_RANGE = (400, 2000)


def write_table(suffix, rows):
    with OUTPUT.with_name(f"{OUTPUT.stem}_{suffix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_main_inputs():
    import regression_eval as ev
    import torch

    records = json.loads((DATA / "records.json").read_text())
    folds = json.loads((DATA / "folds.json").read_text())
    build = json.loads((DATA / "build.json").read_text())
    checkpoint = Path(build["base_checkpoint"])
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != build["base_sha256"]:
            raise ValueError("Unexpected pretrained checkpoint")
    device = torch.device("cpu")
    model = ev.load_model(str(checkpoint), device)
    grid = np.load(DATA.with_name(RUN + "-fold0") / "grid.npy")
    with (RESULTS / "out_of_fold.csv").open() as stream:
        expected = {(r["sequence"], r["sample_phase"]): float(r["cosine"])
                    for r in csv.DictReader(stream)}
    rows, spectra, indexed, cohort = [], {}, {}, {}
    for fold, split in enumerate(folds):
        path = ev._lmdb_path(f"{RUN}-fold{fold}", "test")
        # This dataset stores Full-ML harmonic Raman spectra in the theory field.
        harmonic, exp, _, source_ids = ev.collect_dft_and_exp(path, "exp_raman")
        loader = ev.TorchDataLoader(ev.ExpSpecDataset(path), batch_size=16, num_workers=0,
                                    collate_fn=ev.metadata_collater_for_lmdb(path))
        raw, target, mask, ids = ev.collect_predictions(model, loader, "exp_raman", device)
        with np.load(RESULTS / f"fold{fold}/test_sg14.npz") as saved:
            post = json.loads(saved["postprocessing"].item())
            if (post["sg_window"], post["sg_order"]) != (14, 3):
                raise ValueError(f"Unexpected smoothing in fold {fold}")
            np.testing.assert_array_equal(ids.ravel(), saved["sample_index"].ravel())
            np.testing.assert_array_equal(source_ids.ravel(), ids.ravel())
            np.testing.assert_array_equal(mask, saved["mask"])
            np.testing.assert_allclose(target, saved["target"])
            np.testing.assert_allclose(target[mask], exp[mask])
            fine = saved["pred"]
        predictions = (harmonic, ev.smooth_prediction(raw, 14, 3), fine)
        scores = np.column_stack([ev.compute_metrics(x, target, mask.copy())["cosine"]
                                  for x in predictions])
        if not np.isfinite(scores).all():
            raise ValueError(f"Invalid cosine in fold {fold}")
        for i, idx in enumerate(ids.ravel()):
            r = records[split["test"][idx]]
            key = r["sequence"], r["sample_phase"]
            if key in spectra or key[1] not in PHASES:
                raise ValueError(f"Unexpected measurement {key}")
            np.testing.assert_allclose(scores[i, 2], expected[key], atol=1e-6)
            cohort[r["experimental_id"]] = (*key, fold)
            spectra[key] = (fold, target[i], fine[i], mask[i])
            indexed[split["test"][idx]] = spectra[key][1:]
            rows.append(dict(sequence=key[0], phase=key[1], fold=fold,
                             **dict(zip(STAGES, scores[i]))))
    if len(folds) != 5 or len(spectra) != 97 or spectra.keys() != expected.keys():
        raise ValueError("Incomplete out-of-fold cohort")
    controls, _, swaps = evaluate_swaps(indexed, records, folds)
    keys = {(r["sequence"], r["phase"]) for r in swaps}
    if len(keys) != 90 or len(swaps) != 90 or not keys.issubset(spectra):
        raise ValueError("Expected 90 unique measurements with both substitution controls")
    by_key = {(r["sequence"], r["phase"]): r for r in controls}
    for row in rows:
        control = by_key[row["sequence"], row["phase"]]
        np.testing.assert_allclose(row["fine_tuned"], control["model"], atol=1e-6)
        row["mean_spectrum"] = control["baseline"]
    examples = []
    for seq in EXAMPLES:
        key = seq, "solid"
        fold, target, pred, mask = spectra[key]
        split = folds[fold]
        idx, = [i for i in split["test"] if (records[i]["sequence"], records[i]["sample_phase"]) == key]
        ref, count = training_mean(records, split, indexed, idx)
        np.testing.assert_allclose(cosine(target, ref, mask), by_key[key]["baseline"], atol=1e-6)
        examples.append((seq, target, ref, pred, mask, count))
    return grid, rows, spectra, examples, swaps, cohort


def pair_scores(spectra, first, second):
    """Compare two measurements on the same valid support for all four curves."""
    fold_a, a, p, m = spectra[first]
    fold_b, b, q, n = spectra[second]
    common = m & n
    curves = np.stack([a, b, p, q])[:, common].astype(float).clip(min=0)
    if not common.any() or not np.isfinite(curves).all():
        raise ValueError(f"Invalid common support for {first} and {second}")
    curves -= curves.min(axis=1, keepdims=True)
    norms = np.linalg.norm(curves, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError(f"Constant spectrum for {first} or {second}")
    curves /= norms
    scores = curves @ curves.T
    return dict(first=first[0], second=second[0], length=len(first[0]),
                first_phase=first[1], second_phase=second[1], fold_a=fold_a, fold_b=fold_b,
                points=common.sum(), experimental=scores[0, 1], predicted=scores[2, 3],
                first_matching=scores[0, 2], second_matching=scores[1, 3])


def compare_by_length(spectra):
    """Each unordered sequence pair contributes once per shared condition.

    Each prediction is out of fold for its own sequence. Pairs may span folds
    and share sequences, so these are descriptive distributions.
    """
    rows = []
    for length, expected in ((2, 378), (3, 286), (4, 156)):
        group = []
        for phase in PHASES:
            keys = sorted(k for k in spectra if len(k[0]) == length and k[1] == phase)
            group.extend(pair_scores(spectra, a, b) for a, b in combinations(keys, 2))
        if len(group) != expected:
            raise ValueError(f"Unexpected pair count for length {length}: {len(group)}")
        rows.extend(group)
    return rows


def plot_bars(ax, labels, series, sizes):
    x = np.arange(len(labels))
    spacing = .90 / len(series)
    for index, (name, color, values) in enumerate(series):
        centers = x + (index - (len(series) - 1) / 2) * spacing
        bars = ax.bar(centers, values, width=spacing * .91, label=name,
                      facecolor=to_rgba(color, .20), edgecolor=color, linewidth=1.5)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=sizes["value"] * .93)
    ax.set(xticks=x, xticklabels=labels, xlim=(-.53, len(labels) - .47),
           ylabel="Raman cosine similarity", ylim=(0, 1.23), yticks=np.arange(0, 1.01, .2))
    ax.legend(loc="upper right", ncol=len(series), frameon=False, handletextpad=.35,
              handlelength=.9, columnspacing=.55)


def plot_adaptation(ax, rows, sizes):
    series = []
    for phase, color in PHASE_COLORS.items():
        values = [[r[key] for key in STAGES] for r in rows if r["phase"] == phase]
        series.append((PHASES[phase], color, np.mean(values, axis=0)))
    plot_bars(ax, ["Harmonic", "Pretrained\nHarmoNet", "Fine-tuned\nHarmoNet"], series, sizes)


def summarize_lengths(rows, pairs):
    """Pair-weight the experimental reference and spectrum-weight both predictors."""
    summary = []
    for length in LENGTH_LABELS:
        group = [r for r in rows if len(r["sequence"]) == length]
        exp = [p["experimental"] for p in pairs if p["length"] == length]
        summary.append(dict(length=length, spectra=len(group), pairs=len(exp),
                            experimental_pairs=np.mean(exp),
                            mean_spectrum=np.mean([r["mean_spectrum"] for r in group]),
                            harmonet=np.mean([r["fine_tuned"] for r in group])))
    return summary


def plot_length(ax, summary, sizes):
    series = [
        ("Exp. pairs", BASELINE_COLOR, [r["experimental_pairs"] for r in summary]),
        ("Mean spectrum", RAMAN_COLOR, [r["mean_spectrum"] for r in summary]),
        ("HarmoNet", HARMONET_COLOR, [r["harmonet"] for r in summary]),
    ]
    plot_bars(ax, list(LENGTH_LABELS.values()), series, sizes)


def plot_differences(ax, grid, examples, sizes):
    """Use full-support peak normalization before subtraction, with no local rescaling."""
    offsets = np.arange(len(examples))[::-1] * 1.77
    for offset, (seq, target, ref, pred, mask, _) in zip(offsets, examples):
        mean = normalized(ref, mask)
        exp = np.where(mask, normalized(target, mask) - mean, np.nan)
        model = np.where(mask, normalized(pred, mask) - mean, np.nan)
        top = offset == offsets[0]
        ax.axhline(offset, lw=.8, color=BASELINE_COLOR, alpha=.6)
        ax.fill_between(grid, offset, offset + exp, color=EXPERIMENT_COLOR, lw=0,
                        label="Exp. − mean" if top else None)
        ax.plot(grid, offset + model, color=HARMONET_COLOR, lw=1.65,
                label="HarmoNet − mean" if top else None)
        ax.text(1960, offset + .23, seq, ha="right", fontsize=sizes["tick"])
    ticks = [offset + delta for offset in offsets for delta in (-.5, 0, .5)]
    ax.set(xlim=DISPLAY_RANGE, xticks=np.arange(400, 2001, 400),
           yticks=ticks, yticklabels=["−0.5", "0", "0.5"] * len(offsets), ylim=(-.85, offsets[0] + 1.52),
           xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Intensity difference")
    ax.legend(frameon=False, loc="upper right", ncol=2, handletextpad=.35,
              handlelength=1.2, columnspacing=.8)


def contrast_intervals(swaps):
    """Paired, spectrum-weighted contrasts, conditional on fitted folds and candidate sets.

    Resample whole query sequences so powder and solution stay together.
    The aggregate includes all eligible measurements, regardless of length.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for length in (*LENGTH_LABELS, None):
        sample = [r for r in swaps if length is None or r["length"] == length]
        seqs, indices = np.unique([r["sequence"] for r in sample], return_inverse=True)
        loss = np.array([[r["true"] - r[key] for key in CONTRASTS] for r in sample])
        weights = rng.multinomial(len(seqs), np.full(len(seqs), 1 / len(seqs)), size=BOOTSTRAP_DRAWS)
        counts = weights[:, indices]
        boot = counts @ loss / counts.sum(axis=1, keepdims=True)
        low, high = np.quantile(boot, [.025, .975], axis=0)
        for i, key in enumerate(CONTRASTS):
            rows.append(dict(length=length or "all", contrast=key, spectra=len(sample), sequences=len(seqs),
                             mean_loss=loss[:, i].mean(), ci_low=low[i], ci_high=high[i],
                             draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED))
    return rows


def plot_contrasts(ax, intervals, sizes):
    x = np.arange(len(LENGTH_LABELS))
    ax.axhline(0, color=BASELINE_COLOR, ls="--", lw=1.1, zorder=0)
    for key, (label, color, marker) in CONTRASTS.items():
        group = [r for r in intervals if r["contrast"] == key and r["length"] in LENGTH_LABELS]
        y, lo, hi = np.array([[r["mean_loss"], r["ci_low"], r["ci_high"]] for r in group]).T
        ax.errorbar(x, y, yerr=[y - lo, hi - y], label=label, color=color, marker=marker,
                    lw=2.3, ms=8, elinewidth=1.7, capsize=5, capthick=1.7)
        for i, value in enumerate(y):
            upper = key == "different_composition"
            text = f"{value:.3f}" if abs(value) >= .0005 else "0.000"
            ax.annotate(text.replace("-", "−"), (i, hi[i] if upper else lo[i]),
                        xytext=(0, 6 if upper else -7), textcoords="offset points",
                        ha="center", va="bottom" if upper else "top", fontsize=sizes["value"], color=color)
    ax.set(xticks=x, xticklabels=list(LENGTH_LABELS.values()), xlim=(-.38, 2.48),
           ylabel="Loss in Raman cosine similarity", ylim=(-.035, .205),
           yticks=[0, .05, .10, .15])
    ax.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.1,
              handletextpad=.4, columnspacing=.65)


def write_substitution_table(swaps):
    rows = []
    for length, expected in ((2, 34), (3, 30), (4, 26), (None, 90)):
        sample = [r for r in swaps if length is None or r["length"] == length]
        if len(sample) != expected:
            raise ValueError("Unexpected matched control cohort")
        scores = np.array([[r["true"], r["different_composition"], r["other_order"]] for r in sample])
        if not np.isfinite(scores).all():
            raise ValueError("Invalid substitution score")
        correct, composition, order = scores.mean(axis=0)
        rows.append(dict(peptides=LENGTH_LABELS.get(length, "All"), spectra=len(sample),
                         correct=correct, different_composition=composition, permuted=order))
    write_table("substitutions", rows)
    table = OUTPUT.with_name(f"{OUTPUT.stem}_substitutions.tex")
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Mean Raman cosine similarity after changing peptide composition or residue order.}",
             r"\label{tab:peptide-substitutions}", r"\begin{tabular}{lrrrr}", r"\hline\noalign{\vskip 3pt}",
             r"Peptides & Spectra & \shortstack{Correct\\sequence} & \shortstack{Different\\composition} & \shortstack{Permuted\\sequence} \\",
             r"\hline"]
    for row in rows:
        if row["peptides"] == "All":
            lines.append(r"\hline")
        lines.append("{peptides} & {spectra} & {correct:.3f} & {different_composition:.3f} & "
                     "{permuted:.3f}".format(**row) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\par\smallskip",
                  r"\begin{minipage}{.98\linewidth}\footnotesize",
                  "Each experimental spectrum was compared with predictions for its own sequence, "
                  "other held-out peptides of the same length and phase in the same fold with different "
                  "residue compositions, and all other distinct permutations of its residues. "
                  "Cosines were computed on common measured wavenumbers and averaged first over "
                  "alternatives and then over the 90 spectra with both controls.",
                  r"\end{minipage}", r"\end{table}"])
    table.write_text("\n".join(lines) + "\n")


def create_final_figure(grid, rows, examples, summary, intervals, *, sequencing=None):
    sizes = apply_main_figure_style(ROOT)
    fig, layout = create_panel_grid(2, 2, row_heights=[4.3, 4.6], row_gap=1.05)
    layout.update(wspace=.19, left=.09, right=.975)
    axes = [fig.add_subplot(cell) for cell in layout]
    plot_adaptation(axes[0], rows, sizes)
    plot_length(axes[1], summary, sizes)
    plot_differences(axes[2], grid, examples, sizes)
    if sequencing is None:
        plot_contrasts(axes[3], intervals, sizes)
    else:
        inverse.plot_sequencing(axes[3], sequencing, sizes)
    for ax, label in zip(axes, "ABCD"):
        add_panel_label(ax, label, inside=True)
    return fig


def main():
    grid, rows, spectra, examples, swaps, cohort = load_main_inputs()
    intervals = contrast_intervals(swaps)
    pairs = compare_by_length(spectra)
    summary = summarize_lengths(rows, pairs)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_table("measurements", rows)
    write_table("pairwise", pairs)
    write_table("lengths", summary)
    by_key = {(r["sequence"], r["phase"]): r for r in rows}
    write_table("examples", [dict(**by_key[seq, "solid"], train_count=count,
                                  selection="large gain over length- and phase-matched training mean")
                             for seq, *_, count in examples])
    write_table("swaps", swaps)
    write_table("contrasts", intervals)
    write_substitution_table(swaps)
    fig = create_final_figure(grid, rows, examples, summary, intervals)
    save_main_figure(fig, OUTPUT, panel_labels="ABCD", pdf_path=OUTPUT.with_suffix(".pdf"))
    plt.close(fig)

    # Preserve the four-constraint sequencing comparison as a distinct preview.
    sequencing = inverse.sequencing_results(cohort)
    dipeptides = list(inverse.dipeptide_controls(cohort))
    write_table("sequencing", sequencing)
    write_table("sequencing_dipeptides", dipeptides)
    inverse.write_sequencing_table(OUTPUT.with_name(f"{OUTPUT.stem}_sequencing.tex"), sequencing, dipeptides)
    alternate = OUTPUT.with_name("fig06_peptide_raman_with_sequencing.png")
    fig = create_final_figure(grid, rows, examples, summary, intervals, sequencing=sequencing)
    save_main_figure(fig, alternate, panel_labels="ABCD", pdf_path=alternate.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
