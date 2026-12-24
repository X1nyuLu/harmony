"""Supplementary sequencing controls for Fig. 6 and an alternative panel D."""
import csv
import json
from pathlib import Path

import numpy as np

from publication.plotting.style import BASELINE_COLOR, GRAPH_COLOR, HARMONET_COLOR, RAMAN_COLOR
from scripts.peptide.sequence_top1_by_length import observations
from scripts.plotting.plot_peptide_sequencing_abcd import COLORS as METHOD_COLORS

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/peptide-raman-powder-solution-cv5-v1"
PRIOR_LABELS = {
    "A": "None",
    "B": "Length",
    "C": "Length +\nformula",
    "D": "Residue\ncomposition",
}
SEQUENCING_MARKERS = {"Vib2Mol": ("s", 13), "Codex": ("o", 9), "Vib2Mol + Codex": ("^", 10)}
RERANK = "Codex Top-5 reranked by HARMONY"
RANDOM = "Uniform random"
COMPOSITION_METHODS = {
    RERANK: ("Codex Top-5", RAMAN_COLOR, "o"),
    "HARMONY": ("Fixed ranking", HARMONET_COLOR, "D"),
    "Codex + HARMONY": ("Codex agent", HARMONET_COLOR, "D"),
    "Codex + HARMONY review": ("Codex review", GRAPH_COLOR, "v"),
}
# Offsets in points separate close annotations without shifting the data.
SEQUENCING_OFFSETS = {
    "Vib2Mol": ((0, 17), (0, -17), (21, -17), (0, 16)),
    "Codex": ((0, 17), (-40, 14), (-4, 16), (0, 15)),
    "Vib2Mol + Codex": ((0, -16), (-5, 22), (33, 12), (0, -18)),
}


def frozen_rerank_hits(cohort):
    path = RESULTS.parent / "peptide_codex_top5_harmony_rerank_d_v1/scores.json"
    data = json.loads(path.read_text())
    source = RESULTS.parent / "codex_peptide_autonomous_harmony_d_v1/scores.json"
    original = {r["experimental_id"]: r for r in json.loads(source.read_text())["per_question"]}
    hits = 0
    for r in data["per_question"]:
        ident = r["experimental_id"]
        target, _, fold = cohort[ident]
        ranking = original.pop(ident)["codex_ranking"]
        if target != r["target"] or fold != r["fold"] or ranking != r["codex"]:
            raise ValueError(f"Unmatched independent Codex ranking for {ident}")
        ordered = sorted(ranking, key=lambda seq: (-r["cosine"][seq], seq))
        if r["reranked"] != ordered:
            raise ValueError(f"Invalid frozen reranking for {ident}")
        hits += ordered[0] == target
    if original or len(data["per_question"]) != len(cohort) or hits != data["summary"]["after"]:
        raise ValueError("Incomplete Codex reranking results")
    return hits


def sequencing_results(cohort):
    rows = observations(cohort)
    summary = []
    for task in PRIOR_LABELS:
        methods = list(METHOD_COLORS)
        if task == "D":
            methods.extend(COMPOSITION_METHODS)
        for method in methods:
            if method == RERANK:
                hits = frozen_rerank_hits(cohort)
                summary.append(dict(task=task, method=method, records=len(cohort), correct=hits,
                                    top1_percent=100 * hits / len(cohort)))
                continue
            group = [r for r in rows if r["method"] == method and r["task"] == task]
            if len(group) != len(cohort):
                raise ValueError(f"Incomplete sequencing cohort for {method} at {task}")
            correct = sum(r["correct"] for r in group)
            summary.append(dict(task=task, method=method, records=len(group), correct=correct,
                                top1_percent=100 * correct / len(group)))
    pools = [r["pool"] for r in rows if r["method"] == "HARMONY" and r["task"] == "D"]
    summary.append(dict(task="D", method=RANDOM, records=len(pools), correct=None,
                        top1_percent=100 * np.mean([1 / n for n in pools])))
    return summary


def dipeptide_controls(cohort):
    """Keep the 38-spectrum enumeration separate from the full-cohort plot."""
    path = RESULTS.parent / "peptide_enumeration_powder_solution_cv5_v1/length2/BCD/queries.csv"
    expected = {k: v for k, v in cohort.items() if len(v[0]) == 2}
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    for task in "BCD":
        group = [r for r in records if r["task"] == task]
        ids = {r["experimental_id"]: (r["sequence"], r["phase"], int(r["fold"])) for r in group}
        if ids != expected or len(group) != 38:
            raise ValueError(f"Unexpected dipeptide cohort for {task}")
        correct = sum(int(r["rank"]) == 1 for r in group)
        yield dict(task=task, method="HARMONY", records=len(group), correct=correct,
                   top1_percent=100 * correct / len(group))


def plot_sequencing(ax, sequencing, sizes):
    x = np.arange(len(PRIOR_LABELS))
    scores = {(r["method"], r["task"]): r["top1_percent"] for r in sequencing}
    labeled = set()
    for method, color in METHOD_COLORS.items():
        values = [scores[method, task] for task in PRIOR_LABELS]
        marker, size = SEQUENCING_MARKERS[method]
        ax.plot(x, values, color=color, lw=2.2, marker=marker, ms=size, label=method,
                markeredgecolor="white", markeredgewidth=.85)
        for i, task in enumerate(PRIOR_LABELS):
            value = values[i]
            if (i, value) in labeled:
                continue
            tied = sum(scores[m, task] == value for m in METHOD_COLORS) > 1
            ax.annotate(f"{value:.2f}", (i, value), xytext=SEQUENCING_OFFSETS[method][i],
                        textcoords="offset points", ha="center", va="center",
                        color="black" if tied else color, fontsize=sizes["value"])
            labeled.add((i, value))
    # Shared scores have one marker at the true coordinate and separate rows.
    ax.text(1.74, 16.8, "HARMONY", va="center", fontsize=sizes["value"], fontweight="bold")
    ax.plot([1.74, 3.37], [14.6, 14.6], color=BASELINE_COLOR, lw=.9)
    for i, (method, (name, color, marker)) in enumerate(COMPOSITION_METHODS.items()):
        value = scores[method, "D"]
        if (x[-1], value) not in labeled:
            ax.plot(x[-1], value, marker=marker, color=color, ms=10, mec="white", mew=.8)
            labeled.add((x[-1], value))
        y = 12.6 - i * 3.45
        ax.text(1.74, y, name, color=color, fontsize=sizes["value"], va="center")
        ax.text(3.37, y, f"{value:.2f}", color=color, fontsize=sizes["value"], va="center", ha="right")
    ax.set(xticks=x, xticklabels=list(PRIOR_LABELS.values()), xlim=(-.34, 3.48),
           xlabel="Sequence constraint", ylabel="Sequence Top-1 recall (%)",
           ylim=(0, 51), yticks=np.arange(0, 41, 10))
    ax.legend(loc="upper right", ncol=3, frameon=False, handletextpad=.3,
              handlelength=.85, columnspacing=.55)


def write_sequencing_table(path, summary, dipeptides):
    scores = {(r["task"], r["method"]): r["top1_percent"] for r in summary}
    lines = [r"\begin{table}[htbp]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Peptide sequencing from Raman spectra under different sequence constraints.}",
             r"\label{tab:peptide-sequencing}", r"\begin{tabular}{lrrrr}", r"\hline\noalign{\vskip 3pt}",
             r"Method & None & Length & \shortstack{Length +\\formula} & \shortstack{Residue\\composition} \\",
             r"\hline"]
    for method in [*METHOD_COLORS, *COMPOSITION_METHODS, RANDOM]:
        if method in (RERANK, RANDOM):
            lines.append(r"\hline")
        values = [f"{scores[t, method]:.2f}" if (t, method) in scores else "--" for t in PRIOR_LABELS]
        label = "Codex Top-5 + HARMONY" if method == RERANK else method
        lines.append(" & ".join([label, *values]) + r" \\")
    rates = [r["top1_percent"] for r in dipeptides]
    lines.extend([r"\hline", r"\end{tabular}", r"\par\smallskip",
                  r"\begin{minipage}{.98\linewidth}\footnotesize",
                  r"Entries give exact-sequence Top-1 recall (\%) over the same 97 spectra. "
                  r"Dashes denote unavailable full-cohort comparisons. Codex received measurement "
                  r"metadata and amino-acid reference spectra. Invalid answers counted as misses. "
                  r"Vib2Mol used generation without a length constraint and retrieval otherwise. "
                  r"Given residue counts, HARMONY ranked either the original Codex candidates (up to five) "
                  r"or all distinct residue permutations by Raman cosine. Codex could use HARMONY "
                  r"independently or to review its initial answer. Random recall is the mean reciprocal "
                  r"number of distinct permutations. ",
                  r"For the 38 dipeptide spectra, HARMONY enumeration achieved "
                  + r"{:.2f}\%, {:.2f}\% and {:.2f}\% ".format(*rates)
                  + "with length, length and formula, and residue composition, respectively.",
                  r"\end{minipage}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n")
