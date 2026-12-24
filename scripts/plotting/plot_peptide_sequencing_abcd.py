"""Compare exact-sequence Top-1 recall on the same held-out Raman records."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from publication.plotting.style import AGENT_COLOR, BASELINE_COLOR, GRID_COLOR, IR_COLOR, apply_manuscript_style

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "publication/generated/peptide_sequencing_abcd"
LABELS = {
    "A": "No sequence\nconstraint",
    "B": "Known peptide\nlength",
    "C": "Known length and\nmolecular formula",
    "D": "Known residue\ncomposition",
}
COLORS = {"Vib2Mol": BASELINE_COLOR, "Codex": IR_COLOR, "Vib2Mol + Codex": AGENT_COLOR}


def load_counts(expected_cohort=None):
    agent_run = RESULTS / "codex_peptide_autonomous_vib2mol_abcd_v1"
    agents = json.loads((agent_run / "scores.json").read_text())["per_question"]
    controls = {}
    for group in ("a", "b", "cd"):
        run = RESULTS / f"codex_peptide_cv5_{group}_with_reference_astra_xhigh_v2"
        for row in json.loads((run / "scores.json").read_text())["per_question"]:
            key = row["task_id"]
            if key in controls:
                raise ValueError(f"Duplicate Codex question {key}")
            controls[key] = row

    hits = Counter()
    cohorts = {task: set() for task in LABELS}
    for row in agents:
        control = controls.pop(row["source_task_id"])
        task = row["task"]
        record = row["experimental_id"]
        fields = ("sequence", "experimental_id", "fold", "phase", "arm")
        if any(row[k] != control[k] for k in fields) or task != control.get("task", "B"):
            raise ValueError(f"Unpaired question for {record}")
        if record in cohorts[task] or row["arm"] != "with_reference":
            raise ValueError(f"Unexpected test record for {task}: {record}")
        if expected_cohort is not None:
            identity = (row["sequence"], row["phase"], row["fold"])
            if expected_cohort.get(record) != identity:
                raise ValueError(f"Sequencing and forward cohorts differ for {record}")
        cohorts[task].add(record)
        for answer in (row, control):
            if answer["status"] not in ("completed", "invalid_answer"):
                raise ValueError(f"Unfinished question {answer['task_id']}")
        hits[task, "Vib2Mol"] += row["baseline_rank"] == 1
        for method, answer in (("Codex", control), ("Vib2Mol + Codex", row)):
            hits[task, method] += answer.get("ranking", [])[:1] == [row["sequence"]]
    if controls or len(cohorts["A"]) != 97 or any(ids != cohorts["A"] for ids in cohorts.values()):
        raise ValueError("Expected the same 97 spectra in all four tasks")
    return hits, len(cohorts["A"])


def main():
    hits, total = load_counts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    apply_manuscript_style(ROOT)
    fig, ax = plt.subplots(figsize=(8.1, 4.15))
    x = np.arange(len(LABELS))
    width = 0.24
    with (OUTPUT / "top1.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "task", "correct", "records", "top1_percent"])
        for index, (method, color) in enumerate(COLORS.items()):
            values = [100 * hits[task, method] / total for task in LABELS]
            bars = ax.bar(x + (index - 1) * width, values, width * .91, color=color, label=method)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
            for task, value in zip(LABELS, values):
                writer.writerow([method, task, hits[task, method], total, value])
    ax.set_xticks(x, LABELS.values())
    ax.set(ylabel="Sequence Top-1 recall (%)", ylim=(0, 46), yticks=range(0, 41, 10))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=.65)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.legend(loc="upper left", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.18, left=.10, right=.99, top=.97)
    for extension in ("pdf", "png"):
        fig.savefig(OUTPUT / f"top1.{extension}")
    plt.close(fig)


if __name__ == "__main__":
    main()
