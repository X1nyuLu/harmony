"""Visualize the exact pseudo/experimental inputs used in paired inversion.

Select one dual-channel example per inversion-outcome group, nearest the
group median mean(IR cosine, Raman cosine). No smoothing or renormalization.
These are validation examples, not a new held-out test evaluation.
"""

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import lmdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, HARMONET_COLOR

GROUPS = {
    "both_correct": "Both inputs: correct",
    "pseudo_only": "Pseudo: correct | Experiment: wrong",
    "real_only": "Pseudo: wrong | Experiment: correct",
    "both_wrong": "Both inputs: wrong",
}


def load_records(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            return [pickle.loads(txn.get(str(i).encode()))
                    for i in range(pickle.loads(txn.get(b"length"))) ]
    finally:
        env.close()


def load_predictions(path):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    result = {r["index"]: r for r in rows}
    assert len(rows) == len(result), "Duplicate prediction indices"
    return result


def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape == (1024,)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    assert denominator > 0, "Empty spectrum"
    return float(np.dot(a, b) / denominator)


def audit_inputs(real, pseudo, real_predictions, pseudo_predictions):
    assert len(real) == len(pseudo) == len(real_predictions) == len(pseudo_predictions)
    metrics = []
    for i, (r, p) in enumerate(zip(real, pseudo)):
        rp, pp = real_predictions[i], pseudo_predictions[i]
        for key in ("pairing_inchikey", "canonical_smiles", "modality_available", "source_records"):
            assert r[key] == p[key], (i, key)
        assert rp["identity"] == pp["identity"] == r["pairing_inchikey"].split("-")[0]
        assert rp["source_records"] == pp["source_records"] == r["source_records"]
        assert rp["modality_available"] == pp["modality_available"] == r["modality_available"]
        rc = rp["prediction_identities"][0] == rp["identity"]
        pc = pp["prediction_identities"][0] == pp["identity"]
        group = "both_correct" if rc and pc else "real_only" if rc else "pseudo_only" if pc else "both_wrong"
        row = dict(index=i, identity=rp["identity"], smiles=r["canonical_smiles"],
                   group=group, real_correct=rc, pseudo_correct=pc,
                   real_prediction=rp["predictions"][0], pseudo_prediction=pp["predictions"][0])
        for modality in ("ir", "raman"):
            assert (r[modality] is None) == (p[modality] is None)
            row[f"{modality}_cosine"] = None if r[modality] is None else cosine(r[modality], p[modality])
        row["both_channels"] = all(r[modality] is not None for modality in ("ir", "raman"))
        metrics.append(row)
    return metrics


def select_examples(metrics):
    selected, used = [], set()
    for group in GROUPS:
        pool = [r for r in metrics if r["group"] == group and r["both_channels"]]
        assert pool, f"No dual-channel examples for {group}"
        median = float(np.median([(r["ir_cosine"] + r["raman_cosine"]) / 2 for r in pool]))
        eligible = [r for r in pool if r["identity"] not in used]
        choice = min(eligible, key=lambda r: (abs((r["ir_cosine"] + r["raman_cosine"]) / 2 - median), r["index"]))
        selected.append(dict(choice, group_records=len(pool), group_median_cosine=median))
        used.add(choice["identity"])
    return selected


def metadata_label(metadata):
    phase = metadata.get("sample_phase", "unknown")
    preparation = metadata.get("preparation", "unknown")
    high, low = metadata.get("matrix_high", "unknown"), metadata.get("matrix_low", "unknown")
    matrix = str(high) if high == low else f"{low} / {high}"
    return f"{phase} | {preparation} | {matrix}".replace("_", " ")


def draw_figure(selected, real, pseudo, output):
    fig = plt.figure(figsize=(16, 3.0 * len(selected) + 0.6))
    grid = fig.add_gridspec(len(selected), 3, width_ratios=[1.05, 3.1, 3.1],
                           left=.025, right=.985, bottom=.075, top=.92,
                           wspace=.24, hspace=.72)
    frequency = np.linspace(400, 4000, 1024)
    for position, row in enumerate(selected):
        i = row["index"]
        structure_ax = fig.add_subplot(grid[position, 0])
        structure_ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(row["smiles"]), size=(360, 250)))
        structure_ax.axis("off")
        structure_ax.set_title(f"Case {i}\n{real[i]['formula']}", fontsize=11)
        for col, modality in enumerate(("ir", "raman"), 1):
            ax = fig.add_subplot(grid[position, col])
            y, prediction = real[i][modality], pseudo[i][modality]
            ax.fill_between(frequency, y, color="#D7D7D7", label="Experimental (ground truth)")
            ax.plot(frequency, y, color="#777777", lw=.8)
            ax.plot(frequency, prediction, color=HARMONET_COLOR, lw=1.25,
                    label="HarmoNet pseudo (no SG)")
            ax.set(xlim=(400, 4000), ylim=(-.03, 1.17), yticks=[0, .5, 1],
                   xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Normalized intensity")
            ax.set_title(f"{modality.upper()} | {metadata_label(real[i]['metadata'][modality])}",
                         loc="left", fontsize=11, pad=9)
            ax.text(.99, .97, f"Cosine = {row[f'{modality}_cosine']:.3f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            if col == 1:
                ax.text(0, 1.30, GROUPS[row["group"]], transform=ax.transAxes,
                        fontsize=12, fontweight="bold")
            if position == 0 and col == 2:
                handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.6, .993), fontsize=12)
    fig.text(.5, .018, "Paired HarmoSpec validation inputs | Correctness: dual-channel Vib2Mol top-1, InChIKey connectivity match",
             ha="center", fontsize=11)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/vib2mol_paired_domain_eval_v1")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "results/vib2mol_paired_domain/pretrain_eval_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results/vib2mol_paired_domain/pretrain_eval_v1/visualization")
    args = parser.parse_args()
    real = load_records(args.data / "real/eval.lmdb")
    pseudo = load_records(args.data / "pseudo/eval.lmdb")
    metrics = audit_inputs(real, pseudo,
                           load_predictions(args.evaluation / "real/predictions.jsonl"),
                           load_predictions(args.evaluation / "pseudo/predictions.jsonl"))
    selected = select_examples(metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "spectral_comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    manifest = dict(selection="Within each inversion-outcome group, select dual-channel record nearest median mean(IR,Raman) cosine; distinct molecules.",
                    split="eval", smoothing="None; exact evaluated spectra, no renormalization", cases=selected,
                    data=str(args.data.resolve()), evaluation=str(args.evaluation.resolve()))
    (args.output / "selection.json").write_text(json.dumps(manifest, indent=2))
    apply_manuscript_style(ROOT)
    draw_figure(selected, real, pseudo, args.output / "pseudo_vs_experiment.png")
    for row in selected:
        draw_figure([row], real, pseudo, args.output / f"case_{row['index']:04d}_{row['group']}.png")
    print(json.dumps(manifest, indent=2))
    print(args.output / "pseudo_vs_experiment.png")


if __name__ == "__main__":
    main()
