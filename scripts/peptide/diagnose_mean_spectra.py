"""Check how much held-out Raman predictions vary with peptide identity and order.

Use Fig. 6 normalization and retain signed differences after subtraction.
The train mean uses the query fold's training labels only. For sequence swaps
we hold length, phase and fold fixed and compare on a common measured mask.
The Task D banks hold composition fixed and vary only the residue ordering.
"""
import csv
import json
from itertools import combinations
from math import factorial, prod
from collections import Counter

import numpy as np

from scripts.peptide.analyze_length_cv import DATA, OUTPUT, RESULTS, load_spectra, normalized, training_mean


def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid spectrum or zero difference")
    return x / norm


def shape(x, mask):
    return unit(normalized(x, mask)[mask])


def compare_cases(spectra, records):
    ids = {records[i]["sequence"]: i for i in spectra if records[i]["sample_phase"] == "solid"}
    for group in (("AI", "AIS", "MAIS"), ("TW", "WT")):
        samples = [spectra[ids[s]] for s in group]
        mask = np.logical_and.reduce([m for _, _, m in samples])
        exp = [shape(y, mask) for y, _, _ in samples]
        pred = [shape(p, mask) for _, p, _ in samples]
        for i, j in combinations(range(len(group)), 2):
            dy, dp = exp[i] - exp[j], pred[i] - pred[j]
            yield dict(first=group[i], second=group[j], experimental=exp[i] @ exp[j],
                       predicted=pred[i] @ pred[j], amplitude=np.linalg.norm(dp) / np.linalg.norm(dy),
                       difference_cosine=unit(dp) @ unit(dy), first_true=exp[i] @ pred[i],
                       first_swapped=exp[i] @ pred[j], second_true=exp[j] @ pred[j],
                       second_swapped=exp[j] @ pred[i])


def compare_identity(spectra, records, folds, common_masks):
    for fold, split in enumerate(folds):
        train_sequences = {records[i]["sequence"] for i in split["train"]}
        for i in split["test"]:
            seq, phase = records[i]["sequence"], records[i]["sample_phase"]
            if seq in train_sequences:
                raise ValueError("Training sequence in the test set")

            def matches(j):
                return (len(records[j]["sequence"]) == len(seq)
                        and records[j]["sample_phase"] == phase)

            y, p, m = spectra[i]
            template, _ = training_mean(records, split, spectra, i)
            a, b, c = (shape(x, m) for x in (y, p, template))
            row = dict(sequence=seq, phase=phase, fold=fold, length=len(seq),
                       experimental_id=records[i]["experimental_id"], model=a @ b, baseline=a @ c,
                       residual_cosine=unit(a - c) @ unit(b - c),
                       residual_amplitude=np.linalg.norm(b - c) / np.linalg.norm(a - c))
            others = [j for j in split["test"] if matches(j)
                      and sorted(records[j]["sequence"]) != sorted(seq)]
            if others:
                common = np.logical_and.reduce([m, *(spectra[j][2] for j in others)])
                common_masks[i] = common
                target, true = shape(y, common), shape(p, common)
                alternatives = np.stack([shape(spectra[j][1], common) for j in others])
                row.update(dict(matched=target @ true, swapped=np.mean(alternatives @ target),
                                pred_pair=np.mean(alternatives @ true),
                                exp_pair=np.mean([target @ shape(spectra[j][0], common)
                                                  for j in others])))
            yield row


def compare_order(spectra, records, common_masks):
    index = {records[i]["experimental_id"]: i for i in spectra}
    scores = RESULTS.parent / "codex_peptide_autonomous_harmony_d_v1/scores.json"
    grid = np.load(DATA.with_name(DATA.name + "-fold0") / "grid.npy")
    for row in json.loads(scores.read_text())["per_question"]:
        i = index.pop(row["experimental_id"])
        y, p, m = spectra[i]
        seq = records[i]["sequence"]
        folder = RESULTS.parent / "peptide_autonomous_harmony_d_v1" / f"length{len(seq)}"
        with np.load(folder / (row["task_id"] + ".npz")) as bank:
            seqs = bank["sequences"].tolist()
            np.testing.assert_allclose(grid[m], bank["wavenumber"], atol=0.001)
            curves = bank["predicted"]
        size = factorial(len(seq)) // prod(factorial(n) for n in Counter(seq).values())
        if (seq != row["target"] or len(set(seqs)) != size or len(seqs) != size
                or any(sorted(s) != sorted(seq) for s in seqs)):
            raise ValueError("Composition pool mismatch")
        if size == 1:
            continue
        target, true = shape(y, m), shape(p, m)
        preds = np.stack([shape(curve, np.ones_like(curve, dtype=bool)) for curve in curves])
        pos = seqs.index(seq)
        alt = np.delete(preds, pos, axis=0)
        matched = {}
        if i in common_masks:
            common = common_masks[i]
            common_alt = [shape(curve, common[m]) for j, curve in enumerate(curves) if j != pos]
            matched["other_order_common"] = np.mean(common_alt @ shape(y, common))
        yield dict(sequence=seq, phase=records[i]["sample_phase"], length=len(seq), size=size,
                   experimental_id=row["experimental_id"],
                   bank_agreement=true @ preds[pos], predicted_pair=np.mean(alt @ preds[pos]),
                   matched=target @ preds[pos], swapped=np.mean(alt @ target),
                   other_order_mean=target @ unit(alt.mean(axis=0)), **matched)
    if index:
        raise ValueError("Missing permutation data")


def evaluate_swaps(spectra, records, folds):
    """Average alternatives within each query on a shared measured support."""
    common_masks = {}
    obs = list(compare_identity(spectra, records, folds, common_masks))
    orders = list(compare_order(spectra, records, common_masks))
    if len(obs) != 97 or len(orders) != 94:
        raise ValueError("Unexpected cohort")
    with (RESULTS / "out_of_fold.csv").open() as stream:
        expected = {(r["sequence"], r["sample_phase"]): float(r["cosine"])
                    for r in csv.DictReader(stream)}
    for r in obs:
        np.testing.assert_allclose(r["model"], expected[r["sequence"], r["phase"]], atol=1e-6)
    by_id = {r["experimental_id"]: r for r in obs}
    matched = []
    for row in orders:
        r = by_id[row["experimental_id"]]
        np.testing.assert_allclose(row["bank_agreement"], 1., atol=1e-6)
        if "swapped" in r:
            matched.append(dict(sequence=r["sequence"], phase=r["phase"], length=r["length"],
                                true=r["matched"], different_composition=r["swapped"],
                                other_order=row["other_order_common"]))
    return obs, orders, matched


def main():
    folds = json.loads((DATA / "folds.json").read_text())
    records = json.loads((DATA / "records.json").read_text())
    spectra = load_spectra(folds)
    cases = list(compare_cases(spectra, records))
    obs, orders, matched = evaluate_swaps(spectra, records, folds)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("case_swaps", cases), ("identity_swaps", obs), ("order_swaps", orders),
                       ("matched_swaps", matched)):
        with (OUTPUT / (name+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
    print("Minimum bank agreement", min(r["bank_agreement"] for r in orders))
    for rows, keys in ((matched, ("true", "different_composition", "other_order")),
                       (obs, ("model", "baseline", "residual_amplitude", "residual_cosine")),
                       ([r for r in obs if "swapped" in r], ("matched", "swapped", "pred_pair", "exp_pair")),
                       (orders, ("matched", "swapped", "predicted_pair", "other_order_mean"))):
        for length in (None, 2, 3, 4):
            group = [r for r in rows if not length or r["length"] == length]
            print(length, len(group), {k: round(float(np.mean([r[k] for r in group])), 6) for k in keys})


if __name__ == "__main__":
    main()
