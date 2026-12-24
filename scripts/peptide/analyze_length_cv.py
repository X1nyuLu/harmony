"""Separate peptide Raman fidelity from within-group discrimination in Fig. 6.

Use stored SG(14,3) out-of-fold arrays. The mean-spectrum reference uses
only training targets from the query fold, matched by length and phase.
Predictions in the discrimination test come from a single checkpoint per
comparison. A query never competes against a sequence in its training set.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = "peptide-raman-powder-solution-cv5-v1"
DATA = ROOT / "datasets" / RUN
RESULTS = ROOT / "results" / RUN
OUTPUT = ROOT / "publication/generated/fig06_length_analysis"


def load_spectra(folds):
    spectra = {}
    for fold, split in enumerate(folds):
        with np.load(RESULTS / f"fold{fold}/test_sg14.npz") as z:
            post = json.loads(z["postprocessing"].item())
            if (post["sg_window"], post["sg_order"]) != (14, 3):
                raise ValueError("Unexpected smoothing protocol")
            ids = z["sample_index"].ravel()
            np.testing.assert_array_equal(np.sort(ids), np.arange(len(split["test"])))
            for i, y, p, mask in zip(ids, z["target"], z["pred"], z["mask"], strict=True):
                idx = split["test"][i]
                if idx in spectra:
                    raise ValueError("Repeated test record")
                spectra[idx] = y, p, mask.astype(bool)
    return spectra


def normalized(x, mask):
    values = np.asarray(x, dtype=float).clip(min=0)
    values -= values[mask].min()
    if not np.isfinite(values[mask]).all() or values[mask].max() == 0:
        raise ValueError("Invalid spectral shape")
    return np.where(mask, values / values[mask].max(), 0.)


def cosine(x, y, mask):
    a, b = normalized(x, mask), normalized(y, mask)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def training_mean(records, split, spectra, i):
    """Average peak-normalized training targets at each measured wavenumber."""
    seq, phase = records[i]["sequence"], records[i]["sample_phase"]
    refs = [spectra[j] for j in split["train"]
            if len(records[j]["sequence"]) == len(seq) and records[j]["sample_phase"] == phase]
    counts = np.sum([m for _, _, m in refs], axis=0)
    if not refs or np.any(counts[spectra[i][2]] == 0):
        raise ValueError("Incomplete training-template coverage")
    ref = np.sum([normalized(t, m) for t, _, m in refs], axis=0) / counts.clip(min=1)
    return ref, len(refs)


def evaluate(records, folds, spectra):
    measurements, contrasts = [], []
    for fold, split in enumerate(folds):
        training = {records[j]["sequence"] for j in split["train"]}
        for i in split["test"]:
            seq, phase = records[i]["sequence"], records[i]["sample_phase"]
            if seq in training:
                raise ValueError("Sequence shared between training and test")
            group = dict(sequence=seq, length=len(seq), phase=phase, fold=fold)
            y, p, mask = spectra[i]

            def matches(j):
                return (len(records[j]["sequence"]) == len(seq)
                        and records[j]["sample_phase"] == phase)

            # Only experimental arrays are reused across folds for the reference.
            ref, count = training_mean(records, split, spectra, i)
            model, baseline = cosine(y, p, mask), cosine(y, ref, mask)
            measurements.append(dict(**group, train_count=count, model=model,
                                     baseline=baseline, gain=model - baseline))
            for j in split["test"]:
                other = records[j]["sequence"]
                if not matches(j) or other == seq:
                    continue
                _, alt, alt_mask = spectra[j]
                shared = mask & alt_mask
                margin = cosine(y, p, shared) - cosine(y, alt, shared)
                contrasts.append(dict(**group, other=other, margin=margin,
                                      same_composition=sorted(seq) == sorted(other),
                                      win=float(margin > 0) + .5 * (margin == 0)))
    return measurements, contrasts


def per_sequence(rows, field):
    # Average alternatives within a query, then phases within each sequence.
    by_query, by_sequence = defaultdict(list), defaultdict(list)
    for row in rows:
        by_query[row["sequence"], row["phase"]].append(row[field])
    for (seq, _), values in sorted(by_query.items()):
        by_sequence[seq].append(np.mean(values))
    return np.array([np.mean(v) for v in by_sequence.values()])


def residue_groups(measurements):
    """Condition on presence, counting repeated residues only once per sequence."""
    for phase in ("pooled", "solid", "liquid"):
        for aa in "ACDEFGHIKLMNPQRSTVWY":
            for length in (2, 3, 4):
                sample = [r for r in measurements if aa in r["sequence"]
                          and r["length"] == length and phase in ("pooled", r["phase"])]
                seqs = sorted({r["sequence"] for r in sample})
                scores = {field: per_sequence(sample, field).mean() if sample else None
                          for field in ("model", "baseline", "gain")}
                yield dict(residue=aa, length=length, phase=phase, sequences=len(seqs),
                           spectra=len(sample), **scores, members=" ".join(seqs))


def terminal_extensions(measurements):
    """Keep all nested chains with a common measurement condition, including overlaps."""
    for phase in ("solid", "liquid"):
        rows = {r["sequence"]: r for r in measurements if r["phase"] == phase}
        for tet in sorted(s for s in rows if len(s) == 4):
            for tri in sorted({tet[1:], tet[:-1]} & rows.keys()):
                for di in sorted({tri[1:], tri[:-1]} & rows.keys()):
                    chain = (di, tri, tet)
                    yield dict(phase=phase, chain=" -> ".join(chain),
                               **{f"{key}_{len(seq)}": rows[seq][key] for seq in chain
                                  for key in ("fold", "model", "baseline", "gain")})


def summarize(measurements, contrasts):
    rng = np.random.default_rng(624)
    summary, boot = [], {}
    for length in (2, 3, 4):
        obs = [r for r in measurements if r["length"] == length]
        pairs = [r for r in contrasts if r["length"] == length]
        gain = per_sequence(obs, "gain")
        boot[length] = rng.choice(gain, (10000, len(gain))).mean(axis=1)
        lo, hi = np.quantile(boot[length], [.025, .975])
        summary.append(dict(length=length, sequences=len(gain), spectra=len(obs),
                            model=per_sequence(obs, "model").mean(),
                            baseline=per_sequence(obs, "baseline").mean(),
                            gain=gain.mean(), ci_low=lo, ci_high=hi, improved=int((gain > 0).sum()),
                            queries=len({(r["sequence"], r["phase"]) for r in pairs}),
                            comparisons=len(pairs), win_rate=per_sequence(pairs, "win").mean(),
                            margin=per_sequence(pairs, "margin").mean()))
    # Conditional on the fitted models. These intervals do not include retraining variance.
    diff = boot[4] - boot[2]
    print("4-mer minus 2-mer gain, sequence bootstrap 95% interval:", np.quantile(diff, [.025, .975]))
    return summary


def main():
    folds = json.loads((DATA / "folds.json").read_text())
    records = json.loads((DATA / "records.json").read_text())
    obs, contrasts = evaluate(records, folds, load_spectra(folds))
    with (RESULTS / "out_of_fold.csv").open() as stream:
        expected = {(r["sequence"], r["sample_phase"]): float(r["cosine"])
                    for r in csv.DictReader(stream)}
    if len(obs) != len(expected) or len(expected) != 97:
        raise ValueError("Unexpected cohort")
    for r in obs:
        np.testing.assert_allclose(r["model"], expected[r["sequence"], r["phase"]], atol=1e-6)
    summary = summarize(obs, contrasts)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("measurements", obs), ("contrasts", contrasts), ("summary", summary),
                       ("residue_groups", list(residue_groups(obs))),
                       ("terminal_extensions", list(terminal_extensions(obs)))):
        with (OUTPUT / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print((OUTPUT / "summary.csv").read_text())


if __name__ == "__main__":
    main()
