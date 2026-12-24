"""Rank exploratory IR test triplets by separation of all three experimental spectra.

Require one canonical molecular identity, three distinct recorded metadata
patterns, identical harmonic inputs and a common valid mask. Do not smooth targets.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import pickle

import lmdb
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ["sample_phase", "preparation", "matrix_high", "matrix_low", "matrix_boundary_cm1"]


def cosine(a, b, mask):
    a, b = a[mask].astype(float), b[mask].astype(float)
    a, b = a-a.min(), b-b.min()
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den > 0 else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/metadata_triplet_search")
    args = parser.parse_args()
    groups = defaultdict(list)
    dataset = ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb"
    predictions = ROOT / "results/harmonet_seam_final/predictions_exp_ir_epoch99.npz"
    with np.load(predictions) as p, lmdb.open(str(dataset), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        assert len(set(p["sample_index"])) == len(p["sample_index"])
        smoothed = np.maximum(savgol_filter(p["pred"].astype(float), 19, 4, axis=-1), 0)
        for j, idx in enumerate(p["sample_index"]):
            r = pickle.loads(txn.get(str(int(idx)).encode()))
            smiles = r["canonical_smiles"]
            if "." in smiles or not r.get("full_ml_valid") or not r.get("eqv3_optimization_converged"):
                continue
            assert r["modality"] == "ir"
            mask = p["mask"][j].astype(bool)
            assert np.array_equal(mask, r["valid_mask"])
            assert np.allclose(p["target"][j], r["experimental_spectrum"], equal_nan=True)
            groups[smiles].append(dict(idx=int(idx), source=r["source"],
                metadata=tuple(str(r.get(k)) for k in FIELDS),
                y=p["target"][j].copy(), pred=smoothed[j], mask=mask,
                h=np.asarray(r["harmonic_spectrum"])))
    rows = []
    for smiles, records in groups.items():
        if len(set(r["metadata"] for r in records)) < 3:
            continue
        for triple in combinations(records, 3):
            if len(set(r["metadata"] for r in triple)) != 3:
                continue
            mask = np.logical_and.reduce([r["mask"] for r in triple])
            if mask.sum() < 900 or not all(np.allclose(triple[0]["h"], r["h"]) for r in triple):
                continue
            pairs = [cosine(a["y"], b["y"], mask) for a,b in combinations(triple,2)]
            scores = [cosine(r["pred"],r["y"],mask) for r in triple]
            if not np.isfinite(pairs+scores).all():
                continue
            row = dict(smiles=smiles, common_valid_points=int(mask.sum()),
                       pair_12=pairs[0], pair_13=pairs[1], pair_23=pairs[2],
                       max_pair_cosine=max(pairs), mean_pair_cosine=float(np.mean(pairs)),
                       min_prediction_cosine=min(scores))
            for i,(r,score) in enumerate(zip(triple,scores),1):
                row.update({f"id_{i}":r["idx"], f"source_{i}":r["source"],
                            f"metadata_{i}":" / ".join(r["metadata"]),f"prediction_{i}":score})
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["max_pair_cosine", "mean_pair_cosine"])
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "triplets.csv", index=False)
    audit = dict(dataset=str(dataset), predictions=str(predictions), n_triplets=len(frame),
                 n_molecules=int(frame.smiles.nunique()), sg="predictions only: window19 order4, clamp>=0",
                 metric="min-subtracted cosine, same common valid full-spectrum mask for all comparisons",
                 selection="exploratory minimax experimental-pair cosine; prediction thresholds reported separately")
    (args.output / "summary.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))
    for threshold in [.95,.90,0.]:
        keep=frame[frame.min_prediction_cosine>=threshold].drop_duplicates("smiles").head(12)
        print(f"\nMIN PREDICTION {threshold}\n{keep.to_string(index=False)}")


if __name__ == "__main__":
    main()
