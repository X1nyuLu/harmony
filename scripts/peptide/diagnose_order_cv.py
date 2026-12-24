"""Check whether the five fitted Raman models resolve measured residue-order pairs.

For each matched pair compare models trained on both members to the model
that held out both. Training-set fits are diagnostics, not test scores.
"""
import csv
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

import regression_eval as ev
from scripts.peptide.analyze_length_cv import DATA, OUTPUT, RESULTS, ROOT, RUN, load_spectra
from scripts.peptide.diagnose_mean_spectra import shape, unit


def pairs_in(records, ids):
    for i, j in combinations(ids, 2):
        a, b = records[i], records[j]
        if (a["sample_phase"] == b["sample_phase"] and a["sequence"] != b["sequence"]
                and sorted(a["sequence"]) == sorted(b["sequence"])):
            yield i, j


def predict(model, loader, y, mask, ids):
    raw, target, valid, indices = ev.collect_predictions(model, loader, "exp_raman", torch.device("cpu"))
    np.testing.assert_array_equal(indices, np.arange(len(ids)))
    np.testing.assert_array_equal(valid, mask)
    np.testing.assert_allclose(y[mask], target[mask])
    return raw, ev.smooth_prediction(raw, 14, 3)


def check_pair(records, fold, split, i, j, arrays, masks):
    common = masks[i] & masks[j]
    curves = {k: (shape(x[i], common), shape(x[j], common)) for k, x in arrays.items()}
    a, b = curves["experimental"]
    row = dict(fold=fold, split=split, first=records[i]["sequence"],
               second=records[j]["sequence"], phase=records[i]["sample_phase"],
               experimental=a @ b)
    for key, (p, q) in curves.items():
        if key == "experimental":
            continue
        row[key + "_pair"] = p @ q
        row[key + "_matched"] = (a @ p + b @ q) / 2
        row[key + "_swapped"] = (a @ q + b @ p) / 2
        row[key + "_margin"] = (a - b) @ (p - q) / 2
        row[key + "_difference_cosine"] = unit(a - b) @ unit(p - q)
        row[key + "_amplitude"] = np.linalg.norm(p - q) / np.linalg.norm(a - b)
        row[key + "_wins"] = int(a @ p > a @ q) + int(b @ q > b @ p)
    return row


def summarize(rows):
    """Weight each pair and phase equally after averaging repeated training fits."""
    summary = []
    keys = list(rows[0])[5:]
    for split in ("test", "train"):
        groups = defaultdict(list)
        for row in rows:
            if row["split"] == split and len(row["first"]) == 2:
                groups[row["first"], row["second"], row["phase"]].append(row)
        if len(groups) != 6:
            raise ValueError("Expected three reciprocal dipeptides in each phase")
        stats = {key: np.mean([np.mean([r[key] for r in group]) for group in groups.values()])
                 for key in keys}
        for stage in ("harmonic", "pretrained", "raw", "tuned"):
            summary.append(dict(split=split, stage=stage, pair_conditions=len(groups),
                                pair_fits=sum(map(len, groups.values())), experimental=stats["experimental"],
                                accuracy=stats[stage + "_wins"] / 2,
                                **{k: stats[stage + "_" + k] for k in
                                   ("pair", "matched", "swapped", "margin", "difference_cosine", "amplitude")}))
    with (OUTPUT / "order_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    records = json.loads((DATA / "records.json").read_text())
    folds = json.loads((DATA / "folds.json").read_text())
    build = json.loads((DATA / "build.json").read_text())
    saved = load_spectra(folds)
    cpu = torch.device("cpu")
    base = ev.load_model(build["base_checkpoint"], cpu)
    rows = []
    for f, fold in enumerate(folds):
        checkpoint = json.loads((RESULTS / f"fold{f}/test_checkpoint.json").read_text())["checkpoint"]
        tuned = ev.load_model(str(ROOT / checkpoint), cpu)
        for split in ("test", "train"):
            pairs = list(pairs_in(records, fold[split]))
            if not pairs:
                continue
            path = ev._lmdb_path(f"{RUN}-fold{f}", split)
            h, exp, masks, indices = ev.collect_dft_and_exp(path, "exp_raman")
            np.testing.assert_array_equal(indices, np.arange(len(fold[split])))
            ids = sorted({i for pair in pairs for i in pair})
            local = [fold[split].index(i) for i in ids]
            loader = ev.TorchDataLoader(torch.utils.data.Subset(ev.ExpSpecDataset(path), local),
                                        batch_size=16, num_workers=0,
                                        collate_fn=ev.metadata_collater_for_lmdb(path))
            y, m = exp[local], masks[local]
            _, before = predict(base, loader, y, m, ids)
            raw, after = predict(tuned, loader, y, m, ids)
            del loader
            for n, i in enumerate(ids):
                orig, oof, valid = saved[i]
                np.testing.assert_array_equal(m[n], valid)
                np.testing.assert_allclose(y[n, valid], orig[valid])
                if split == "test":
                    np.testing.assert_allclose(after[n], oof, atol=1e-5, rtol=1e-4)
            arrays = dict(experimental=y, harmonic=h[local], pretrained=before, raw=raw, tuned=after)
            indexed = {k: dict(zip(ids, v)) for k, v in arrays.items()}
            for i, j in pairs:
                rows.append(check_pair(records, f, split, i, j, indexed, dict(zip(ids, m))))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "order_train_test.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    print((OUTPUT / "order_summary.csv").read_text())


if __name__ == "__main__":
    main()
