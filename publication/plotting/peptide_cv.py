"""Verified out-of-fold Raman predictions shared by Figures 5F and S5."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from utils.spectral_postprocessing import smooth_prediction

ROOT = Path(__file__).resolve().parents[2]
RUN = "peptide-raman-powder-solution-cv5-v1"
DATA = ROOT / "datasets" / RUN
RESULTS = ROOT / "results" / RUN
DISPLAY_RANGE = (400, 3200)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_spectra():
    """Index by sequence and phase. Never choose a training or validation spectrum."""
    records = json.loads((DATA / "records.json").read_text())
    folds = json.loads((DATA / "folds.json").read_text())
    with (RESULTS / "out_of_fold.csv").open() as stream:
        scores = {(int(r["fold"]), r["sequence"], r["sample_phase"]): float(r["cosine"])
                  for r in csv.DictReader(stream)}
    cases, sources, tested = {}, [], set()
    grid = np.load(DATA.with_name(RUN + "-fold0") / "grid.npy")
    if len(folds) != 5 or len(scores) != 97:
        raise ValueError("Incomplete peptide cross-validation export")
    for fold, split in enumerate(folds):
        train, val, test = ({records[i]["sequence"] for i in split[part]}
                            for part in ("train", "val", "test"))
        if train & val or (train | val | tested) & test or len(test) != 12:
            raise ValueError(f"Invalid peptide split in fold {fold}")
        tested.update(test)
        folder = RESULTS / f"fold{fold}"
        source = folder / "test_sg14.npz"
        info = json.loads((folder / "test_checkpoint.json").read_text())
        sources.append(dict(fold=fold, checkpoint=info["checkpoint"], device=info["device"],
                            source=str(source.relative_to(ROOT)), sha256=digest(source)))
        np.testing.assert_array_equal(grid, np.load(DATA.with_name(f"{RUN}-fold{fold}") / "grid.npy"))
        with np.load(source) as data:
            params = json.loads(data["postprocessing"].item())
            if (params["sg_window"], params["sg_order"]) != (14, 3):
                raise ValueError(f"Unexpected smoothing in fold {fold}")
            ids = data["sample_index"].ravel()
            np.testing.assert_array_equal(np.sort(ids), np.arange(len(split["test"])))
            pred, exp, masks = data["pred"], data["target"], data["mask"].astype(bool)
            np.testing.assert_allclose(pred, smooth_prediction(data["pred_raw"], 14, 3), atol=1e-6)
        for i, prediction, target, mask in zip(ids, pred, exp, masks, strict=True):
            record = records[split["test"][i]]
            key = record["sequence"], record["sample_phase"]
            if key in cases or not mask.any() or mask.shape != grid.shape:
                raise ValueError(f"Duplicate record or invalid mask for {key}")
            curves = np.stack([prediction[mask], target[mask]]).astype(float).clip(min=0)
            curves -= curves.min(axis=1, keepdims=True)
            norms = np.linalg.norm(curves, axis=1)
            if not np.isfinite(norms).all() or not norms.all():
                raise ValueError(f"Invalid spectrum for {key}")
            score = scores.pop((fold, *key))
            np.testing.assert_allclose(curves[0] @ curves[1] / norms.prod(), score, atol=1e-6)
            cases[key] = dict(sequence=key[0], phase=key[1], fold=fold, cosine=score, grid=grid,
                              mask=mask, prediction=prediction, experiment=target)
    if scores or Counter(p for s, p in cases) != {"solid": 60, "liquid": 37}:
        raise ValueError("Expected one powder spectrum per sequence and 37 solution spectra")
    return cases, dict(dataset=RUN, folds=sources, sequences=len(tested), records=len(cases),
                       sg_window=14, sg_order=3, test_mean_cosine=np.mean([c["cosine"] for c in cases.values()]),
                       protocol="Sequence-grouped fivefold tests. SG(14,3) verified against raw predictions. "
                                "Cosines use all measured points. Display range 400-3200 cm-1.")


def describe(case):
    return {key: case[key] for key in ("sequence", "phase", "fold", "cosine")}
