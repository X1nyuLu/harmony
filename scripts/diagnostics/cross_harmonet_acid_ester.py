"""Exploratory held-out acid/ester graph × harmonic crossing, fixed Film metadata.

Pair selected for differing spectra and strong native predictions, not an unbiased
test cohort. Reuse Stage-A spectra; run the frozen seam model and one SG(19,4) pass.
"""
import argparse
import copy
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.diagnostics.perturb_harmonet_acid_series import (
    DATASET, CHECKPOINT, CACHE, WAVE, cosine, sha256,
)
from regression_eval import load_model
from utils.dataloader import ExpSpecDataset
from utils.metadata import metadata_collater_for_lmdb
from scripts.plotting.plot_harmonet_acid_perturbations import structure_quadrants
from publication.plotting.style import apply_manuscript_style

IDS = [2690, 2034]
NAMES = ["cyclohexylacetic acid", "methyl cyclohexylacetate"]
OUTPUT = ROOT / "results/harmonet_acid_ester_crossing"
FIGURES = ROOT / "publication/generated/metadata_cases/acid_ester_crossing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(624)
    dataset = ExpSpecDataset(str(DATASET))
    samples = {i: dataset[i] for i in IDS}
    with dataset.env.begin() as txn:
        records = {i: pickle.loads(txn.get(str(i).encode())) for i in IDS}
    fields = ["source", "sample_phase", "preparation", "matrix_high", "matrix_low",
              "matrix_boundary_cm1", "metadata_available", "metadata_inferred"]
    for key in fields:
        assert str(records[IDS[0]].get(key)) == str(records[IDS[1]].get(key)), key
    for r in records.values():
        assert r["modality"] == "ir" and r["preparation"] == "film"
        assert r["full_ml_valid"] and r["eqv3_optimization_converged"]
    inputs = [samples[i].clone() for i in IDS]  # Native controls.
    specs = []
    for g in IDS:
        for h in IDS:
            sample = samples[g].clone()
            sample.ir = samples[h].ir.clone()
            sample.metadata_record = copy.deepcopy(samples[IDS[0]].metadata_record)
            specs.append(dict(run_id=len(specs), kind="structure", condition="film",
                              graph_record=g, harmonic_record=h, metadata_record=IDS[0]))
            inputs.append(sample)
    collate = metadata_collater_for_lmdb(DATASET)
    model = load_model(str(CHECKPOINT), args.device)
    with torch.inference_mode():
        raw_all = model(collate(inputs).to(args.device), return_loss=False)["hidden_states"].cpu().numpy()
    assert raw_all.shape == (6, 1024) and np.isfinite(raw_all).all()
    raw = raw_all[2:]
    checks = {}
    with np.load(CACHE) as cache:
        for j, idx in enumerate(IDS):
            positions = np.flatnonzero(cache["sample_index"] == idx)
            assert len(positions) == 1
            k = positions[0]
            assert np.allclose(cache["target"][k], samples[idx].exp_ir.numpy().ravel(), equal_nan=True)
            assert np.array_equal(cache["mask"][k], samples[idx].mask.numpy().ravel())
            checks[f"native_cache_max_abs_{idx}"] = float(np.max(abs(raw_all[j] - cache["pred"][k])))
            checks[f"diagonal_native_max_abs_{idx}"] = float(np.max(abs(raw[j*3] - raw_all[j])))
    assert max(checks.values()) < 2e-5, checks
    sg = np.maximum(savgol_filter(raw.astype(float), 19, 4, axis=-1, mode="interp"), 0)
    targets = np.stack([samples[i].exp_ir.numpy().ravel() for i in IDS])
    masks = np.stack([samples[i].mask.numpy().ravel().astype(bool) for i in IDS])
    common = masks.all(axis=0)
    assert common.sum() == 1024 and np.isfinite(targets[:, common]).all()
    rows = []
    effects = {}
    for mode, predictions in [("raw", raw), ("sg19_4", sg)]:
        for spec, y in zip(specs, predictions):
            c1, c2 = [cosine(y, t, common) for t in targets]
            rows.append(dict(spec, postprocessing=mode, cosine_M1=c1, cosine_M2=c2,
                             preference_M2_minus_M1=c2-c1))
        rms = lambda v: float(np.sqrt(np.mean(v[common]**2)))
        effects[mode] = dict(graph_only_rms=rms(predictions[2]-predictions[0]),
                             harmonic_only_rms=rms(predictions[1]-predictions[0]),
                             both_rms=rms(predictions[3]-predictions[0]),
                             interaction_rms=rms(predictions[3]-predictions[2]-predictions[1]+predictions[0]))
    bundle = dict(wavenumber=WAVE, pred_raw=raw, pred_sg=sg, record_indices=np.array(IDS),
                  targets=targets, masks=masks,
                  harmonic=np.stack([s.ir.numpy().ravel() for s in inputs[2:]]))
    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "spectra.npz", **bundle)
    pd.DataFrame(specs).to_csv(args.output / "experiments.csv", index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    summary = dict(dataset=str(DATASET), checkpoint=str(CHECKPOINT), checkpoint_sha256=sha256(CHECKPOINT),
                   script_sha256=sha256(__file__), record_indices=IDS, names=NAMES,
                   smiles=[records[i]["canonical_smiles"] for i in IDS],
                   metadata={k: records[IDS[0]][k] for k in fields if k != "matrix_boundary_cm1"},
                   common_valid_points=int(common.sum()), checks=checks, effects=effects,
                   experimental_pair_cosine=cosine(*targets, common),
                   postprocessing="one SG(19,4) pass, mode=interp, nonnegative clamp; targets unchanged",
                   metric="min-max shape cosine on common valid full spectrum",
                   caveat="Exploratory selected pair; off-diagonal inputs have no physical experimental target")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    apply_manuscript_style(ROOT)
    structure_quadrants(pd.DataFrame(specs), bundle, args.figures,
                        groups={"Film": IDS}, molecule_names=NAMES)
    dataset.env.close()
    print(metrics.to_string(index=False))
    print(json.dumps(dict(checks=checks, effects=effects), indent=2))


if __name__ == "__main__":
    main()
