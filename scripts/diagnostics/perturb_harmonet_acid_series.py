"""Fixed-checkpoint harmonic, metadata and graph interventions on held-out acids.

No training or Stage-A inference. Crossed graph/harmonic inputs are deliberate
inconsistencies, not physical molecules. Perturbed harmonic inputs have no new
experimental ground truth; scores to the original target are sensitivity only.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from regression_eval import load_model
from utils.dataloader import ExpSpecDataset
from utils.metadata import metadata_collater_for_lmdb

DATASET = ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb"
CHECKPOINT = ROOT / "checkpoints/harmospec-v3-eqv3-fullml-direct-force/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-18-06-17-36396b/epoch99.pth"
CACHE = ROOT / "results/harmonet_seam_final/predictions_exp_ir_epoch99.npz"
GROUPS = [[1368, 2894, 2893], [878, 2692, 2693], [1153, 3255]]
CONDITION_GROUPS = {"gas": [1368, 878, 1153], "kbr": [2894, 2692],
                    "ccl4": [2893, 2693]}
WAVE = np.linspace(400, 4000, 1024)
REGIONS = {"carbonyl": (1600., 1850.), "fingerprint": (950., 1300.)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window(bounds, taper=25.):
    low, high = bounds
    weight = np.zeros_like(WAVE)
    inside = (WAVE >= low) & (WAVE <= high)
    edge = np.minimum(WAVE - low, high - WAVE)
    weight[inside] = .5 * (1 - np.cos(np.pi * np.clip(edge[inside] / taper, 0, 1)))
    return weight


def perturb(curve, operation, value, region):
    if operation == "global_scale":
        return curve * value
    weight = window(REGIONS[region])
    if operation == "shift":
        changed = np.interp(WAVE - value, WAVE, curve, left=0, right=0)
    elif operation == "scale":
        changed = curve * value
    else:
        raise ValueError(operation)
    return np.maximum(curve + weight * (changed - curve), 0)


def shape(curve, mask):
    x = curve[mask].astype(float)
    span = np.ptp(x)
    if span <= 1e-12:
        raise ValueError("Degenerate spectrum")
    return (x - x.min()) / span


def cosine(a, b, mask):
    a, b = shape(a, mask), shape(b, mask)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def band_features(curve, mask, bounds=(1600, 1850)):
    selected = mask & (WAVE >= bounds[0]) & (WAVE <= bounds[1])
    x, y = WAVE[selected], np.maximum(curve[selected], 0)
    if not len(y) or y.sum() <= 0:
        return dict(peak_cm1=np.nan, centroid_cm1=np.nan, area_fraction=np.nan)
    return dict(peak_cm1=float(x[y.argmax()]),
                centroid_cm1=float(x @ y / y.sum()),
                area_fraction=float(y.sum() / np.maximum(curve[mask], 0).sum()))


def build_experiments(samples):
    specs, inputs = [], []

    def add(kind, base, graph=None, harmonic=None, metadata=None,
            operation="none", value=0., region="none", condition=""):
        graph = base if graph is None else graph
        harmonic = base if harmonic is None else harmonic
        metadata = base if metadata is None else metadata
        sample = samples[graph].clone()
        sample.metadata_record = copy.deepcopy(samples[metadata].metadata_record)
        sample.ir = samples[harmonic].ir.clone()
        sample.exp_ir = samples[base].exp_ir.clone()
        sample.mask = samples[base].mask.clone()
        if operation != "none":
            h = sample.ir.numpy().ravel().astype(float)
            sample.ir = torch.from_numpy(perturb(h, operation, value, region)).float()[None]
        specs.append(dict(run_id=len(specs), kind=kind, base_record=base,
                          graph_record=graph, harmonic_record=harmonic,
                          metadata_record=metadata, operation=operation,
                          value=value, region=region, condition=condition))
        inputs.append(sample)

    for group in GROUPS:
        for idx in group:
            add("baseline", idx)
            for region in REGIONS:
                for delta in [-20., -10., 0., 10., 20.]:
                    add("harmonic", idx, operation="shift", value=delta, region=region)
                for factor in [0., .5, .75, 1., 1.25, 1.5]:
                    add("harmonic", idx, operation="scale", value=factor, region=region)
            for factor in [.5, 2.]:
                add("negative_control", idx, operation="global_scale", value=factor)
            for donor in group:
                add("metadata", idx, metadata=donor)
    for condition, indices in CONDITION_GROUPS.items():
        for graph in indices:
            for harmonic in indices:
                add("structure", graph, graph=graph, harmonic=harmonic,
                    metadata=indices[0], condition=condition)
    return specs, inputs


def evaluate(specs, inputs, raw, samples, cached):
    sg = np.maximum(savgol_filter(raw.astype(float), 19, 4, axis=-1), 0)
    baseline = {s["base_record"]: i for i, s in enumerate(specs) if s["kind"] == "baseline"}
    cache_errors = {str(idx): float(np.max(abs(raw[j] - cached[idx])))
                    for idx, j in baseline.items()}
    if max(cache_errors.values()) > 2e-5:
        raise ValueError(f"Saved baseline mismatch: {cache_errors}")
    checks = {"cached_baseline_max_abs": cache_errors}
    rows = []
    for i, spec in enumerate(specs):
        idx = spec["base_record"]
        base_j = baseline[idx]
        mask = samples[idx].mask.numpy().ravel().astype(bool)
        target = samples[idx].exp_ir.numpy().ravel()
        h = inputs[i].ir.numpy().ravel().astype(float)
        effective = h / max(h.max(), 1e-8)
        h0 = inputs[base_j].ir.numpy().ravel().astype(float)
        effective0 = h0 / max(h0.max(), 1e-8)
        local = mask & (window(REGIONS.get(spec["region"], REGIONS["carbonyl"])) > 0)
        for label, predictions in [("raw", raw), ("sg19_4", sg)]:
            y, y0 = predictions[i], predictions[base_j]
            row = dict(spec, postprocessing=label,
                       cosine_to_original_target=cosine(y, target, mask),
                       cosine_to_baseline_prediction=cosine(y, y0, mask),
                       prediction_rms_change=float(np.sqrt(np.mean((y[mask]-y0[mask])**2))),
                       local_rms_change=float(np.sqrt(np.mean((y[local]-y0[local])**2))),
                       outside_rms_change=float(np.sqrt(np.mean((y[mask & ~local]-y0[mask & ~local])**2))),
                       effective_input_rms_change=float(np.sqrt(np.mean((effective[mask]-effective0[mask])**2))),
                       effective_input_outside_rms_change=float(np.sqrt(np.mean(
                           (effective[mask & ~local]-effective0[mask & ~local])**2))),
                       input_peak_ratio=float(h.max()/h0.max()),
                       **{f"carbonyl_{k}": v for k, v in band_features(y, mask).items()})
            for name, bounds in REGIONS.items():
                before = band_features(y0, mask, bounds)
                after = band_features(y, mask, bounds)
                hi = band_features(effective, mask, bounds)
                hi0 = band_features(effective0, mask, bounds)
                row[name+"_centroid_change_cm1"] = after["centroid_cm1"]-before["centroid_cm1"]
                row[name+"_area_fraction_change"] = after["area_fraction"]-before["area_fraction"]
                row[name+"_input_centroid_change_cm1"] = hi["centroid_cm1"]-hi0["centroid_cm1"]
            if spec["kind"] == "metadata":
                donor = spec["metadata_record"]
                joint = mask & samples[donor].mask.numpy().ravel().astype(bool)
                row["cosine_to_condition_matched_target"] = cosine(
                    y, samples[donor].exp_ir.numpy().ravel(), joint)
                row["cosine_to_original_target_common_mask"] = cosine(y, target, joint)
            rows.append(row)
    checks["negative_control_max_abs"] = max(
        float(np.max(abs(raw[i]-raw[baseline[s["base_record"]]])))
        for i, s in enumerate(specs) if s["kind"] == "negative_control")
    checks["metadata_native_max_abs"] = max(
        float(np.max(abs(raw[i]-raw[baseline[s["metadata_record"]]])))
        for i, s in enumerate(specs) if s["kind"] == "metadata")
    checks["structure_diagonal_max_abs"] = max(
        float(np.max(abs(raw[i]-raw[baseline[s["base_record"]]])))
        for i, s in enumerate(specs)
        if s["kind"] == "structure" and s["graph_record"] == s["harmonic_record"])
    for key in ["negative_control_max_abs", "metadata_native_max_abs", "structure_diagonal_max_abs"]:
        if checks[key] > 2e-5:
            raise ValueError(f"Failed control: {key} = {checks[key]}")
    return pd.DataFrame(rows), sg, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "results/harmonet_acid_perturbations")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(624)
    dataset = ExpSpecDataset(str(DATASET))
    collate = metadata_collater_for_lmdb(DATASET)
    assert collate is not None
    samples = {idx: dataset[idx] for group in GROUPS for idx in group}
    with dataset.env.begin() as txn:
        records = {idx: pickle.loads(txn.get(str(idx).encode())) for idx in samples}
    for group in GROUPS:
        assert len({records[i]["canonical_smiles"] for i in group}) == 1
        for i in group:
            assert records[i]["modality"] == "ir"
            assert records[i]["full_ml_valid"] and records[i]["eqv3_optimization_converged"]
            assert torch.equal(samples[i].ir, samples[group[0]].ir)
    specs, inputs = build_experiments(samples)
    model = load_model(str(CHECKPOINT), args.device)
    predictions = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(inputs), args.batch_size), desc="Fixed-model interventions"):
            batch = collate(inputs[start:start+args.batch_size]).to(args.device)
            predictions.append(model(batch, return_loss=False)["hidden_states"].cpu().numpy())
    raw = np.concatenate(predictions)
    assert raw.shape == (len(specs), 1024) and np.isfinite(raw).all()
    with np.load(CACHE) as cache:
        cached = {}
        for idx in samples:
            positions = np.flatnonzero(cache["sample_index"] == idx)
            assert len(positions) == 1
            j = positions[0]
            assert np.allclose(cache["target"][j], samples[idx].exp_ir.numpy().ravel(), equal_nan=True)
            assert np.array_equal(cache["mask"][j], samples[idx].mask.numpy().ravel())
            cached[idx] = cache["pred"][j]
    metrics, sg, checks = evaluate(specs, inputs, raw, samples, cached)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(specs).to_csv(args.output / "experiments.csv", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    ids = list(samples)
    np.savez_compressed(args.output / "spectra.npz", wavenumber=WAVE,
                        pred_raw=raw, pred_sg=sg,
                        harmonic=np.stack([s.ir.numpy().ravel() for s in inputs]),
                        record_indices=ids,
                        targets=np.stack([samples[i].exp_ir.numpy().ravel() for i in ids]),
                        masks=np.stack([samples[i].mask.numpy().ravel() for i in ids]))
    selected = [{"record_index": idx, **{k: records[idx][k] for k in (
        "record_id", "canonical_smiles", "sample_phase", "preparation", "matrix_high", "matrix_low")}}
        for idx in ids]
    audit = dict(checkpoint=str(CHECKPOINT.relative_to(ROOT)), checkpoint_sha256=sha256(CHECKPOINT),
                 dataset=str(DATASET.relative_to(ROOT)), cached_predictions_sha256=sha256(CACHE),
                 script_sha256=sha256(__file__), device=args.device,
                 torch_version=torch.__version__, batch_size=args.batch_size,
                 n_forward_inputs=len(specs), regions=REGIONS, window_taper_cm1=25,
                 selection=selected, checks=checks,
                 metadata_contract_sha256={name: sha256(DATASET.parent / name) for name in
                    ["metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json"]},
                 protocol="Raw outputs primary; SG(19,4) secondary; cosine uses valid-range min-max normalization",
                 caveats=["Exploratory test-set interventions; not validation-tuned hyperparameters",
                          "Finite-window spectral warping, not perturbation of individual normal modes",
                          "Local edits can change the global maximum and therefore rescale unedited regions at model input",
                          "Modified spectra and crossed graph/harmonic inputs have no physical target",
                          "Original-target scores for inconsistent inputs measure sensitivity, not predictive accuracy",
                          "Metadata swaps include values and availability/inference status",
                          "Metadata-native agreement is an implementation control, not independent evidence of generalization",
                          "NIST/SDBS acquisition and processing may confound condition contrasts"])
    (args.output / "summary.json").write_text(json.dumps(audit, indent=2) + "\n")
    dataset.env.close()
    print(json.dumps({"output": str(args.output), "n_forward_inputs": len(specs), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
