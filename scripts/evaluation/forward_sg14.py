"""Rebuild Fig. 4D and S4 from unsmoothed, record-aligned HarmoSpec outputs."""
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

from utils.spectral_postprocessing import smooth_prediction

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "publication/generated/direct_harmonic"
CACHE = ROOT / "results/figure4_efficiency/sg14_3_v1"
TIMING = ROOT / "results/benchmark_seam99_sg14"
SEAM = "2026-09-18-06-17-36396b/epoch99.pth"


def is_seam_checkpoint(path):
    """Accept the historical run or the matching exported Safetensors bytes."""
    if str(path).endswith(SEAM):
        return True
    path = Path(path)
    if path.name != "harmonet.safetensors" or not path.is_file():
        return False
    manifest = json.loads((ROOT / "models/release/manifest.json").read_text())
    expected = next(f["sha256"] for f in manifest["files"] if f["path"] == "checkpoints/harmonet.safetensors")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def get_timing(panel, *, for_figure=True):
    """Only consume complete matching measurements. Missing latency stays missing."""
    n = 45 if panel else 1921
    path = TIMING / ("panel45/summary.json" if panel else "full.json")
    if not path.exists():
        return np.nan
    data = json.loads(path.read_text())
    cfg = data["configuration"]
    checkpoint = data["checkpoints"]["harmonet"] if panel else cfg["harmonet_checkpoint"]
    if (data["requested_molecules"] != n or data["completed_molecules"] != n
            or data["failed_molecules"] or not is_seam_checkpoint(checkpoint)
            or (cfg["savgol_window"], cfg["savgol_order"]) != (14, 3)):
        raise ValueError(f"Unexpected benchmark or incomplete coverage in {path}")
    if panel:
        ids = pd.read_csv(path.with_name("per_sample.csv")).record_index
        expected = pd.read_csv(ROOT / "scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv")
        if sorted(ids) != sorted(expected.record_index):
            raise ValueError("Changed gas panel")
        seconds = data["timing_seconds"]["end_to_end_seconds"]["mean"]
    else:
        if (data["experimental_spectra_emitted"] != 3842
                or cfg["stage_b_batch_size"] != 1 or cfg["opt_batch_size"] != 1
                or data["source_split"] != "test" or data["source_dataset"] != "harmospec-v3"
                or Path(cfg["benchmark_molecule_csv"] or "").name != "dft_timing_per_molecule.csv"):
            raise ValueError("Expected serial joint spectrum benchmark")
        seconds = data["seconds_per_molecule_for_both_modalities"]
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(path)
    gpu = data["hardware"].get("gpu_name" if panel else "gpu")
    if for_figure and gpu != "NVIDIA H100 80GB HBM3":
        print(f"Keeping separate timing for {gpu or 'CPU'} in {path} (historical GPU: H100 80GB HBM3)")
        return np.nan
    return seconds


def scores(path, reference):
    with np.load(path) as z:
        for key in ("sample_index", "mask", "target"):
            np.testing.assert_array_equal(z[key], reference[key])
        if "pred_raw" not in z and "postprocessing" in z:
            raise ValueError(f"Raw predictions required for {path}")
        raw = z["pred_raw"] if "pred_raw" in z else z["pred"]
        pred = smooth_prediction(raw, 14, 3)
        if "pred_raw" in z:
            np.testing.assert_allclose(pred, z["pred"], atol=1e-6)
    values = []
    for y, p, mask in zip(reference["target"], pred, reference["mask"], strict=True):
        valid = mask.astype(bool) & np.isfinite(y) & np.isfinite(p)
        a, b = np.maximum(y[valid], 0), p[valid]
        if min(np.ptp(a), np.ptp(b)) <= 1e-12:
            raise ValueError(f"Constant spectrum in {path}")
        values.append(1 - cosine((a-a.min()) / np.ptp(a), (b-b.min()) / np.ptp(b)))
    return np.array(values)


def paired_stats(frame, task):
    """Cluster-bootstrap molecules, retaining record weighting of the point estimate."""
    groups = frame.groupby("canonical_smiles").gain.agg(["sum", "size"])
    rng = np.random.default_rng(624)
    replicates = []
    for _ in range(50):
        idx = rng.integers(len(groups), size=(100, len(groups)))
        replicates.extend(groups["sum"].to_numpy()[idx].sum(1) /
                          groups["size"].to_numpy()[idx].sum(1))
    lo, hi = np.quantile(replicates, [.025, .975])
    return dict(task=task, records=len(frame), molecules=len(groups),
                gain=frame.gain.mean(), ci_low=lo, ci_high=hi)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    routes = pd.read_csv(OUT / "cross_route_means.csv")
    previous = pd.read_csv(OUT / "progressive_replacement.csv")
    progressive, paired, contrasts = [], [], []
    for task, n in [("exp_ir", 3343), ("exp_raman", 252)]:
        with np.load(ROOT / f"results/harmonet_seam_final/predictions_{task}_epoch99.npz") as z:
            ref = {k: z[k] for k in ("sample_index", "mask", "target")}
        if len(np.unique(ref["sample_index"])) != n:
            raise ValueError("Incomplete test split")
        means, per_record = {}, {}
        for i, row in routes[routes.task == task].iterrows():
            epoch = 77 if row.train == "direct" else 112
            key = f"train_{row.train}_test_{row.test}"
            path = ROOT / f"results/cross_route_harmonet/{key}/predictions_{task}_epoch{epoch}.npz"
            ids = pd.read_csv(ROOT / row.source, usecols=["sample_index", "experimental_id", "canonical_smiles"])
            np.testing.assert_array_equal(ids.sample_index, ref["sample_index"])
            ids["cosine"] = scores(path, ref)
            per_record[(row.train, row.test)] = ids.cosine
            csv = CACHE / f"{key}_{task}.csv"
            ids.to_csv(csv, index=False)
            routes.loc[i, ["source", "mean_cosine"]] = [str(csv.relative_to(ROOT)), ids.cosine.mean()]
            if row.train == row.test:
                means[row.train] = ids.cosine.mean()
                if row.train == "direct":
                    direct = ids.copy()
        for name, left, right in [
            ("fixed_dft_input_switch", ("dft", "direct"), ("dft", "dft")),
            ("matched_training_on_direct", ("direct", "direct"), ("dft", "direct")),
            ("matched_direct_vs_dft", ("direct", "direct"), ("dft", "dft")),
            ("fixed_grad_input_switch", ("grad", "direct"), ("grad", "grad")),
        ]:
            stats = paired_stats(direct.assign(gain=per_record[left] - per_record[right]), task)
            contrasts.append(dict(task=task, contrast=name, delta=stats["gain"],
                                  ci_low=stats["ci_low"], ci_high=stats["ci_high"],
                                  molecules=stats["molecules"]))
        means["freq"] = scores(CACHE / f"predictions_{task}_epoch102.npz", ref).mean()
        direct["seam"] = scores(ROOT / f"results/harmonet_seam_final/predictions_{task}_epoch99.npz", ref)
        direct["gain"] = direct.seam - direct.cosine
        direct.to_csv(CACHE / f"paired_{task}.csv", index=False)
        paired.append(paired_stats(direct, task))
        means["seam"] = direct.seam.mean()
        for step, key in enumerate(["dft", "freq", "grad", "direct", "seam"], 1):
            seconds = (get_timing(False) if step == 5 else
                       previous.query("task == @task and step == @step").seconds.item())
            progressive.append(dict(task=task, step=step, mean_cosine=means[key],
                                    seconds=seconds, timing_molecules=1921 if np.isfinite(seconds) else 0))
    pd.DataFrame(contrasts).to_csv(OUT / "paired_contrasts_sg14.csv", index=False)
    routes.to_csv(OUT / "cross_route_means_sg14.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "seam_paired_sg14.csv", index=False)
    summary = pd.DataFrame(progressive)
    summary.to_csv(OUT / "progressive_replacement_sg14.csv", index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == "__main__":
    main()
