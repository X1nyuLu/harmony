"""Read-only analysis of saved raw outputs: patch seams versus interior noise.

All derivatives use adjacent valid pixels only. Each spectrum is independently
unit-peak normalized (no baseline subtraction or smoothing). Differences are
per pixel, not per cm-1. Statistics describe records, not independent molecules.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/cross_route_harmonet/train_direct_test_direct"
OUT = ROOT / "publication/generated/metadata_cases/patch_seam_diagnostic"
OUT.mkdir(parents=True, exist_ok=True)
profiles, per_record, summaries = [], [], []
plot_data = {}
for modality in ["ir", "raman"]:
    with np.load(SOURCE / f"predictions_exp_{modality}_epoch77.npz") as data:
        pred, target = [data[k].astype(float) for k in ["pred", "target"]]
        mask = data["mask"].astype(bool)
        indices = data["sample_index"].copy()
    for array in [pred, target]:
        assert np.isfinite(array[mask]).all()
        array /= np.maximum(np.where(mask, array, 0).max(axis=1, keepdims=True), 1e-12)
    dp, dt = np.diff(pred, axis=1), np.diff(target, axis=1)
    # Difference index 15 is the jump from pixel 15 to pixel 16: a true seam.
    offset = (np.arange(1023) + 1) % 16
    boundary = offset == 0
    valid = mask[:, :-1] & mask[:, 1:]
    quiet = valid & (target[:, :-1] < .05) & (target[:, 1:] < .05)
    # Symmetric paired local comparison: seam versus its immediate two neighbors.
    seams = np.arange(15, 1023, 16)
    measures = {"prediction_jump": np.abs(dp), "target_jump": np.abs(dt),
                "slope_error": np.abs(dp-dt), "signed_slope_error": dp-dt}
    for region, selected in [("all_valid", valid), ("target_below_005", quiet)]:
        for name, values in measures.items():
            for phase in range(16):
                select = selected & (offset == phase)[None, :]
                profiles.append(dict(modality=modality, region=region, measure=name,
                    offset=phase, n=int(select.sum()), mean=float(values[select].mean())))
            b = selected & boundary[None, :]
            inner = selected & ~boundary[None, :]
            shared = selected[:, seams] & selected[:, seams-1] & selected[:, seams+1]
            bv = values[:, seams]
            nv = (values[:, seams-1]+values[:, seams+1])/2
            local_b, local_n = float(bv[shared].mean()), float(nv[shared].mean())
            summaries.append(dict(modality=modality, region=region, measure=name,
                boundary_mean=float(values[b].mean()), interior_mean=float(values[inner].mean()),
                boundary_interior_ratio=float(values[b].mean()/values[inner].mean()) if name != "signed_slope_error" else None,
                local_boundary_mean=local_b, local_neighbor_mean=local_n,
                local_ratio=local_b/local_n if name != "signed_slope_error" else None,
                local_pairs=int(shared.sum())))
            if name == "slope_error":
                for j, idx in enumerate(indices):
                    if not shared[j].any():
                        continue
                    mean_b, mean_n = bv[j,shared[j]].mean(), nv[j,shared[j]].mean()
                    per_record.append(dict(modality=modality, region=region, record_index=int(idx),
                        boundary_slope_error=mean_b, neighbor_slope_error=mean_n,
                        paired_difference=mean_b-mean_n))
    plot_data[modality] = (pred, target, mask, indices)

profile = pd.DataFrame(profiles)
summary = pd.DataFrame(summaries)
record_stats = pd.DataFrame(per_record)
profile.to_csv(OUT / "offset_profiles.csv", index=False)
summary.to_csv(OUT / "summary.csv", index=False)
record_stats.to_csv(OUT / "per_record.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
for row, modality in enumerate(["ir", "raman"]):
    for col, region in enumerate(["all_valid", "target_below_005"]):
        ax = axes[row,col]
        for measure, label, color in [("prediction_jump", "Prediction |Δy|", "#d83145"),
            ("target_jump", "Target |Δy|", ".45"), ("slope_error", "|Δpred − Δtarget|", "#2585c6")]:
            s = profile[(profile.modality==modality)&(profile.region==region)&(profile.measure==measure)].sort_values("offset")
            ax.plot(s.offset, s["mean"], "o-", ms=3, lw=1.2, color=color, label=label)
        ax.axvspan(-.35,.35,color="orange",alpha=.15)
        ax.set(title=f"{modality.upper()} · {'all valid' if col==0 else 'target < 0.05 at both endpoints'}",
            xlabel="Right-pixel index modulo 16 (0 = patch seam)", ylabel="Mean absolute difference", xticks=range(16))
        ax.legend(fontsize=8)
fig.savefig(OUT / "patch_offset_profiles.png",dpi=250)
plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
pred, target, mask, indices = plot_data["ir"]
for ax, idx in zip(axes, [943, 944, 262]):
    j = int(np.flatnonzero(indices == idx)[0])
    pixels = np.arange(1024)
    region = (pixels >= 450)&(pixels <= 650)&mask[j]
    ax.plot(pixels, np.where(mask[j], target[j], np.nan), color=".55", lw=1, label="Experiment")
    ax.plot(pixels, np.where(mask[j], pred[j], np.nan), color="#d83145", lw=1, label="Raw prediction")
    for edge in range(464, 641, 16):
        ax.axvline(edge-.5, color="#2585c6", lw=.7, alpha=.5)
    ax.set(xlim=(450,650), ylim=(0, max(.06, np.max(pred[j,region])*1.2, np.max(target[j,region])*1.2)),
           ylabel="Unit-peak intensity", title=f"IR record {idx} · blue lines = patch boundaries")
    ax.legend(fontsize=9)
axes[-1].set_xlabel("Pixel index (450–650 ≈ 1984–2687 cm$^{-1}$)")
fig.savefig(OUT / "raw_baseline_patch_boundaries.png",dpi=250)
plt.close(fig)
print(summary[summary.measure != "signed_slope_error"].to_string(index=False))
print(record_stats.groupby(["modality","region"]).paired_difference.agg(["mean","median"]).to_string())
(OUT / "protocol.json").write_text(json.dumps(dict(patch_size=16, smoothing="none",
    normalization="Independent unit peak on valid mask; no baseline subtraction",
    derivative="first difference per pixel; both endpoints valid",
    baseline="Both target endpoints < 0.05", source=str(SOURCE)),indent=2))
