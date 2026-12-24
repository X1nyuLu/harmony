"""SI: mirrored input-ablation losses for full- and restricted-window models.

Read completed SG(14,3) evaluations without rerunning inference. As in Fig.3C,
average paired losses within molecular connectivity groups before averaging
molecules equally. Left: models trained/evaluated on 400–2000 cm⁻¹; right:
400–4000 cm⁻¹. Reflection denotes the window, not a negative performance loss.
Keep IR/Raman separate and export both molecule- and record-weighted means.
"""
from pathlib import Path
import argparse
import json
import os
import pickle

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from rdkit import Chem

from publication.plotting.style import (
    GRID_COLOR, IR_COLOR, GRAPH_COLOR, RAMAN_COLOR, MUTED_COLOR, TEXT_COLOR,
    apply_manuscript_style, create_panel_grid, save_main_figure,
)
from scripts.evaluation.regional_ablation import bootstrap
from scripts.evaluation.regional_ablation import CHECKPOINTS
from scripts.evaluation.spectral_window import GRID, sha256, window_mask


# Configuration: frozen validation-selected checkpoints, not latest-run discovery.
DATASET = "harmospec-v3-below2000-v1"
INPUT = ROOT / "results/harmospec_below2000_sg14_v1"
FULL_RANGE = ROOT / "results/regional_ablation_sg14_3_v1"
OUTPUT = ROOT / "publication/generated/below2000_ablation"
MODELS = {
    "full": ("harmonet_graph_crossattn_all_heavy_nodes", "2026-10-23-10-49-144941", "epoch76"),
    "graph": ("harmonet_phase_preparation_matrix", "2026-10-24-09-02-fcde13", "epoch76"),
    "harmonic": ("harmonet_graph_crossattn_all_heavy_nodes_no_theory", "2026-10-24-09-02-e7cb35", "epoch100"),
    "metadata": ("harmonet_graph_crossattn_all_heavy_nodes_no_metadata", "2026-10-23-10-50-646468", "epoch77"),
}
COLORS = {"graph": IR_COLOR, "harmonic": GRAPH_COLOR, "metadata": RAMAN_COLOR}
WINDOW_HATCHES = {"400-2000": "///", "400-4000": None}
MODALITIES = (("exp_ir", "IR", 3343), ("exp_raman", "Raman", 252))
SEED = 624
BOOTSTRAP = 5000
FILL_ALPHA = .16
WINDOW_LABEL_SCALE = 1.2


def molecule_id(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid reference SMILES: {smiles}")
    key = Chem.MolToInchiKey(molecule)
    if not key:
        raise ValueError("Cannot resolve molecular identity")
    return key.split("-")[0]


def load_inputs(input_dir):
    dataset_manifest = ROOT / "datasets" / DATASET / "spectral_window_manifest.json"
    manifest = json.loads(dataset_manifest.read_text())
    expected_window = GRID[window_mask(400, 2000)][[0, -1]].tolist()
    frames, sources = {}, {str(dataset_manifest.relative_to(ROOT)): sha256(dataset_manifest)}
    protocols = {}
    for task, label, count in MODALITIES:
        reference = None
        frames[label] = {}
        for key, (factory, run, epoch) in MODELS.items():
            directory = input_dir / factory / run / epoch
            csv_path = input_dir / "tables" / DATASET / "test" / factory / run / f"{epoch}_{task}_per_sample.csv"
            protocol_path = directory / f"{task}_protocol.json"
            summary_path = directory / f"{task}_summary.json"
            protocol = json.loads(protocol_path.read_text())
            if (protocol["task"] != task or protocol["sg"] != [14, 3]
                    or protocol["window_cm1"] != expected_window
                    or protocol["dataset_sha256"] != manifest["splits"]["test"]["output_sha256"]
                    or protocol["sg_scope"] != "Crop before SG; no out-of-window pixels"
                    or "input_dataset" in protocol):
                raise ValueError(f"Mixed evaluation protocol: {protocol_path}")
            checkpoint = ROOT / "checkpoints" / DATASET / "exp_ir-exp_raman" / factory / run / f"{epoch}.pth"
            if sha256(checkpoint) != protocol["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {checkpoint}")
            frame = pd.read_csv(csv_path).sort_values("sample_index").reset_index(drop=True)
            if (len(frame) != count or not frame.sample_index.is_unique or not frame.record_id.is_unique
                    or not frame.task.eq(task).all() or not np.isfinite(frame.cosine).all()):
                raise ValueError(f"Incomplete/invalid test cohort: {csv_path}")
            ids = frame[["sample_index", "record_id", "canonical_smiles"]]
            if reference is None:
                reference = ids
            elif not reference.equals(ids):
                raise ValueError("Ablation records are not paired")
            mean = json.loads(summary_path.read_text())["cosine"]
            if not np.isclose(frame.cosine.mean(), mean, rtol=0, atol=1e-10):
                raise ValueError("Saved CSV and terminal summary disagree")
            frames[label][key] = frame
            protocols[f"{label}/{key}"] = dict(protocol, checkpoint=str(checkpoint.relative_to(ROOT)))
            for path in (csv_path, protocol_path, summary_path):
                sources[str(path.relative_to(ROOT))] = sha256(path)
    return frames, dict(source_hashes=sources, protocols=protocols,
                        effective_window_cm1=expected_window, selected_points=manifest["selected_points"])


def summarize_losses(records, replicates=BOOTSTRAP, seed=SEED):
    """Paired molecule bootstrap, retaining negative losses without truncation."""
    summary = []
    for modality, rows in records.groupby("modality", sort=False):
        for branch in COLORS:
            full, ablated = rows["full_cosine"], rows[f"{branch}_cosine"]
            loss = full - ablated
            molecule = pd.DataFrame({"molecule_id": rows.molecule_id, "full": full,
                                     "ablated": ablated, "loss": loss}).groupby("molecule_id").mean()
            low, high = bootstrap(molecule.loss.to_numpy(), replicates, seed)
            summary.append(dict(modality=modality, information=branch, records=len(rows),
                                molecules=len(molecule), full_mean=molecule.full.mean(),
                                ablated_mean=molecule.ablated.mean(), cosine_loss=molecule.loss.mean(),
                                ci95_low=low, ci95_high=high, record_full_mean=full.mean(),
                                record_ablated_mean=ablated.mean(), record_cosine_loss=loss.mean()))
    return pd.DataFrame(summary)


def load_full_range_inputs(directory):
    """Rescore existing full-range prediction caches on the full measured grid."""
    import lmdb
    from regression_eval import compute_metrics
    from utils.spectral_postprocessing import smooth_prediction

    path = ROOT / "datasets/harmospec-v3/test.lmdb"
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["records"] != 3595 or manifest["smoke_only"]
            or (manifest["sg_window"], manifest["sg_order"]) != (14, 3)):
        raise ValueError("Full-range comparison requires the complete SG(14,3) cohort")
    source_hash = sha256(path)
    environment = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    try:
        with environment.begin() as transaction:
            source = [pickle.loads(transaction.get(str(i).encode())) for i in range(3595)]
    finally:
        environment.close()
    targets = np.asarray([row["experimental_spectrum"] for row in source]).reshape(3595, 1024)
    masks = np.asarray([row["valid_mask"] for row in source], bool).reshape(3595, 1024)
    metadata = pd.DataFrame({
        "sample_index": range(3595), "record_id": [str(row["record_id"]) for row in source],
        "canonical_smiles": [row["canonical_smiles"] for row in source],
        "modality": [row["modality"] for row in source],
    })
    frames = {label: {} for _, label, _ in MODALITIES}
    sources = {str(path.relative_to(ROOT)): source_hash,
               str(manifest_path.relative_to(ROOT)): sha256(manifest_path)}
    for key in MODELS:
        cache_key = "full" if key == "full" else "without_" + key
        cache = directory / f"{cache_key}_predictions.npz"
        with np.load(cache) as data:
            signature = json.loads(str(data["signature"]))
            if (signature != manifest["checkpoints"][cache_key]
                    or signature["dataset_sha256"] != source_hash
                    or signature["checkpoint"] != CHECKPOINTS[cache_key]
                    or signature["sample_indices"] != list(range(3595))):
                raise ValueError(f"Unpaired or stale full-range cache: {cache}")
            prediction = smooth_prediction(data["pred"], 14, 3)
        if prediction.shape != targets.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid full-range predictions: {cache}")
        cosine = compute_metrics(prediction, targets, masks.copy())["cosine"]
        if not np.isfinite(cosine).all():
            raise ValueError("Full-range scoring yielded nonfinite cosine")
        for task, label, count in MODALITIES:
            frame = metadata[metadata.modality.eq("ir" if label == "IR" else "raman")].copy()
            frame["cosine"] = cosine[frame.sample_index.to_numpy()]
            if len(frame) != count:
                raise ValueError("Full-range modality cohort differs")
            frames[label][key] = frame.reset_index(drop=True)
        sources[str(cache.relative_to(ROOT))] = sha256(cache)
    return frames, dict(source_hashes=sources, effective_window_cm1=[400, 4000],
                        selected_points=1024, postprocessing="SG(14,3), full grid before masked scoring")


def prepare_statistics(frames):
    records, identities = [], {}
    for _, label, _ in MODALITIES:
        full = frames[label]["full"]
        for smiles in full.canonical_smiles.unique():
            if smiles not in identities:
                identities[smiles] = molecule_id(smiles)
        rows = full[["sample_index", "record_id", "canonical_smiles"]].copy()
        rows["modality"] = label
        rows["molecule_id"] = rows.canonical_smiles.map(identities)
        rows["full_cosine"] = full.cosine
        for branch in COLORS:
            rows[f"{branch}_cosine"] = frames[label][branch].cosine
            rows[f"{branch}_loss"] = rows.full_cosine - rows[f"{branch}_cosine"]
        records.append(rows)
    records = pd.concat(records, ignore_index=True)
    return records, summarize_losses(records)


def create_final_figure(summary, fonts):
    figure, grid = create_panel_grid(1, 1, row_heights=[3.4])
    ax = figure.add_subplot(grid[0, 0])
    for window, sign in (("400-2000", -1), ("400-4000", 1)):
        for branch, offset in (("graph", -.24), ("harmonic", 0), ("metadata", .24)):
            rows = summary[summary.information.eq(branch) & summary.spectral_window.eq(window)]
            rows = rows.set_index("modality").loc[["IR", "Raman"]]
            y = np.arange(2) + offset
            color = COLORS[branch]
            ax.barh(y, sign * rows.cosine_loss, height=.22, color=to_rgba(color, FILL_ALPHA),
                    edgecolor=color, linewidth=1.2, hatch=WINDOW_HATCHES[window], zorder=3)
            ax.hlines(y, sign * rows.ci95_low, sign * rows.ci95_high, color=TEXT_COLOR, lw=1, zorder=4)
            for bounds in (rows.ci95_low, rows.ci95_high):
                ax.vlines(sign * bounds, y-.045, y+.045, color=TEXT_COLOR, lw=1, zorder=4)
            for position, row in zip(y, rows.itertuples()):
                edge = max(row.cosine_loss, row.ci95_high)
                ax.text(sign * (edge + .002), position, f"{row.cosine_loss:.3f}",
                        ha="left" if sign == 1 else "right", va="center", fontsize=fonts["value"])
    ax.axvline(0, color=MUTED_COLOR, lw=.8, ls="--")
    limit = max(abs(summary[["cosine_loss", "ci95_low", "ci95_high"]].to_numpy()).max() + .017, .06)
    ticks = np.arange(-np.floor(limit / .02) * .02, limit + .001, .02)
    ax.set(yticks=[0, 1], yticklabels=["IR", "Raman"], xlabel="Cosine loss",
           ylim=(1.55, -.85), xlim=(-limit, limit), xticks=ticks)
    ax.set_xticklabels(["0" if abs(x) < 1e-8 else f"{abs(x):.2f}" for x in ticks])
    for x, label in ((.24, "400–2000"), (.76, "400–4000")):
        ax.text(x, .97, label + r" cm$^{-1}$", transform=ax.transAxes,
                ha="center", va="top", fontsize=fonts["annotation"] * WINDOW_LABEL_SCALE,
                fontweight="bold", color=TEXT_COLOR)
    ax.grid(axis="x", color=GRID_COLOR, lw=.7, zorder=0)
    handles = [Patch(facecolor=to_rgba(color, FILL_ALPHA), edgecolor=color,
                     label=f"w/o {branch}") for branch, color in COLORS.items()]
    ax.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
              fontsize=fonts["legend"], handlelength=1)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--full-range", type=Path, default=FULL_RANGE)
    args = parser.parse_args()
    frames, audit = load_inputs(args.input)
    records, summary = prepare_statistics(frames)
    full_frames, full_audit = load_full_range_inputs(args.full_range)
    for label in frames:
        columns = ["sample_index", "record_id", "canonical_smiles"]
        if not frames[label]["full"][columns].equals(full_frames[label]["full"][columns]):
            raise ValueError("Full/restricted models do not cover the same reference records")
    full_records, full_summary = prepare_statistics(full_frames)
    records["spectral_window"], summary["spectral_window"] = "400-2000", "400-2000"
    full_records["spectral_window"], full_summary["spectral_window"] = "400-4000", "400-4000"
    records = pd.concat([records, full_records], ignore_index=True)
    summary = pd.concat([summary, full_summary], ignore_index=True)
    fonts = apply_manuscript_style(ROOT, figure_width=7.8)
    figure = create_final_figure(summary, fonts)
    args.output.mkdir(parents=True, exist_ok=True)
    save_main_figure(figure, args.output / "restricted_window_ablation.png", panel_labels="")
    plt.close(figure)
    records.to_csv(args.output / "per_record.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    audit.update(seed=SEED, bootstrap=BOOTSTRAP, script_sha256=sha256(Path(__file__)),
                 aggregation="Equal connectivity-group weights within each modality; average repeated records first",
                 full_range=full_audit,
                 metric="Native evaluation cosine: valid-pixel min-max normalization within each model's training/evaluation window",
                 display="Restricted-window losses reflected left; full-range losses right. Tick/label values give actual losses; display sign encodes window only.",
                 window_hatches=WINDOW_HATCHES,
                 intervals="Pointwise paired molecule-bootstrap 95% percentile intervals; no training-seed uncertainty",
                 training="From scratch, non-seam, seed624, 150 epochs, batch64, Adam lr1e-4",
                 caveats=["One trained checkpoint per variant; graph removal also removes its cross-attention fusion.",
                          "Input coverage and supervision are restricted; native 1024-D head retained.",
                          "Record-weighted means match terminal outputs; plotted means use equal molecule weights.",
                          "Unlike full-range regional analysis, no extra regional activity/coverage filter is applied."])
    (args.output / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
