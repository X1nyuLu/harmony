"""Show all selected old/new peptide Raman spectra and amino-acid controls.

Plot historical v7 outputs alongside the same local SG(31,3) display variant
for both batches. Deduplicate exact labels for the overview, preferring the new
weighted average; retain both RKDV acquisitions in a separate comparison.
No training splits, source spectra, masks or molecular identities are changed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from publication.plotting.style import MAIN_PALETTE, apply_manuscript_style
from scripts.peptide.smooth_raman_quiet_region import smooth_region


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "datasets/peptide-raman-v7"
NEW = ROOT / "datasets/peptide-upload-20261117/raman_averaged_v7"
OUTPUT = ROOT / "publication/generated/peptide_upload_20261117/all_raman_with_amino_acids"
AMINO_ACIDS = dict(zip("ARNDCEQGHILKMFPSTWYV",
                      ["Ala", "Arg", "Asn", "Asp", "Cys", "Glu", "Gln", "Gly", "His", "Ile",
                       "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val"]))
GROUP_TITLES = {"amino_acid": "Single amino acids", "peptide": "Standard peptide sequence labels",
                "other": "Modified peptides / unresolved aliases / protein"}
GRID = np.linspace(400, 4000, 1024)


def load_batch(directory, batch):
    manifest = pd.read_csv(directory / "manifest_selected.csv").fillna("")
    label_field = "sequences" if batch == "old" else "sample_labels"
    with np.load(directory / "spectra_selected.npz", allow_pickle=False) as arrays:
        # Both builds use the same grid; the old file serializes it as float32.
        if not np.allclose(arrays["grid"], GRID, atol=2e-4, rtol=0):
            raise ValueError(f"Unexpected frequency grid: {directory}")
        spectra, masks, labels = arrays["spectra"], arrays["masks"], arrays[label_field]
        manifest_labels = manifest["sequence" if batch == "old" else "sample_label"].to_numpy()
        if not np.array_equal(labels, manifest_labels) or len(set(labels)) != len(labels):
            raise ValueError("Manifest alignment or unique-label check failed")
        if spectra.shape != masks.shape or spectra.shape != (len(labels), len(GRID)):
            raise ValueError("Unexpected array shape")
        if not np.isfinite(spectra[masks]).all():
            raise ValueError("Nonfinite values within valid coverage")
        smoothed, _ = smooth_region(GRID, spectra, masks, lower=1900, upper=2800,
                                    transition=50, window=31, order=3)
        outside = (GRID < 1900) | (GRID > 2800)
        assert np.array_equal(spectra[:, outside], smoothed[:, outside], equal_nan=True)
        records = []
        for index, label in enumerate(labels.astype(str)):
            row = manifest.iloc[index]
            group = ("amino_acid" if batch == "old" and row["sample_class"] == "amino_acid_control"
                     else "peptide" if re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{2,}", label) else "other")
            records.append(dict(label=label, batch=batch, group=group, source_index=index,
                                source_npz=str(directory / "spectra_selected.npz"),
                                source_manifest=str(directory / "manifest_selected.csv"),
                                source_reference=str(row["sample_id"]) if batch == "old"
                                else f"condition_index={int(row['condition_index'])}",
                                spectrum=np.where(masks[index], spectra[index], np.nan),
                                smoothed=np.where(masks[index], smoothed[index], np.nan),
                                mask=masks[index].copy()))
    return records


def display_name(record):
    label = record["label"]
    if record["group"] == "amino_acid":
        return f"{label} · {AMINO_ACIDS[label]}"
    return "Insulin" if label == "胰岛素" else label


def draw_panel(ax, record):
    ax.plot(GRID, record["spectrum"], color=MAIN_PALETTE["gray"], alpha=.65, lw=.8,
            label="v7 preprocessing")
    ax.plot(GRID, record["smoothed"], color=MAIN_PALETTE["blue"], lw=1,
            label="+ Local SG(31,3)")
    ax.set_title(display_name(record), loc="left", fontsize=12)
    ax.text(.98, .96, record["batch"], ha="right", va="top", transform=ax.transAxes,
            fontsize=9, color=MAIN_PALETTE["gray"])
    ax.set_xlim(400, 3200)
    ax.set_ylim(-.04, 1.12)
    ax.set_xticks([400, 1000, 2000, 3000])
    ax.set_yticks([0, .5, 1])
    ax.tick_params(labelsize=9)


def overview_figure(records, group, page, pages):
    fig, axes = plt.subplots(4, 3, figsize=(15, 12))
    fig.subplots_adjust(left=.06, right=.99, bottom=.065, top=.89, hspace=.5, wspace=.22)
    for ax, record in zip(axes.flat, records):
        draw_panel(ax, record)
    for ax in list(axes.flat)[len(records):]:
        ax.set_visible(False)
    fig.suptitle(f"{GROUP_TITLES[group]} · {page}/{pages}", fontsize=16, y=.985)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .956), ncol=2,
               frameon=False, fontsize=11)
    fig.supxlabel(r"Wavenumber (cm$^{-1}$)", fontsize=13, y=.015)
    fig.supylabel("Normalized intensity", fontsize=13, x=.008)
    return fig


def duplicate_figure(old, new):
    fig, ax = plt.subplots(figsize=(11, 4))
    fig.subplots_adjust(left=.08, right=.99, bottom=.18, top=.86)
    for record, color in [(old, "green"), (new, "blue")]:
        ax.plot(GRID, record["spectrum"], color=MAIN_PALETTE[color], alpha=.4, lw=.8)
        ax.plot(GRID, record["smoothed"], color=MAIN_PALETTE[color], lw=1.2,
                label=f"{record['batch']} batch + local SG(31,3)")
    ax.set_title(f"{old['label']} · repeated label across batches", loc="left", fontsize=13)
    ax.set_xlim(400, 3200)
    ax.set_ylim(-.04, 1.15)
    ax.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Normalized intensity")
    ax.legend(frameon=False, fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    old, new = load_batch(OLD, "old"), load_batch(NEW, "new")
    old_lookup = {r["label"]: r for r in old}
    new_lookup = {r["label"]: r for r in new}
    overlaps = sorted(set(old_lookup) & set(new_lookup))
    selected = {**old_lookup, **new_lookup}
    groups = {group: sorted([r for r in selected.values() if r["group"] == group],
                           key=lambda r: (len(r["label"]), r["label"]))
              for group in GROUP_TITLES}
    args.output.mkdir(parents=True, exist_ok=True)
    apply_manuscript_style(ROOT)
    rows = []
    with PdfPages(args.output / "all_raman_preprocessed.pdf") as pdf:
        pdf_page = 0
        for group, records in groups.items():
            pages = (len(records) + 11) // 12
            for page in range(pages):
                subset = records[page * 12:(page + 1) * 12]
                fig = overview_figure(subset, group, page + 1, pages)
                pdf_page += 1
                png = f"{pdf_page:02d}_{group}_{page + 1:02d}.png"
                fig.savefig(args.output / png, dpi=170)
                pdf.savefig(fig)
                plt.close(fig)
                for panel, record in enumerate(subset, 1):
                    row = {k: v for k, v in record.items() if k not in {"spectrum", "smoothed", "mask"}}
                    rows.append({**row, "pdf_page": pdf_page, "panel": panel, "png": png})
        for label in overlaps:
            fig = duplicate_figure(old_lookup[label], new_lookup[label])
            fig.savefig(args.output / f"duplicate_{label}.png", dpi=180)
            pdf.savefig(fig)
            pdf_page += 1
            plt.close(fig)
    pd.DataFrame(rows).to_csv(args.output / "display_manifest.csv", index=False)
    pd.DataFrame([dict(label=label, old_npz=old_lookup[label]["source_npz"],
                       old_index=old_lookup[label]["source_index"], new_npz=new_lookup[label]["source_npz"],
                       new_index=new_lookup[label]["source_index"], overview_selected="new")
                  for label in overlaps]).to_csv(args.output / "duplicate_sources.csv", index=False)
    sources = [OLD / "spectra_selected.npz", NEW / "spectra_selected.npz"]
    summary = dict(input_records=len(old) + len(new), unique_display_labels=len(selected),
                   group_counts={g: len(rs) for g, rs in groups.items()},
                   old_batch_selected=sum(r["batch"] == "old" for r in selected.values()),
                   new_batch_selected=sum(r["batch"] == "new" for r in selected.values()),
                   duplicate_labels=overlaps, duplicate_policy="New batch in overview; both batches in appendix",
                   pdf_pages=pdf_page, displayed_range_cm1=[400, 3200],
                   processing="Historical v7 per batch, overlaid with identical local SG(31,3) on 1900–2800; 50 cm^-1 cosine transitions; no renormalization",
                   training_data_changed=False, grouping="Exact labels only, not verified molecular identity",
                   note="New-batch identities/manual QC pending. Local SG can attenuate narrow peaks; original v7 remains visible.",
                   sources=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources])
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
