"""Pair uploaded IR and processed Raman by exact audited sample label.

IR defaults to direct absorption-signal processing, following the user's
confirmation on 2026-11-17. No log conversion or polarity reversal is applied.
The former transmittance hypothesis remains an explicit diagnostic option.
Numeric duplicate exports are removed before averaging repeats.
Raman compares the v7 weighted average with its local SG(31,3) derivative.
These figures do not establish chemical identity or create training records.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from publication.plotting.style import MAIN_PALETTE, apply_manuscript_style
from scripts.plotting.plot_peptide_raw_raman import ROOT, INPUT, member_name, read_spectrum


OUTPUT = ROOT / "publication/generated/peptide_upload_20261117/paired_ir_raman_absorption"
PREVIEW_LABELS = ["AI", "YCHM", "ITDQVPFSV"]


def load_pairs(source):
    inventory = pd.read_csv(source / "audit/spectra_inventory.csv").fillna("")
    infrared = inventory.loc[(inventory.modality == "IR") & ~inventory.control.astype(bool)]
    infrared = infrared.drop_duplicates(["label", "numeric_sha256"])
    original = np.load(source / "raman_averaged_v7/spectra_selected.npz", allow_pickle=False)
    smoothed = np.load(source / "raman_averaged_v7_local_sg31/spectra_selected.npz", allow_pickle=False)
    for key in ("sample_labels", "grid", "masks", "condition_indices"):
        if not np.array_equal(original[key], smoothed[key]):
            raise ValueError(f"Raman versions differ in {key}")
    labels = sorted(set(infrared.label) & set(original["sample_labels"]), key=str.casefold)
    infrared = infrared[infrared.label.isin(labels)]
    groups = defaultdict(list)
    for archive_name, rows in infrared.groupby("archive"):
        with zipfile.ZipFile(source / "raw" / archive_name) as archive:
            members = {member_name(item): item for item in archive.infolist()}
            for row in rows.to_dict("records"):
                blob = archive.read(members[row["path"]])
                if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                    raise ValueError(f"Changed IR source: {row['path']}")
                x, y = read_spectrum(blob)
                order = np.argsort(x)
                groups[row["label"]].append({**row, "x": x[order], "y": y[order]})
    indices = {str(label): index for index, label in enumerate(original["sample_labels"])}
    records, manifest = [], []
    for label in labels:
        traces = groups[label]
        lower = max(trace["x"].min() for trace in traces)
        upper = min(trace["x"].max() for trace in traces)
        x = traces[0]["x"]
        x = x[(x >= lower) & (x <= upper)]
        mean = np.mean([np.interp(x, trace["x"], trace["y"]) for trace in traces], axis=0)
        i = indices[label]
        records.append(dict(label=label, traces=traces, ir_x=x, ir_mean=mean,
                            raman_x=original["grid"],
                            raman_before=np.where(original["masks"][i], original["spectra"][i], np.nan),
                            raman_after=np.where(smoothed["masks"][i], smoothed["spectra"][i], np.nan)))
        for trace in traces:
            manifest.append({"sample_label": label, "ir_archive": trace["archive"],
                             "ir_path": trace["path"], "ir_sha256": trace["sha256"],
                             "ir_numeric_sha256": trace["numeric_sha256"],
                             "raman_output_index": i,
                             "raman_condition_index": int(original["condition_indices"][i])})
    summary = dict(paired_labels=len(labels), unique_ir_traces=len(infrared),
                   pairing="Exact sample-label equality; chemical identity not independently verified",
                   unmatched_ir_labels=sorted(set(inventory.loc[(inventory.modality == "IR")
                                                               & ~inventory.control.astype(bool), "label"]) - set(labels)),
                   unmatched_raman_labels=sorted(set(original["sample_labels"]) - set(labels)),
                   ir_processing="Raw exported intensity; arithmetic repeat mean for visualization only; no absorbance conversion",
                   raman_processing="Weighted repeat average + historical v7; overlaid with additional local SG(31,3) at 1900–2800 cm^-1",
                   plot_range_cm1=[400, 3200], preview_labels=PREVIEW_LABELS)
    original.close()
    smoothed.close()
    return records, pd.DataFrame(manifest), summary


def preprocess_infrared(records, intensity_type, linear_invert=False):
    from scripts.harmospec.preprocess_raw import GRID, _standardize

    diagnostics = []
    if linear_invert and intensity_type == "transmittance-assumed":
        raise ValueError("Choose either log-transmittance conversion or linear inversion")
    for record in records:
        x, y = record["ir_x"], record["ir_mean"]
        if intensity_type == "transmittance-assumed":
            if np.any(y <= 0):
                raise ValueError(f"Nonpositive transmittance: {record['label']}")
            # Do not use NIST's upper clipping at T=1: this batch has values
            # above 1, whose structure must remain inspectable. A constant
            # percent/fraction scaling only adds an absorbance offset.
            absorption = -np.log10(y)
        else:
            absorption = y.copy()
        if linear_invert:
            absorption = -absorption
        spectrum, mask, method, strength, qc = _standardize(x, absorption)
        mask &= (GRID >= 500) & np.isfinite(spectrum)
        spectrum[~mask] = np.nan
        if not mask.any():
            raise ValueError(f"Undefined normalized IR: {record['label']}")
        record.update(ir_processed_x=GRID.copy(), ir_processed=spectrum,
                      ir_processed_mask=mask, ir_baseline_method=method)
        diagnostics.append(dict(sample_label=record["label"], input_type=intensity_type,
                                linear_inversion_applied=linear_invert,
                                baseline_method=method, baseline_strength=strength,
                                input_fraction_above_one=float(np.mean(y > 1)),
                                normalization="P0.5–P99.5 over measured full range",
                                baseline_qc=qc))
    return diagnostics


def draw_pairs(records):
    fig, axes = plt.subplots(len(records), 2, figsize=(13, 3 * len(records) + .6), squeeze=False)
    fig.subplots_adjust(left=.075, right=.985, bottom=.085, top=.94,
                        hspace=.53, wspace=.25)
    for row, record in enumerate(records):
        ir, raman = axes[row]
        processed = "ir_processed" in record
        if processed:
            processing_label = ("Mean + SG (baseline skipped)"
                                if record["ir_baseline_method"] == "none"
                                else "Mean + SG + baseline correction")
            ir.plot(record["ir_processed_x"], record["ir_processed"],
                    color=MAIN_PALETTE["blue"], lw=1.3,
                    label=processing_label)
            ir.set_ylabel("Normalized intensity", fontsize=11)
            ir.set_ylim(-.04, 1.18)
        else:
            for i, trace in enumerate(record["traces"]):
                ir.plot(trace["x"], trace["y"], color="#BCC5CE", lw=.8,
                        label="Individual repeats" if i == 0 else None)
            ir.plot(record["ir_x"], record["ir_mean"], color=MAIN_PALETTE["blue"], lw=1.3,
                    label=f"Mean (n={len(record['traces'])})")
            ir.set_ylabel("Exported intensity", fontsize=11)
            visible = [(trace["y"][(trace["x"] >= 500) & (trace["x"] <= 3200)])
                       for trace in record["traces"]]
            y = np.concatenate(visible)
            margin = max(float(np.ptp(y)) * .12, .01)
            ir.set_ylim(float(y.min()) - margin, float(y.max()) + 2 * margin)
        ir.axvspan(400, 500, color="#EEEEEE", zorder=0)
        ir.set_title(f"{record['label']} · ATR-IR", loc="left", fontsize=12)
        raman.plot(record["raman_x"], record["raman_before"], color=MAIN_PALETTE["gray"],
                   alpha=.6, lw=.9, label="Weighted average + v7")
        raman.plot(record["raman_x"], record["raman_after"], color=MAIN_PALETTE["green"],
                   lw=1.2, label="+ Local SG(31,3)")
        raman.set_title(f"{record['label']} · Raman", loc="left", fontsize=12)
        raman.set_ylabel("Normalized intensity", fontsize=11)
        raman.set_ylim(-.04, 1.18)
        for ax in (ir, raman):
            ax.set_xlim(400, 3200)
            ax.set_xticks([500, 1000, 1500, 2000, 2500, 3000])
            ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=11)
            ax.tick_params(labelsize=9)
            ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
    return fig


def draw_ir_diagnostic(record, intensity_type, linear_invert=False):
    """Expose each numerical stage using the explicitly selected IR type."""
    from scipy.signal import savgol_filter
    from scripts.harmospec.preprocess_raw import GRID, SG_WINDOW, SG_ORDER, _adaptive_zhang_fit, _standardize

    x, y = record["ir_x"], record["ir_mean"]
    transmittance = intensity_type == "transmittance-assumed"
    if transmittance and linear_invert:
        raise ValueError("Choose either log-transmittance conversion or linear inversion")
    if transmittance and np.any(y <= 0):
        raise ValueError("Log-transmittance diagnostic requires positive input")
    absorption = -np.log10(y) if transmittance else y.copy()
    if linear_invert:
        absorption = -absorption
    intensity_label = "Absorbance direction (assumed)" if transmittance else "Exported absorption signal"
    if linear_invert:
        intensity_label = "Linearly inverted exported signal"
    mask = (GRID >= x.min()) & (GRID <= x.max())
    gx = GRID[mask]
    sg = savgol_filter(np.interp(gx, x, absorption), SG_WINDOW, SG_ORDER)
    corrected, method, strength, _ = _adaptive_zhang_fit(sg, gx)
    baseline = sg - corrected
    normalized, _, _, _, _ = _standardize(x, absorption)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=.08, right=.98, bottom=.09, top=.88, wspace=.25, hspace=.48)
    axes[0, 0].plot(x, y, color=MAIN_PALETTE["blue"], lw=1.2)
    axes[0, 0].set_title("A  Original repeat mean", loc="left", fontsize=12)
    axes[0, 0].set_ylabel("Exported intensity")
    axes[0, 1].plot(x, absorption, color=MAIN_PALETTE["gray"], lw=.8,
                    label="−log10(export)" if transmittance else ("−export" if linear_invert else "Original absorption signal"))
    axes[0, 1].plot(gx, sg, color=MAIN_PALETTE["blue"], lw=1.2, label="+ SG(9,2)")
    title = "B  Conversion assuming transmittance" if transmittance else "B  SG smoothing (no inversion)"
    if linear_invert:
        title = "B  Linear inversion + SG smoothing"
    axes[0, 1].set_title(title, loc="left", fontsize=12)
    axes[0, 1].set_ylabel(intensity_label)
    axes[0, 1].legend(fontsize=9, frameon=False)
    axes[1, 0].plot(gx, sg, color=MAIN_PALETTE["blue"], lw=1.2, label="Input + SG")
    axes[1, 0].plot(gx, baseline, color=MAIN_PALETTE["orange"], lw=1.2, label="Estimated baseline")
    axes[1, 0].fill_between(gx, baseline, sg, alpha=.12, color=MAIN_PALETTE["blue"])
    axes[1, 0].set_title("C  Baseline subtraction", loc="left", fontsize=12)
    axes[1, 0].set_ylabel(intensity_label)
    axes[1, 0].legend(fontsize=9, frameon=False)
    axes[1, 1].plot(GRID, normalized, color=MAIN_PALETTE["blue"], lw=1.2)
    axes[1, 1].set_title("D  Result after normalization", loc="left", fontsize=12)
    axes[1, 1].set_ylabel("Normalized intensity")
    for ax in axes.flat:
        ax.set_xlim(500, 3200)
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=11)
        ax.tick_params(labelsize=9)
    fig.suptitle(f"{record['label']} · IR preprocessing audit · {intensity_type}", fontsize=14)
    return fig, dict(sample_label=record["label"], input_type=intensity_type,
                     linear_inversion_applied=linear_invert,
                     baseline_method=method, baseline_strength=strength,
                     valid_grid=gx.tolist(), converted_sg=sg.tolist(),
                     estimated_baseline=baseline.tolist(), residual=corrected.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--ir-input-type", choices=["raw", "transmittance-assumed", "absorbance"],
                        default="absorbance")
    parser.add_argument("--diagnose-ir", metavar="SAMPLE", help="Plot only the four IR processing stages for this sample")
    parser.add_argument("--ir-linear-invert", action="store_true",
                        help="Explicit diagnostic: negate exported IR before SG and baseline correction")
    args = parser.parse_args()
    if args.ir_linear_invert and args.ir_input_type != "absorbance":
        parser.error("--ir-linear-invert requires --ir-input-type absorbance (no log conversion)")
    if args.ir_linear_invert and args.output == OUTPUT:
        args.output = OUTPUT.with_name("paired_ir_raman_linear_inverted")
    records, manifest, summary = load_pairs(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.diagnose_ir:
        matches = [record for record in records if record["label"] == args.diagnose_ir]
        if len(matches) != 1:
            raise ValueError("Diagnostic sample must match exactly one paired label")
        apply_manuscript_style(ROOT)
        fig, audit = draw_ir_diagnostic(matches[0], args.ir_input_type, args.ir_linear_invert)
        # The filename is fixed; the exact sample label is recorded in the audit.
        fig.savefig(args.output / "ir_processing_diagnostic.png", dpi=180)
        fig.savefig(args.output / "ir_processing_diagnostic.pdf")
        plt.close(fig)
        (args.output / "ir_processing_diagnostic.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(f"IR diagnostic saved to {args.output}")
        return
    if args.ir_input_type != "raw":
        diagnostics = preprocess_infrared(records, args.ir_input_type, args.ir_linear_invert)
        acquisition = json.loads((args.input / "ir_acquisition_metadata.json").read_text())
        conversion = "-log10(T) -> " if args.ir_input_type == "transmittance-assumed" else ""
        if args.ir_linear_invert:
            conversion = "linear inversion (-y, user-requested diagnostic) -> "
        summary.update(ir_processing=f"Repeat mean -> {conversion}SG(9,2) -> adaptive Zhang -> P0.5–P99.5 normalization",
                       ir_input_type=args.ir_input_type,
                       ir_axis_type_confirmed=(args.ir_input_type == acquisition.get("exported_intensity_type")),
                       ir_absorption_signal_user_confirmed=(acquisition.get("exported_intensity_type") in {"absorption_signal", "absorbance"}),
                       ir_intensity_source=acquisition.get("exported_intensity_confirmation", {}),
                       log_conversion_applied=args.ir_input_type == "transmittance-assumed",
                       linear_inversion_applied=args.ir_linear_invert,
                       baseline_skipped_samples=sum(r["baseline_method"] == "none" for r in diagnostics),
                       training_dataset_replaced=False)
        (args.output / "ir_preprocessing_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2) + "\n")
        np.savez_compressed(args.output / "paired_preview_spectra.npz",
                            grid=records[0]["ir_processed_x"],
                            sample_labels=np.array([r["label"] for r in records]),
                            ir=np.stack([r["ir_processed"] for r in records]),
                            ir_masks=np.stack([r["ir_processed_mask"] for r in records]),
                            raman_v7=np.stack([r["raman_before"] for r in records]),
                            raman_local_sg=np.stack([r["raman_after"] for r in records]))
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    manifest.to_csv(args.output / "pairing_manifest.csv", index=False)
    apply_manuscript_style(ROOT)
    with PdfPages(args.output / "all_paired_ir_raman.pdf") as pdf:
        for start in range(0, len(records), 3):
            fig = draw_pairs(records[start:start + 3])
            pdf.savefig(fig)
            fig.savefig(args.output / f"paired_overview_{start // 3 + 1:02d}.png", dpi=150)
            plt.close(fig)
    examples = [next(row for row in records if row["label"] == label) for label in PREVIEW_LABELS]
    fig = draw_pairs(examples)
    fig.savefig(args.output / "paired_preview.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
