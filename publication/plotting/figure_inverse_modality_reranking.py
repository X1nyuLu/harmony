"""Compare legacy inverse-prediction reranking across input modalities.

Each panel fixes test records and input modality. Solid bars use the
single-generator pool, except that dual-input Vib2Mol matching is available
only on a larger top-k-10 pool and is hatched. A second hatched HARMONY bar
shows reranking after two candidate pools are merged; this is a different-pool
comparison, not another scoring model. NIST excludes the 17 multicomponent
records outside the clean held-out joint evaluation. The first three matching
aggregates are user-reported without candidate hashes.

E/F add the completed 282-record SDBS agent comparison, using reference-aware
E/Z matches and the first valid SMILES in each frozen final response. Exact
full-InChIKey outcomes remain in the audit, not the primary agent bars.
E/F use the new pseudo-pretrained epoch590/999 generators and SG(7,3);
A-D retain their historical generators and measured modality comparisons.
This is a system-level comparison, not a matched-search-budget ablation.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication.plotting.style import (
    GRID_COLOR,
    HARMONET_COLOR,
    MUTED_COLOR,
    TEXT_COLOR,
    apply_manuscript_style,
)
from publication.plotting.inverse_agent_data import load_agent_comparison, read_json, sha256
from scripts.evaluation.structure_identity import IDENTITY_POLICY, IDENTITY_DESCRIPTION


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

RESULTS = ROOT / "results"
OUTPUT_DIR = ROOT / "publication/generated"
OUTPUT_PNG = OUTPUT_DIR / "inverse_modality_reranking.png"
AUDIT_CSV = OUTPUT_DIR / "inverse_modality_reranking_inputs.csv"
DEFAULT_MATCHING_JSON = ROOT / "publication/plotting/inverse_matching_reported.json"
FIGSIZE = (14.2, 6.3)
DPI = 300
AGENT_FIXED_ROOT = RESULTS / "vib2mol_legacy_sdbs/pseudo590_999_both_b10_t35_k5_v1"
AGENT_PIPELINE = AGENT_FIXED_ROOT / "harmony/per_record.jsonl"
AGENT_POOL = AGENT_FIXED_ROOT / "candidates_merged/candidates.jsonl"
AGENT_RUN = RESULTS / "codex_sdbs_inverse_en_full282_pseudo590_999_sg7_v1"
AGENT_COHORTS = (
    ("main264", "harmony_agent_sdbs_inverse264_en_v1",
     "codex_sdbs_inverse_en_full264_no_mcp_v1_w4"),
    ("supplement18", "harmony_agent_sdbs_inverse18_supplement_en_v1",
     "codex_sdbs_inverse18_no_mcp_v4"),
)
AGENT_METHODS = (
    ("pure", "Codex", "#537B9D"),
    ("fixed", "Vib2Mol +\nHARMONY", "#548E80"),
    ("agent", "Codex + MCP", HARMONET_COLOR),
)
AGENT_AUDIT = OUTPUT_DIR / "inverse_agent_comparison.json"
AGENT_RECORDS = OUTPUT_DIR / "inverse_agent_comparison_per_record.csv"

PANELS = (
    {
        "key": "nist_ir",
        "title": "NIST · IR",
        "input_modality": "ir",
        "records": 1198,
        "candidate": "vib2mol_legacy_nist/epoch999_b10_t35_k10",
        "harmony": "vib2mol_legacy_nist/clean_joint_epoch22_epoch999_b10_t35_k10",
        "specgnn": "vib2mol_legacy_nist/specgnn_clean_joint_epoch53_epoch999_b10_t35_k10",
        "ensemble": "vib2mol_legacy_nist/clean_joint_epoch22_ensemble_epoch999_epoch725_b10_t35_k10plus5",
        "ensemble_candidate": "vib2mol_legacy_nist/ensemble_epoch999_epoch725_b10_t35_k10plus5",
        "ensemble_checkpoint_suffixes": ("/epoch999.pth", "/epoch725_acc64.pth"),
    },
    {
        "key": "sdbs_ir",
        "title": "SDBS · IR",
        "input_modality": "ir",
        "records": 282,
        "candidate": "vib2mol_legacy_sdbs/mask999_ir_only_b10_t35_k5",
        "harmony": "vib2mol_legacy_sdbs/clean_joint_epoch22_mask999_ir_only_b10_t35_k5",
        "specgnn": "vib2mol_legacy_sdbs/specgnn_clean_joint_epoch53_mask999_ir_only_b10_t35_k5",
        "ensemble": "vib2mol_legacy_sdbs/clean_joint_epoch22_ensemble_ir_b10_t35_k10",
        "ensemble_candidate": "vib2mol_legacy_sdbs/ensemble_ir_mask999_dedicated999_b10_t35_k10",
    },
    {
        "key": "sdbs_raman",
        "title": "SDBS · Raman",
        "input_modality": "raman",
        "records": 282,
        "candidate": "vib2mol_legacy_sdbs/mask999_raman_only_b10_t35_k5",
        "harmony": "vib2mol_legacy_sdbs/clean_joint_epoch22_mask999_raman_only_b10_t35_k5",
        "specgnn": "vib2mol_legacy_sdbs/specgnn_clean_joint_epoch53_mask999_raman_only_b10_t35_k5",
        "ensemble": "vib2mol_legacy_sdbs/clean_joint_epoch22_ensemble_raman_b10_t35_k10",
        "ensemble_candidate": "vib2mol_legacy_sdbs/ensemble_raman_mask999_dedicated999_b10_t35_k10",
    },
    {
        "key": "sdbs_both",
        "title": "SDBS · IR + Raman",
        "input_modality": "both",
        "records": 282,
        "candidate": "vib2mol_legacy_sdbs/mask999_test_b10_t35_k5",
        "harmony": "vib2mol_legacy_sdbs/clean_joint_epoch22_mask999_both_b10_t35_k5",
        "specgnn": "vib2mol_legacy_sdbs/specgnn_clean_joint_epoch53_mask999_both_b10_t35_k5",
        "ensemble": "vib2mol_legacy_sdbs/factorial_999_b10_b40_t35_k10/scores/dual_b10",
        "ensemble_candidate": "vib2mol_legacy_sdbs/factorial_999_b10_b40_t35_k10/candidates/dual_b10",
        "matching_alternate": "vib2mol_legacy_sdbs/factorial_999_b10_b40_t35_k10/matching/single_b10",
        "matching_alternate_candidate": "vib2mol_legacy_sdbs/factorial_999_b10_b40_t35_k10/candidates/mask_b10",
    },
)
METHODS = (
    ("matching", "Baseline", "#537B9D", "s"),
    ("specgnn", "SpecGNN", "#548E80", "^"),
    ("harmony", "HARMONY", HARMONET_COLOR, "o"),
    ("ensemble", "HARMONY\n(ensemble)", HARMONET_COLOR, "o"),
)


# ---------------------------------------------------------------------
# Input loading and validation
# ---------------------------------------------------------------------

def checked_fraction(value, description):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {description}: {value}")
    return value


def load_matching(path):
    if not path.is_file():
        return {}
    rows = read_json(path)
    if set(rows) - {panel["key"] for panel in PANELS}:
        raise ValueError("Matching JSON contains an unknown panel key")
    return rows


def load_panel(panel, matching):
    candidate_dir = RESULTS / panel["candidate"]
    harmony_dir = RESULTS / panel["harmony"]
    specgnn_dir = RESULTS / panel["specgnn"]
    candidate_manifest = read_json(candidate_dir / "manifest.json")
    candidate_hash = sha256(candidate_dir / "candidates.jsonl")
    candidate_modality = candidate_manifest.get("input_modality", "both")
    if panel["key"] == "nist_ir":
        if candidate_modality not in ("both", "ir"):
            raise ValueError("NIST candidate pool must be IR-only")
    elif candidate_modality != panel["input_modality"]:
        raise ValueError(f"Candidate modality differs: {panel['key']}")
    if not candidate_manifest["generator_checkpoint"].endswith("/epoch999.pth"):
        raise ValueError(f"Non-epoch999 generator: {panel['key']}")
    harmony_manifest = read_json(harmony_dir / "manifest.json")
    harmony_summary = read_json(harmony_dir / "summary.json")
    if not candidate_manifest.get("full_cohort"):
        raise ValueError(f"Incomplete candidate pool: {panel['key']}")
    if harmony_manifest["candidate_file_sha256"] != candidate_hash:
        raise ValueError(f"HARMONY used a different candidate pool: {panel['key']}")
    if harmony_summary["records"] != panel["records"]:
        raise ValueError(f"HARMONY cohort differs: {panel['key']}")
    if (harmony_summary["ranking_decision_complete_fraction"] != 1.0
            or harmony_summary["score_failures"]):
        raise ValueError(f"Incomplete HARMONY ranking: {panel['key']}")

    values = harmony_summary["all_with_missing_score_fallback"]
    rates = {
        "baseline": checked_fraction(
            values["formula_filtered_beam_top1"], "baseline top-1"),
        "harmony": checked_fraction(
            values["harmony_reranked_top1"], "HARMONY top-1"),
    }
    oracle = checked_fraction(values["oracle_at_k"], "candidate oracle")
    ensemble_hash = None
    ensemble_oracle = None
    if panel["ensemble"] is not None:
        ensemble_dir = RESULTS / panel["ensemble"]
        ensemble_candidate_dir = RESULTS / panel["ensemble_candidate"]
        ensemble_manifest = read_json(ensemble_dir / "manifest.json")
        ensemble_summary = read_json(ensemble_dir / "summary.json")
        ensemble_pool = read_json(ensemble_candidate_dir / "manifest.json")
        ensemble_hash = sha256(ensemble_candidate_dir / "candidates.jsonl")
        if (ensemble_manifest["candidate_file_sha256"] != ensemble_hash
                or not ensemble_pool["full_cohort"]
                or ensemble_summary["records"] != panel["records"]
                or ensemble_summary["ranking_decision_complete_fraction"] != 1.0
                or ensemble_summary["score_failures"]):
            raise ValueError(f"Incomplete or mismatched ensemble: {panel['key']}")
        if ensemble_summary["complete_record_fraction"] != 1.0:
            scored = round(ensemble_summary["complete_record_fraction"] * panel["records"])
            if not (ensemble_summary.get("ranking_only_singletons")
                    and scored + ensemble_summary["singleton_records"] == panel["records"]):
                raise ValueError(f"Unexplained ensemble score gaps: {panel['key']}")
        if ensemble_manifest["harmonet_sha256"] != harmony_manifest["harmonet_sha256"]:
            raise ValueError(f"Ensemble uses another HARMONY checkpoint: {panel['key']}")
        ensemble_modality = ensemble_pool.get("input_modality", "both")
        if panel["key"] == "nist_ir":
            if ensemble_modality not in ("both", "ir"):
                raise ValueError("NIST ensemble must use IR inputs")
        elif ensemble_modality != panel["input_modality"]:
            raise ValueError(f"Ensemble modality differs: {panel['key']}")
        if len(ensemble_pool["source_pools"]) != 2:
            raise ValueError(f"Ensemble does not contain two sources: {panel['key']}")
        expected_suffixes = panel.get(
            "ensemble_checkpoint_suffixes", ("/epoch999.pth", "/epoch999.pth")
        )
        observed_checkpoints = [
            source["generator_checkpoint"] for source in ensemble_pool["source_pools"]
        ]
        if any(not checkpoint.endswith(suffix) for checkpoint, suffix in
               zip(observed_checkpoints, expected_suffixes)):
            raise ValueError(f"Ensemble generator differs: {panel['key']}")
        ensemble_values = ensemble_summary["all_with_missing_score_fallback"]
        rates["ensemble"] = checked_fraction(
            ensemble_values["harmony_reranked_top1"], "ensemble HARMONY top-1")
        ensemble_oracle = checked_fraction(
            ensemble_values["oracle_at_k"], "ensemble candidate oracle")
        if rates["ensemble"] > ensemble_oracle + 1e-10:
            raise ValueError(f"Ensemble ranking exceeds its pool oracle: {panel['key']}")
    spec_hash = None
    if (specgnn_dir / "summary.json").is_file():
        spec_manifest = read_json(specgnn_dir / "manifest.json")
        spec_summary = read_json(specgnn_dir / "summary.json")
        spec_hash = spec_manifest["specgnn_checkpoint_sha256"]
        if spec_manifest["candidate_file_sha256"] != candidate_hash:
            raise ValueError(f"SpecGNN used a different candidate pool: {panel['key']}")
        if spec_manifest.get("input_modality", panel["input_modality"]) != panel["input_modality"]:
            raise ValueError(f"SpecGNN scored a different modality: {panel['key']}")
        if (spec_summary["records"] != panel["records"]
                or spec_summary["complete_record_fraction"] != 1.0):
            raise ValueError(f"Incomplete SpecGNN cohort: {panel['key']}")
        spec_rates = spec_summary["all_with_missing_score_fallback"]
        if not np.isclose(spec_rates["formula_filtered_beam_top1"], rates["baseline"]):
            raise ValueError(f"SpecGNN baseline differs: {panel['key']}")
        if not np.isclose(spec_rates["oracle_at_k"], oracle):
            raise ValueError(f"SpecGNN oracle differs: {panel['key']}")
        rates["specgnn"] = checked_fraction(
            spec_rates["specgnn_reranked_top1"], "SpecGNN top-1")

    matching_source = None
    matching_candidate_hash = None
    matching_different_pool = False
    match = matching.get(panel["key"])
    if match is not None:
        if (match["records"] != panel["records"]
                or match["input_modality"] != panel["input_modality"]):
            raise ValueError(f"Vib2Mol matching pool/cohort differs: {panel['key']}")
        matching_source = match["source"]
        reported_hash = match.get("candidate_sha256")
        if reported_hash is not None and reported_hash != candidate_hash:
            raise ValueError(f"Vib2Mol matching pool differs: {panel['key']}")
        if reported_hash is None and not matching_source.startswith("user-reported"):
            raise ValueError(f"Unverified matching source: {panel['key']}")
        rates["matching"] = checked_fraction(match["top1"], "matching top-1")
        matching_candidate_hash = reported_hash
    elif "matching_alternate" in panel:
        matching_dir = RESULTS / panel["matching_alternate"]
        matching_candidate_dir = RESULTS / panel["matching_alternate_candidate"]
        matching_manifest = read_json(matching_dir / "manifest.json")
        matching_summary = read_json(matching_dir / "summary.json")
        matching_pool = read_json(matching_candidate_dir / "manifest.json")
        matching_candidate_hash = sha256(matching_candidate_dir / "candidates.jsonl")
        if (matching_manifest["candidate_file_sha256"] != matching_candidate_hash
                or matching_summary["records"] != panel["records"]
                or not matching_summary["full_cohort"]
                or not matching_pool["full_cohort"]):
            raise ValueError(f"Incomplete alternate matching pool: {panel['key']}")
        if matching_pool["rerank_topk"] != 10 or candidate_manifest["rerank_topk"] != 5:
            raise ValueError("Unexpected SDBS dual matching candidate-pool sizes")
        rates["matching"] = checked_fraction(
            matching_summary["matching_top1"], "alternate matching top-1")
        matching_source = str(matching_dir / "summary.json")
        matching_different_pool = matching_candidate_hash != candidate_hash
    if any(value > oracle + 1e-10 for name, value in rates.items()
           if name != "ensemble" and not (name == "matching" and matching_different_pool)):
        raise ValueError(f"A ranking exceeds the pool oracle: {panel['key']}")

    return {
        "key": panel["key"],
        "title": panel["title"],
        "records": panel["records"],
        "candidate_sha256": candidate_hash,
        "ensemble_candidate_sha256": ensemble_hash,
        "ensemble_oracle": ensemble_oracle,
        "matching_source": matching_source,
        "matching_candidate_sha256": matching_candidate_hash,
        "matching_different_pool": matching_different_pool,
        "harmonet_sha256": harmony_manifest["harmonet_sha256"],
        "specgnn_sha256": spec_hash,
        "oracle": oracle,
        "rates": rates,
    }


def load_inputs(matching_path, allow_incomplete):
    matching = load_matching(matching_path)
    rows = [load_panel(panel, matching) for panel in PANELS]
    expected_unmeasured = set()
    missing = [
        f"{row['key']}:{method}"
        for row in rows for method, *_ in METHODS
        if method not in row["rates"] and (row["key"], method) not in expected_unmeasured
    ]
    if missing and not allow_incomplete:
        raise FileNotFoundError(
            "Missing same-pool results: " + ", ".join(missing)
        )
    if len({row["harmonet_sha256"] for row in rows}) != 1:
        raise ValueError("The four panels use different HARMONY checkpoints")
    known_spec = {row["specgnn_sha256"] for row in rows
                  if row["specgnn_sha256"] is not None}
    if len(known_spec) > 1:
        raise ValueError("The four panels use different SpecGNN checkpoints")
    return rows, missing


# ---------------------------------------------------------------------
# Panels and final layout
# ---------------------------------------------------------------------

def plot_modality_panel(ax, row, panel_letter):
    ax.text(0, 1.08, panel_letter, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=13.5, fontweight="bold",
            color=TEXT_COLOR)
    ax.text(0.075, 1.08, row["title"], transform=ax.transAxes,
            ha="left", va="bottom", fontsize=12.5, color=TEXT_COLOR)
    ax.set_xlim(40, 80)
    ax.set_xticks((40, 50, 60, 70))
    ax.set_ylim(-0.55, len(METHODS) - 0.45)
    ax.invert_yaxis()
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([label for _, label, *_ in METHODS])
    for tick in ax.get_yticklabels():
        if "\n" in tick.get_text():
            tick.set_multialignment("center")
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=3)
    for index, (name, _label, color, marker) in enumerate(METHODS):
        value = row["rates"].get(name)
        if value is None:
            ax.text(1, index, "not measured", color=MUTED_COLOR,
                    va="center", fontsize=9)
            continue
        x = value * 100
        expanded_pool = name == "ensemble"
        ax.barh(index, x, height=0.56,
                color=("#F9EDEF" if name == "ensemble" else "#EAF2F7")
                if expanded_pool else color,
                edgecolor=color if expanded_pool else "none",
                linewidth=0.9 if expanded_pool else 0,
                hatch="///" if expanded_pool else None, zorder=3)
        ax.text(x - 1.1, index, f"{x:.2f}",
                va="center", ha="right", fontsize=9.3,
                color=TEXT_COLOR if expanded_pool else "white",
                fontweight="bold", zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}
                if expanded_pool else None)
    ax.spines["left"].set_color(TEXT_COLOR)
    ax.spines["bottom"].set_color(TEXT_COLOR)


def plot_agent_accuracy(ax, summary):
    ax.text(0, 1.08, "E", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=13.5, fontweight="bold", color=TEXT_COLOR)
    ax.text(.075, 1.08, "SDBS · Agent comparison", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=12.5, color=TEXT_COLOR)
    ax.set(xlim=(40, 90), xticks=[40, 50, 60, 70, 80], ylim=(-.5, 2.5),
           yticks=range(3), yticklabels=[label for _, label, _ in AGENT_METHODS])
    ax.invert_yaxis()
    for label in ax.get_yticklabels():
        label.set_multialignment("center")
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=.7)
    for index, (key, _, color) in enumerate(AGENT_METHODS):
        value = 100 * summary["correct"][key] / summary["records"]
        ax.barh(index, value, height=.56, color=color, zorder=3)
        ax.text(value-1.1, index, f"{value:.2f}", va="center", ha="right",
                fontsize=9.3, fontweight="bold", color="white")
    ax.set_xlabel("Top-1 Recall (%)")


def plot_agent_transitions(ax, summary):
    ax.text(0, 1.08, "F", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=13.5, fontweight="bold", color=TEXT_COLOR)
    ax.text(.075, 1.08, "MCP · Paired outcomes", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=12.5, color=TEXT_COLOR)
    labels = ["vs Codex", "vs fixed\nworkflow"]
    for y, key in enumerate(["pure", "fixed"]):
        for offset, metric, color, label in [(-.17, "recovered", "#548E80", "Recovered"),
                                            (.17, "lost", "#BC8B62", "Lost")]:
            value = summary["paired"][key][metric]
            ax.barh(y+offset, value, height=.29, color=color, label=label if y == 0 else None, zorder=3)
            ax.text(value+.9, y+offset, str(value), va="center", fontsize=9.3, color=color)
    ax.set(xlim=(0, 55), ylim=(-.7, 1.55), yticks=[0, 1], yticklabels=labels,
           xlabel="Number of questions", xticks=[0, 10, 20, 30, 40, 50])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=5)
    for label in ax.get_yticklabels():
        label.set_multialignment("center")
    ax.grid(axis="x", color=GRID_COLOR, linewidth=.7, zorder=0)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8)


def create_final_figure(rows, missing, agent_summary):
    figure = plt.figure(figsize=FIGSIZE)
    grid = figure.add_gridspec(
        2, 3, left=0.14, right=0.98, top=0.86, bottom=0.18,
        wspace=0.40, hspace=0.56,
    )
    for index, row in enumerate(rows):
        ax = figure.add_subplot(grid[index // 2, index % 2])
        plot_modality_panel(ax, row, "ABCD"[index])
        if index // 2 == 1:
            ax.set_xlabel("Top-1 Recall (%)")
    plot_agent_accuracy(figure.add_subplot(grid[0, 2]), agent_summary)
    plot_agent_transitions(figure.add_subplot(grid[1, 2]), agent_summary)
    # figure.suptitle("Spectral reranking across input modalities",
    #                  x=0.24, y=0.97, ha="left", fontsize=13.4,
    #                  fontweight="bold")
    # footer = (
    #     "Baseline denotes Vib2Mol matching. SDBS solid bars use top-k 5; hatched bars use expanded pools"
    #     " (dual baseline top-k 10; HARMONY two generators)."
    # )
    # if missing:
    #     footer += " Missing points are not imputed."
    # figure.text(0.24, 0.075, footer, ha="left", va="bottom",
    #             fontsize=8.4, color=MUTED_COLOR)
    # figure.text(0.24, 0.043,
    #             "NIST: 1198 clean records (17 multicomponent excluded); epoch999 top-k 10 plus epoch725 top-k 5"
    #             " in ensemble. First three matching values are user-reported.",
    #             ha="left", va="bottom",
    #             fontsize=8.4, color=MUTED_COLOR)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matching-json", type=Path,
                        default=DEFAULT_MATCHING_JSON)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Preview measured points while labeling absent ones")
    args = parser.parse_args()
    apply_manuscript_style(ROOT)
    rows, missing = load_inputs(args.matching_json, args.allow_incomplete)
    agent_records, agent_summary = load_agent_comparison()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure = create_final_figure(rows, missing, agent_summary)
    figure.savefig(OUTPUT_PNG, dpi=DPI)
    plt.close(figure)
    audit = [{
        "panel": row["key"], "records": row["records"],
        "candidate_sha256": row["candidate_sha256"],
        "ensemble_candidate_sha256": row["ensemble_candidate_sha256"],
        "harmonet_sha256": row["harmonet_sha256"],
        "specgnn_sha256": row["specgnn_sha256"],
        "matching_source": row["matching_source"],
        "matching_candidate_sha256": row["matching_candidate_sha256"],
        "matching_different_pool": row["matching_different_pool"],
        "oracle": row["oracle"],
        "ensemble_oracle": row["ensemble_oracle"],
        "no_rerank_not_plotted": row["rates"]["baseline"],
        "vib2mol_baseline": row["rates"].get("matching"),
        "specgnn": row["rates"].get("specgnn"),
        "harmony": row["rates"].get("harmony"),
        "ensemble": row["rates"].get("ensemble"),
    } for row in rows]
    with AUDIT_CSV.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    AGENT_AUDIT.write_text(json.dumps(agent_summary, indent=2)+"\n")
    with AGENT_RECORDS.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(agent_records[0]))
        writer.writeheader()
        writer.writerows(agent_records)
    print(f"Figure: {OUTPUT_PNG}")
    print(f"Audit: {AUDIT_CSV}")
    if missing:
        print("Pending: " + ", ".join(missing))


if __name__ == "__main__":
    main()
