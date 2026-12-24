"""Figure 5: pseudo pretraining, forward reranking and agent composition.

A compares retrieval and generation before/after pseudo pretraining, using
author-reported Vib2Mol matching aggregates; generation includes formula
filtering. B uses the same reported matching values alongside frozen-pool
forward reranking, with an additional enlarged checkpoint-union pool point.
C compares fixed workflow, Codex and Vib2Mol–HARMONY Agent for NIST IR (1,215 records)
and SDBS Raman, IR and IR+Raman (282 each), always with formula. NIST uses
the same inferred metadata and SG(14,3) in B's HARMONY points and C.
E compares reported NIST literature results under their original protocols.
F shows two held-out peptide Raman examples from sequence-grouped fivefold cross-validation, with SG(14,3).
D closes with descriptive NIST IR+formula and SDBS IR+Raman+formula
progressions. Their fourth stage merges the best/final checkpoint pools;
their final stage adds adaptive agent search. Dataset markers distinguish
the curves, with shared stage colors. D's
first two points use the same reported matching aggregates as A/B.
Single-channel agent comparisons use SG(14,3); historical SDBS dual-channel
and single-pool SpecGNN results retain their recorded SG(7,3) outputs.
Saved selected structures are rescored with reference-aware E/Z identity;
strict full InChIKey is retained in the audit. Reported matching is not
silently treated as a locally rescored same-pool control. NIST reported
matching and all subsequent stages cover 1215 records. Missing forward
outputs for 17 multicomponent records count as incorrect, with no exclusions.

The historical DFT controls differ in training configuration/checkpoint
selection from the new pseudo models. Author-reported aggregates are kept separate from locally rescored metrics
in the audit; NIST native results use the original 1,215-record test set.
"""

from pathlib import Path
import argparse
import csv
import json
import os
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
from rdkit import RDLogger, Chem
from publication.plotting.peptide_display import draw_peptide_structure
from publication.plotting.peptide_cv import DISPLAY_RANGE, describe, read_spectra

from publication.plotting.inverse_agent_data import (
    load_agent_comparison,
    load_modality_comparisons,
    load_nist_agent_comparison,
    read_json,
    sha256,
    AGENT_AUDIT,
    AGENT_RECORDS,
)
from publication.plotting.style import (
    GRID_COLOR,
    HARMONET_COLOR,
    MUTED_COLOR,
    TEXT_COLOR,
    add_panel_label,
    create_panel_grid,
    save_main_figure,
    apply_main_figure_style,
    BASELINE_COLOR,
    PSEUDO_COLOR,
    GRAPH_COLOR,
    AGENT_COLOR,
    METHOD_COLORS,
)
from scripts.evaluation.structure_identity import IDENTITY_POLICY, identity_scores


# =====================================================================
# Configuration
# =====================================================================

RESULTS = ROOT / "results"
OUTPUT_DIR = ROOT / "publication/generated"
OUTPUT_PNG = OUTPUT_DIR / "fig05_inverse_enablement.png"
AUDIT_JSON = OUTPUT_DIR / "fig05_inverse_enablement_inputs.json"
AUDIT_CSV = OUTPUT_DIR / "fig05_inverse_enablement_per_record.csv"
MODALITY_CSV = OUTPUT_DIR / "fig05_inverse_modality_per_record.csv"
PEPTIDE_NAMES = {"LT": "Leu–Thr", "FYY": "Phe–Tyr–Tyr"}
PEPTIDE_INSETS = [(0.49, 0.51, 0.49, 0.29), (0.49, 0.055, 0.49, 0.29)]
REPORTED_PRETRAINING = Path(__file__).with_name("fig05_pretraining_reported.json")
PRETRAINING_ORDER = (
    ("nist", "retrieval"),
    ("nist", "generation"),
    ("sdbs", "retrieval"),
    ("sdbs", "generation"),
)
PRETRAINING_COLORS = {
    "before_percent": METHOD_COLORS["Gaussian16"],
    "pseudo_percent": METHOD_COLORS["MACE4IR"],
}
PRETRAINING_FILL_ALPHA = .16
ROW_HEIGHTS = [4.5, 4.5, 4.5]
ROW_GAP = 2.0
COLUMN_GAP = 0.25
BOTTOM_MARGIN = 2.0
FIGURE_WIDTH_SCALE = 1.12  # More physical space between categorical ticks.
OUTPUT_PDF = ROOT / "harmony-manuscript/figures/main/fig05_inverse_enablement.pdf"
SPEC_COLOR = METHOD_COLORS["SpecGNN"]
# Fig. 2B method colors remain stable across panels; line style denotes dataset.
RERANK_COLORS = [BASELINE_COLOR, SPEC_COLOR, METHOD_COLORS["HARMONY"], METHOD_COLORS["HARMONY"]]
DATASET_STYLES = {"nist": ("o", "-"), "sdbs": ("s", "--")}
RERANKING_METHODS = (
    ("matching", "baseline", BASELINE_COLOR, None),
    ("specgnn", "SpecGNN", SPEC_COLOR, None),
    ("harmony", "HARMONY", HARMONET_COLOR, None),
    ("harmony_enlarged", "Expanded\npool", HARMONET_COLOR, None),
)
DATASETS = (
    {
        "key": "nist",
        "label": "NIST",
        "records": 1215,
        "pseudo": "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/candidates",
        "harmony": "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/candidates/harmony_inferred_sg14_v1",
        "specgnn": "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/specgnn",
        "enlarged_pool": "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/ensemble/candidates_merged",
        "extra_pool": "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/candidates_epoch999",
        "harmony_enlarged": "vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1/ensemble/candidates_merged/harmony_inferred_sg14_v1",
    },
    {
        "key": "sdbs",
        "label": "SDBS",
        "records": 282,
        "pseudo": "vib2mol_legacy_sdbs/pseudo590_both_b10_t35_k5_v1/candidates",
        "harmony": "vib2mol_legacy_sdbs/pseudo590_both_b10_t35_k5_v1/harmony",
        "specgnn": "vib2mol_legacy_sdbs/pseudo590_both_b10_t35_k5_v1/specgnn",
        "matching": "vib2mol_legacy_sdbs/pseudo590_both_b10_t35_k5_v1/matching",
        "enlarged_pool": "vib2mol_legacy_sdbs/pseudo590_999_both_b10_t35_k5_v1/candidates_merged",
        "extra_pool": "vib2mol_legacy_sdbs/pseudo590_999_both_b10_t35_k5_v1/candidates999",
        "harmony_enlarged": "vib2mol_legacy_sdbs/pseudo590_999_both_b10_t35_k5_v1/harmony",
    },
)
STAGE_LABELS = (
    "Baseline",
    "Pseudo\npretraining",
    "HARMONY\nreranking",
    "Expanded\ncandidate pool",
    "Agentic\nloop",
)
# Literature values are reported aggregates, not rescored local predictions.
LITERATURE_RESULTS = {
    "nist": [
        {"method": "UltraIR", "top1": 52.20, "reported_sd": .54,
         "source": "https://arxiv.org/html/2608.13341v2", "table": "J",
         "protocol": "IR + formula; original study five-fold evaluation; preprint"},
        {"method": "TranSpec", "top1": 53.60,
         "source": "https://doi.org/10.1021/jacs.5c05010", "table": "Abstract",
         "protocol": "Experimental NIST IR; model fusion, molecular-mass filtering and SpecGNN reranking; original reported final workflow"},
        {"method": "Vib2Mol", "top1": 55.14,
         "source": "https://arxiv.org/html/2503.07014v4", "table": "S10",
         "protocol": "IR + formula; native 1215-record NIST split"},
        {"method": "IR-Bench (FIRMPO)", "top1": 62.38,
         "source": "https://arxiv.org/html/2608.16082v1", "table": "1",
         "protocol": "IR + formula; original study split; preprint"},
        {"method": "Patch Transformer (SpecCal)", "top1": 63.654,
         "source": "https://arxiv.org/html/2607.27788v1", "table": "1",
         "protocol": "IR + formula; 520-record NIST test split; 6-13 heavy atoms; original reported SMILES-level top-1; preprint"},
    ],
    "scope": "Original reported protocols; TranSpec uses molecular-mass filtering, other methods supply formula; splits, metadata, search budgets and identity scoring are not harmonized across studies.",
}


AGENT_METHODS = (
    ("fixed", "Fixed workflow", HARMONET_COLOR),
    ("pure", "Codex alone", MUTED_COLOR),
    ("agent", "Vib2Mol–HARMONY Agent", AGENT_COLOR),
)


# =====================================================================
# Loading and validation
# =====================================================================


def load_pool(directory, expected_records, *, exclude_multicomponent=False):
    path = directory / "candidates.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    manifest = read_json(directory / "manifest.json")
    if exclude_multicomponent:
        rows = [row for row in rows if "." not in row["target_smiles"]]
    if (
        len(rows) != expected_records
        or len({r["source_index"] for r in rows}) != len(rows)
        or len({str(r["filename"]) for r in rows}) != len(rows)
        or not manifest["full_cohort"]
    ):
        raise ValueError(f"Incomplete/duplicate candidate cohort: {directory}")
    for row in rows:
        strict, _, _ = identity_scores(row["target_smiles"], row["target_smiles"])
        if not strict:
            raise ValueError(f"Invalid target in {path}")
    return rows, manifest


def score_predictions(pool, method, detail_dir=None, *, allow_missing_multicomponent=False):
    """Score saved selected structures, never reuse rounded aggregate metrics."""
    details = None
    if detail_dir is not None:
        detail_path = detail_dir / "per_record.jsonl"
        detail_rows = [json.loads(line) for line in detail_path.read_text().splitlines()]
        details = {str(row["filename"]): row for row in detail_rows}
        expected = {str(row["filename"]) for row in pool}
        if allow_missing_multicomponent:
            expected = {str(row["filename"]) for row in pool if "." not in row["target_smiles"]}
        if len(details) != len(detail_rows) or set(details) != expected:
            raise ValueError(f"Reranking cohort differs: {detail_dir}")
    output = []
    scored_index = 0
    for cohort_index, row in enumerate(pool):
        predictions = row["predictions"]
        detail = None
        missing_output = details is not None and str(row["filename"]) not in details
        if details is None:
            selected = predictions[0] if predictions else None
        elif missing_output:
            selected = None
        else:
            detail = details[str(row["filename"])]
            # Clean NIST rerank exports renumber cursor indices after excluding
            # multicomponent records; filename remains the stable join key.
            if detail["index"] not in (row["index"], scored_index) or (
                len(predictions) > 1 and not detail["complete_coverage"]
            ):
                raise ValueError(f"Incomplete/misaligned ranking: {detail_dir}:{row['filename']}")
            rank = detail["selected_original_rank"]
            if rank is not None and not 1 <= rank <= len(predictions):
                raise ValueError(f"Invalid selected rank: {detail_dir}:{row['filename']}")
            selected = predictions[rank - 1] if rank is not None else None
            scored_index += 1
        strict, aware, _ = identity_scores(selected, row["target_smiles"])
        if detail is not None and strict != detail[method + "_correct"]:
            raise ValueError(f"Strict audit differs: {detail_dir}:{row['filename']}")
        output.append(
            {
                "source_index": row["source_index"],
                "filename": str(row["filename"]),
                "target": row["target_smiles"],
                "prediction": selected,
                "strict": strict,
                "reference_aware": aware,
                "output_status": "not_produced_multicomponent" if missing_output else "scored",
            }
        )
    return output


def summarize_predictions(rows):
    return {
        "records": len(rows),
        "missing_outputs": sum(row.get("output_status") == "not_produced_multicomponent" for row in rows),
        "correct": sum(row["reference_aware"] for row in rows),
        "strict_correct": sum(row["strict"] for row in rows),
        "top1": sum(row["reference_aware"] for row in rows) / len(rows),
    }


def check_matching_targets(first, second):
    def targets(rows):
        return {
            row["source_index"]: (str(row["filename"]), row["target_inchikey"], row["formula"])
            for row in rows
        }

    if targets(first) != targets(second):
        raise ValueError("DFT/pseudo exports do not contain identical reference records")


def load_reported_pretraining(path):
    """Validate author-reported aggregates without inventing record-level audits."""
    reported = read_json(path)
    rows = reported["results"]
    keyed = {(row["dataset"], row["task"]): row for row in rows}
    if len(rows) != 4 or set(keyed) != set(PRETRAINING_ORDER):
        raise ValueError(
            "Reported pretraining results require unique NIST/SDBS retrieval/generation rows"
        )
    if (
        reported["reranking"] != "Vib2Mol matching"
        or reported["generation_formula_filtering"] is not True
    ):
        raise ValueError("Reported generation results must include matching and formula filtering")
    for row in rows:
        for field in ("before_percent", "pseudo_percent"):
            value = row[field]
            if not np.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"Invalid reported percentage: {field}={value}")
    return reported, [keyed[key] for key in PRETRAINING_ORDER]


def native_matching_summary(value, records):
    """Keep an unrounded native aggregate distinct from rescored predictions."""
    correct = round(value * records)
    if (
        not np.isfinite(value)
        or not 0 <= value <= 1
        or not np.isclose(value, correct / records, atol=1e-12, rtol=0)
    ):
        raise ValueError("Matching aggregate is inconsistent with its cohort count")
    return {
        "records": records,
        "correct": correct,
        "strict_correct": correct,
        "top1": value,
        "identity_policy": "full InChIKey",
        "reference_aware_available": False,
        "source_type": "native aggregate",
    }


def apply_reported_matching(comparisons, reported_rows):
    """Use the author's chosen aggregates consistently without rewriting audits."""
    for dataset in comparisons:
        row = next(
            row
            for row in reported_rows
            if (row["dataset"], row["task"]) == (dataset["key"], "generation")
        )
        metrics = dataset["metrics"]
        metrics["matching_local_audit"] = dict(metrics["matching"])
        metrics["matching"] = {
            "top1": row["pseudo_percent"] / 100,
            "records": row.get("pseudo_records"),
            "source_type": "author-provided terminal aggregate",
            "identity_policy": "native CLI identity; not reference-aware rescored",
            "same_frozen_pool_verified": False,
        }


def validate_panel_consistency(comparisons, agent, reported_rows):
    by_dataset = {row["key"]: row for row in comparisons}
    for row in reported_rows:
        if row["task"] == "generation" and not np.isclose(
            100 * by_dataset[row["dataset"]]["metrics"]["matching"]["top1"],
            row["pseudo_percent"],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Panels A/B disagree on reported pseudo matching")
    sdbs = by_dataset["sdbs"]
    values = progression_values(sdbs, agent, reported_rows)
    if not np.isclose(values[1], 100 * sdbs["metrics"]["matching"]["top1"]):
        raise ValueError("Panels B/D disagree on SDBS pseudo matching")
    if not np.isclose(
        sdbs["metrics"]["harmony_enlarged"]["top1"], agent["correct"]["fixed"] / agent["records"]
    ):
        raise ValueError("Panels B/C/D disagree on enlarged-pool HARMONY")


def load_matching_result(dataset, pool, candidate_dir):
    candidate_hash = sha256(candidate_dir / "candidates.jsonl")
    if dataset["key"] == "sdbs":
        directory = RESULTS / dataset["matching"]
        summary_path, manifest_path = directory / "summary.json", directory / "manifest.json"
        summary, manifest = read_json(summary_path), read_json(manifest_path)
        candidate_manifest = read_json(candidate_dir / "manifest.json")
        if (
            not summary.get("full_cohort")
            or summary["records"] != len(pool)
            or manifest["candidate_file_sha256"] != candidate_hash
            or manifest["legacy_test_sha256"] != candidate_manifest["legacy_test_sha256"]
        ):
            raise ValueError("SDBS matching scored another or incomplete candidate pool")
        result = native_matching_summary(summary["matching_top1"], len(pool))
        return result, [], [summary_path, manifest_path]

    summary_path = candidate_dir / "matching_summary.json"
    detail_path = candidate_dir / "matching_per_record.jsonl"
    summary = read_json(summary_path)
    all_rows = [json.loads(line) for line in detail_path.read_text().splitlines()]
    details = {row["source_index"]: row for row in all_rows}
    expected = {row["source_index"] for row in pool}
    if (
        not summary.get("full_cohort")
        or len(details) != len(all_rows)
        or len(all_rows) != summary["full_original_test"]["records"]
        or set(details) != expected
        or summary["candidate_pool_sha256"] != candidate_hash
    ):
        raise ValueError("NIST matching cohort or candidate pool differs")
    output = []
    for row in pool:
        detail = details[row["source_index"]]
        if (
            detail["target_smiles"] != row["target_smiles"]
            or Counter(detail["predictions"]) != Counter(row["predictions"])
            or len(detail["matching_scores"]) != len(detail["predictions"])
            or not np.isfinite(detail["matching_scores"]).all()
        ):
            raise ValueError(f"Invalid saved matching candidates: {row['source_index']}")
        selected = detail["predictions"][0] if detail["predictions"] else None
        strict, aware, _ = identity_scores(selected, row["target_smiles"])
        if strict != detail["matching_correct"]:
            raise ValueError("NIST matching strict identity audit differs")
        output.append(
            {
                "source_index": row["source_index"],
                "filename": str(row["filename"]),
                "target": row["target_smiles"],
                "prediction": selected,
                "strict": strict,
                "reference_aware": aware,
            }
        )
    result = summarize_predictions(output)
    cohort = summary["full_original_test"]
    if cohort["records"] != len(pool) or not np.isclose(
        result["strict_correct"] / len(pool), cohort["top-1"], atol=1e-12, rtol=0
    ):
        raise ValueError("NIST saved matching outcomes differ from summary")
    return result, output, [summary_path, detail_path]


def validate_enlarged_pool(single, extra, enlarged):
    check_matching_targets(single, extra)
    check_matching_targets(single, enlarged)
    extra_by_id = {row["source_index"]: row for row in extra}
    enlarged_by_id = {row["source_index"]: row for row in enlarged}
    for row in single:
        identity = row["source_index"]
        expected = set(row["prediction_inchikeys"]) | set(
            extra_by_id[identity]["prediction_inchikeys"]
        )
        actual = enlarged_by_id[identity]["prediction_inchikeys"]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError("Enlarged pool must be the complete deduplicated checkpoint union")


def load_inputs(nist_pseudo_dir=None):
    comparisons = []
    per_record = []
    sources = {}
    for dataset in DATASETS:
        ranking_dir = (
            nist_pseudo_dir
            if dataset["key"] == "nist" and nist_pseudo_dir is not None
            else RESULTS / dataset["pseudo"]
        )
        ranking_pool, pseudo_manifest = load_pool(
            ranking_dir, dataset["records"]
        )
        methods = {"no_rerank": score_predictions(ranking_pool, "baseline")}
        used_paths = [ranking_dir / "manifest.json", ranking_dir / "candidates.jsonl"]
        matching_summary, matching_rows, matching_paths = load_matching_result(
            dataset, ranking_pool, ranking_dir
        )
        if matching_rows:
            methods["matching"] = matching_rows
        used_paths.extend(matching_paths)
        for method in ("specgnn", "harmony"):
            directory = RESULTS / dataset[method]
            manifest = read_json(directory / "manifest.json")
            if manifest["candidate_file_sha256"] != sha256(ranking_dir / "candidates.jsonl"):
                raise ValueError(f"{method} scored another candidate pool")
            methods[method] = score_predictions(
                ranking_pool, method, directory, allow_missing_multicomponent=dataset["key"] == "nist"
            )
            used_paths.extend([directory / "manifest.json", directory / "per_record.jsonl"])
        enlarged_dir = RESULTS / dataset["enlarged_pool"]
        extra_dir = RESULTS / dataset["extra_pool"]
        enlarged_pool, enlarged_manifest = load_pool(
            enlarged_dir, dataset["records"]
        )
        extra_pool, extra_manifest = load_pool(
            extra_dir, dataset["records"]
        )
        validate_enlarged_pool(ranking_pool, extra_pool, enlarged_pool)
        pool_sources = enlarged_manifest["source_pools"]
        if (
            len(pool_sources) != 2
            or enlarged_manifest.get("max_candidates") is not None
            or [source["candidate_sha256"] for source in pool_sources]
            != [sha256(directory / "candidates.jsonl") for directory in (ranking_dir, extra_dir)]
        ):
            raise ValueError("Enlarged checkpoint-union provenance differs")
        for field in ("legacy_test_sha256", "beam_size", "temperature", "rerank_topk"):
            if pseudo_manifest[field] != extra_manifest[field]:
                raise ValueError(f"Enlarged pool changed more than checkpoint: {field}")
        enlarged_ranker = RESULTS / dataset["harmony_enlarged"]
        enlarged_ranking_manifest = read_json(enlarged_ranker / "manifest.json")
        single_ranking_manifest = read_json(RESULTS / dataset["harmony"] / "manifest.json")
        enlarged_summary = read_json(enlarged_ranker / "summary.json")
        if (
            enlarged_ranking_manifest["candidate_file_sha256"]
            != sha256(enlarged_dir / "candidates.jsonl")
            or enlarged_summary["ranking_decision_complete_fraction"] != 1
            or enlarged_summary["score_failures"]
        ):
            raise ValueError("Enlarged HARMONY ranking is incomplete or uses another pool")
        for field in (
            "harmonet_sha256",
            "stage_a_manifest_sha256",
            "joint_manifest_sha256",
            "score",
        ):
            if enlarged_ranking_manifest[field] != single_ranking_manifest[field]:
                raise ValueError(f"Single/enlarged HARMONY protocols differ: {field}")
        methods["harmony_enlarged"] = score_predictions(
            enlarged_pool, "harmony", enlarged_ranker, allow_missing_multicomponent=dataset["key"] == "nist"
        )
        used_paths.extend(
            [
                directory / filename
                for directory in (enlarged_dir, extra_dir)
                for filename in ("manifest.json", "candidates.jsonl")
            ]
        )
        used_paths.extend(
            [
                enlarged_ranker / filename
                for filename in ("manifest.json", "summary.json", "per_record.jsonl")
            ]
        )
        summaries = {key: summarize_predictions(rows) for key, rows in methods.items()}
        summaries["matching"] = matching_summary
        single_outcomes = {
            row["source_index"]: row["reference_aware"] for row in methods["harmony"]
        }
        enlarged_outcomes = {
            row["source_index"]: row["reference_aware"] for row in methods["harmony_enlarged"]
        }
        comparisons.append(
            {
                "key": dataset["key"],
                "label": dataset["label"],
                "metrics": summaries,
                "reranking_pool": str(ranking_dir),
                "enlarged_pool": str(enlarged_dir),
                "pseudo_generator": pseudo_manifest["generator_checkpoint"],
                "enlargement": {
                    "generator_sources": pool_sources,
                    "single_oracle": sum(
                        any(identity_scores(s, row["target_smiles"])[1] for s in row["predictions"])
                        for row in ranking_pool
                    )
                    / len(ranking_pool),
                    "enlarged_oracle": sum(
                        any(identity_scores(s, row["target_smiles"])[1] for s in row["predictions"])
                        for row in enlarged_pool
                    )
                    / len(enlarged_pool),
                    "recovered": sum(
                        enlarged_outcomes[key] and not single_outcomes[key]
                        for key in single_outcomes
                    ),
                    "lost": sum(
                        single_outcomes[key] and not enlarged_outcomes[key]
                        for key in single_outcomes
                    ),
                },
            }
        )
        per_record.extend(
            dict(row, dataset=dataset["key"], method=method)
            for method, rows in methods.items()
            for row in rows
        )
        sources.update({str(path): sha256(path) for path in used_paths})
    agent_rows, agent_summary = load_agent_comparison()
    return comparisons, per_record, sources, agent_rows, agent_summary


def load_peptide_cases():
    """Retain the two author-selected powder examples with their out-of-fold predictions."""
    spectra, audit = read_spectra()
    cases = [spectra[sequence, "solid"] for sequence in PEPTIDE_NAMES]
    audit.update(selection="Author-selected powder samples LT and FYY",
                 examples=[describe(case) for case in cases])
    return cases, audit


def load_main_inputs(nist_pseudo_dir=None, reported_path=REPORTED_PRETRAINING):
    """Validate cohort/pool provenance and reported-versus-rescored metrics."""
    comparisons, records, sources, agent_rows, agent = load_inputs(nist_pseudo_dir)
    reported, reported_rows = load_reported_pretraining(reported_path)
    apply_reported_matching(comparisons, reported_rows)
    validate_panel_consistency(comparisons, agent, reported_rows)
    modality_comparisons, modality_records = load_modality_comparisons(agent_rows, agent)
    nist_records, nist_agent = load_nist_agent_comparison()
    nist_fixed = next(row for row in comparisons if row["key"] == "nist")
    if nist_agent["correct"]["fixed"] != nist_fixed["metrics"]["harmony_enlarged"]["correct"]:
        raise ValueError("Panels B/C disagree on NIST enlarged-pool HARMONY")
    modality_comparisons.insert(0, nist_agent)
    modality_records = [dict(row, dataset="nist", modality="ir") for row in nist_records] + modality_records
    sources[str(reported_path)] = sha256(reported_path)
    peptide_cases, peptide_audit = load_peptide_cases()
    return dict(
        peptide_cases=peptide_cases, peptide_audit=peptide_audit,
        comparisons=comparisons,
        records=records,
        sources=sources,
        agent_rows=agent_rows,
        agent=agent,
        reported=reported,
        reported_rows=reported_rows,
        modality_comparisons=modality_comparisons,
        modality_records=modality_records,
    )


# =====================================================================
# Panel rendering
# =====================================================================


def progression_values(dataset, agent, reported_rows):
    """Reuse the validated fixed-system score, rather than a rounded constant."""
    if dataset["metrics"]["harmony"]["records"] != agent["records"]:
        raise ValueError("Single/expanded candidate-pool cohorts differ")
    matching = next(
        row for row in reported_rows if (row["dataset"], row["task"]) == (dataset["key"], "generation")
    )
    if dataset["key"] == "nist" and any(
        n != 1215 for n in (matching["records"], matching["pseudo_records"], agent["records"])
    ):
        raise ValueError("Every NIST progression stage must use all 1,215 records")
    return [
        matching["before_percent"],
        matching["pseudo_percent"],
        100 * dataset["metrics"]["harmony"]["top1"],
        100 * agent["correct"]["fixed"] / agent["records"],
        100 * agent["correct"]["agent"] / agent["records"],
    ]


def plot_progression(ax, comparisons, agent_comparisons, reported_rows, fonts):
    """Use dataset markers and shared stage colors for both progressions."""
    colors = [BASELINE_COLOR, PSEUDO_COLOR, HARMONET_COLOR, HARMONET_COLOR, AGENT_COLOR]
    for dataset in comparisons:
        agent = next(row for row in agent_comparisons
                     if row["dataset"] == dataset["key"]
                     and row["modality"] == ("ir" if dataset["key"] == "nist" else "both"))
        values = progression_values(dataset, agent, reported_rows)
        marker, linestyle = DATASET_STYLES[dataset["key"]]
        ax.plot(
            range(len(values)), values,
            color=MUTED_COLOR,
            lw=1.8,
            linestyle=linestyle,
            marker=marker,
            markersize=7,
            label=dataset["label"],
            zorder=2,
        )
        for index, (value, color) in enumerate(zip(values, colors)):
            ax.plot(index, value, marker=marker, color=color, markersize=7,
                    markerfacecolor=color,
                    linestyle="none", zorder=3)
            ax.annotate(
                f"{value:.2f}", (index, value),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=fonts["value"], color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
            )
    ax.set(xlim=(-0.15, 4.15), ylim=(45, 98), ylabel="Top-1 recall (%)",
           yticks=[50, 60, 70, 80, 90])
    ax.set_xticks(range(len(STAGE_LABELS)), STAGE_LABELS)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", multialignment="center")
    ax.tick_params(axis="x", pad=8)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.7)
    ax.legend(frameon=False, fontsize=fonts["legend"], loc="upper right",
              ncol=2, columnspacing=.8, handlelength=1.3)


def plot_pretraining(ax, reported_rows, fonts):
    width = 0.3
    for method, offset, color, label in (
        ("before_percent", -0.17, PRETRAINING_COLORS["before_percent"], "DFT-pretrained"),
        ("pseudo_percent", 0.17, PRETRAINING_COLORS["pseudo_percent"], "Pseudo-pretrained"),
    ):
        for index, row in enumerate(reported_rows):
            x = index + offset
            value = row[method]
            ax.bar(x, value, width, color=to_rgba(color, PRETRAINING_FILL_ALPHA),
                   edgecolor=color, linewidth=1.2,
                   label=label if index == 0 else None, zorder=3)
            ax.text(
                x,
                value - 2,
                f"{value:.2f}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=fonts["value"],
                color=color,
            )
    ax.set(
        xticks=range(4),
        xticklabels=[
            row["dataset"].upper() + "\n" + row["task"].capitalize() for row in reported_rows
        ],
        ylim=(40, 116),
        ylabel="Top-1 recall (%)",
        yticks=[40, 50, 60, 70, 80, 90, 100],
    )
    ax.tick_params(axis="x", labelsize=fonts["tick"])
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", multialignment="center")
    ax.tick_params(axis="x", pad=8)
    ax.axvline(1.5, color=GRID_COLOR, lw=0.7, linestyle="--")
    ax.grid(axis="y", color=GRID_COLOR, lw=0.7)
    ax.legend(frameon=False, fontsize=fonts["legend"], loc="upper right", ncol=1, columnspacing=1)


def plot_reranking(ax, comparisons, fonts):
    x = np.arange(len(RERANKING_METHODS))
    for dataset in comparisons:
        marker, linestyle = DATASET_STYLES[dataset["key"]]
        values = [100 * dataset["metrics"][method]["top1"] for method, _, _, _ in RERANKING_METHODS]
        ax.plot(
            x,
            values,
            color=MUTED_COLOR,
            label=dataset["label"],
            lw=1.8,
            linestyle=linestyle,
            marker=marker,
            markersize=7,
            zorder=2,
        )
        for position, (value, color) in enumerate(zip(values, RERANK_COLORS)):
            ax.plot(
                position,
                value,
                marker=marker,
                color=color,
                markersize=7,
                markerfacecolor=color,
                linestyle="none",
                zorder=3,
            )
            ax.annotate(
                f"{value:.2f}",
                (position, value),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fonts["value"],
                color=color,
            )
    ax.set(
        xticks=x,
        xticklabels=[label for _, label, _, _ in RERANKING_METHODS],
        xlim=(-0.4, len(x) - 0.6),
        ylim=(45, 98),
        ylabel="Top-1 recall (%)",
        yticks=[50, 60, 70, 80, 90],
    )
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", multialignment="center")
    ax.grid(axis="y", color=GRID_COLOR, lw=0.7)
    ax.legend(
        frameon=False,
        fontsize=fonts["legend"],
        loc="upper right",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.3,
    )


def plot_agent_comparison(ax, comparisons, fonts):
    """Grouped bars with room below the vertical value labels."""
    width = .23
    x = np.arange(len(comparisons))
    for method_index, (key, label, color) in enumerate(AGENT_METHODS):
        values = [100 * row["correct"][key] / row["records"] for row in comparisons]
        positions = x + (method_index - 1) * .26
        ax.bar(positions, values, width=width, color=to_rgba(color, .16),
               edgecolor=color, linewidth=1.2, label=label, zorder=3)
        for position, value in zip(positions, values):
            ax.text(position, value - 2, f"{value:.2f}", ha="center", va="top",
                    rotation=90, color=color, fontsize=fonts["value"])
    ax.set(
        xticks=x,
        xticklabels=[row["label"] for row in comparisons],
        xlim=(-0.55, len(comparisons) - .45),
        ylim=(40, 100),
        ylabel="Top-1 recall (%)",
        yticks=[40, 50, 60, 70, 80, 90, 100],
    )
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.7)
    ax.legend(frameon=False, fontsize=fonts["legend"], loc="upper right",
              ncol=1, handlelength=1.1, labelspacing=.2, borderaxespad=.3)


def plot_literature_nist(ax, comparisons, fonts):
    """Reported study means alongside the audited NIST agent outcome."""
    agent = next(row for row in comparisons if row["dataset"] == "nist")
    values = [row["top1"] for row in LITERATURE_RESULTS["nist"]]
    values.append(100 * agent["correct"]["agent"] / agent["records"])
    labels = [row["method"].replace(" (FIRMPO)", "\n(FIRMPO)")
              .replace("Patch Transformer (SpecCal)", "SpecCal")
              for row in LITERATURE_RESULTS["nist"]]
    labels.append("Vib2Mol–\nHARMONY\nAgent")
    for x, value in enumerate(values):
        color = AGENT_COLOR if x == len(values) - 1 else BASELINE_COLOR
        ax.bar(x, value, width=.58, color=to_rgba(color, .16),
               edgecolor=color, linewidth=1.2, zorder=3)
        ax.text(x, value + .6, f"{value:.2f}", ha="center", va="bottom",
                color=color, fontsize=fonts["value"])
    baseline_index = next(i for i, row in enumerate(LITERATURE_RESULTS["nist"])
                          if row["method"] == "Vib2Mol")
    baseline, agent_top1 = values[baseline_index], values[-1]
    ax.annotate("", xy=(len(values) - 1.25, agent_top1 + 1.3), xytext=(baseline_index, baseline + 2.5),
                arrowprops=dict(arrowstyle="->", color=AGENT_COLOR,
                                connectionstyle="arc3,rad=-0.35",
                                lw=1.5, shrinkA=3, shrinkB=3), zorder=4)
    ax.text((baseline_index + len(values) - 1) / 2, 73.5, f"+{agent_top1 - baseline:.2f} pp",
            ha="center", va="center", color=AGENT_COLOR,
            fontsize=fonts["value"])
    ax.set(xticks=range(len(labels)), xticklabels=labels, xlim=(-.6, len(labels) - .4),
           ylim=(50, 78), yticks=[50, 55, 60, 65, 70, 75],
           ylabel="Top-1 recall (%)")
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", multialignment="center",
             fontsize=fonts["tick"] * .85)
    ax.grid(axis="y", color=GRID_COLOR, lw=.7)


def plot_peptide_examples(ax, cases, fonts):
    """Stack peak-normalized experimental and predicted Raman spectra."""
    for index, case in enumerate(cases):
        offset = (len(cases) - 1 - index) * 1.35
        valid = case["mask"]
        experiment = np.where(valid, case["experiment"] / case["experiment"][valid].max(), np.nan)
        prediction = np.where(valid, case["prediction"] / case["prediction"][valid].max(), np.nan)
        ax.fill_between(case["grid"], offset, offset + experiment,
                        color=MUTED_COLOR, alpha=.3, linewidth=0,
                        label="Exp." if index == 0 else None)
        ax.plot(case["grid"], offset + prediction, color=HARMONET_COLOR,
                lw=1.4, label="HARMONY" if index == 0 else None)
        ax.text(.97, (offset + 1.12) / 2.95,
                PEPTIDE_NAMES[case["sequence"]],
                transform=ax.transAxes, ha="right", va="center",
                fontsize=fonts["annotation"], color=TEXT_COLOR)
    for case, bounds in zip(cases, PEPTIDE_INSETS):
        draw_peptide_structure(ax.inset_axes(bounds), Chem.MolFromSequence(case["sequence"]))
    ax.set(xlim=DISPLAY_RANGE, ylim=(0, 2.95), yticks=[],
           xticks=[400, 1000, 2000, 3000],
           xlabel="Wavenumber (cm$^{-1}$)", ylabel="Raman intensity (offset)")
    ax.legend(loc="upper right", ncol=2, frameon=False,
              fontsize=fonts["legend"], handlelength=1.3)


# =====================================================================
# Final figure
# =====================================================================


def create_final_figure(comparisons, agent, reported_rows, modality_comparisons, peptide_cases, fonts):
    # Widen columns so categorical ticks can stay horizontal at the shared font size.
    figure, grid = create_panel_grid(3, 2, row_heights=ROW_HEIGHTS, row_gap=ROW_GAP)
    figure.set_size_inches(figure.get_figwidth() * FIGURE_WIDTH_SCALE, figure.get_figheight())
    grid.update(wspace=COLUMN_GAP, bottom=BOTTOM_MARGIN / figure.get_figheight())
    axes = [figure.add_subplot(grid[row, col]) for row in range(3) for col in range(2)]
    plot_pretraining(axes[0], reported_rows, fonts)
    plot_reranking(axes[1], comparisons, fonts)
    plot_agent_comparison(axes[2], modality_comparisons, fonts)
    plot_progression(axes[3], comparisons, modality_comparisons, reported_rows, fonts)
    plot_literature_nist(axes[4], modality_comparisons, fonts)
    plot_peptide_examples(axes[5], peptide_cases, fonts)
    for ax, letter in zip(axes, "ABCDEF"):
        add_panel_label(ax, letter, inside=True)
    return figure


def export_audit(inputs):
    """Keep reported aggregates and locally rescored records distinguishable."""
    comparisons, records = inputs["comparisons"], inputs["records"]
    sources, agent_rows = inputs["sources"], inputs["agent_rows"]
    agent, reported = inputs["agent"], inputs["reported"]
    reported_rows = inputs["reported_rows"]
    audit = {
        "identity_policy": IDENTITY_POLICY,
        "identity_policy_scope": "Locally rescored forward reranking, C and D's final three points; all plotted matching values use author-provided terminal aggregates without reference-aware rescoring",
        "panel_order": {"A": "pseudo pretraining", "B": "forward reranking",
                        "C": "NIST and SDBS agent comparisons", "D": "system progression",
                        "E": "NIST literature comparison", "F": "Peptide Raman examples"},
        "literature_comparison": LITERATURE_RESULTS,
        "peptide_examples": inputs["peptide_audit"],
        "panel_c": {"status": "complete", "topic": "NIST IR and SDBS modality comparisons with formula",
                    "comparisons": inputs["modality_comparisons"],
                    "caveat": "NIST compares all 1,215 records; the 17 missing fixed-workflow outputs count as incorrect. Single-channel SG(14,3); historical dual-channel SG(7,3). This is a system comparison, not an isolated modality ablation."},
        "status": "rendered_with_author_reported_pretraining_aggregates",
        "reported_pretraining": reported,
        "datasets": comparisons,
        "agent": agent,
        "source_hashes": sources,
        "progression": [
            {"label": label, "top1_percent": value}
            for label, value in zip(
                STAGE_LABELS, progression_values(comparisons[1], agent, reported_rows)
            )
        ],
        "progression_by_dataset": {
            dataset["key"]: [
                {"label": label, "top1_percent": value}
                for label, value in zip(STAGE_LABELS, progression_values(
                    dataset,
                    next(row for row in inputs["modality_comparisons"]
                         if row["dataset"] == dataset["key"]
                         and row["modality"] == ("ir" if dataset["key"] == "nist" else "both")),
                    reported_rows,
                ))
            ] for dataset in comparisons
        },
        "caveats": [
            "D is a system progression, not an isolated factorial ablation; checkpoint ensembling enlarges the fixed pool and agent search is adaptive.",
            "D's baseline and pseudo points, A and B's matching points use author-provided aggregates; generation includes formula filtering. Selected matching predictions are unavailable for those terminal runs.",
            "Author explicitly selected terminal results as canonical: SDBS matching 70.92%, NIST matching 60.74%. Different local reruns are retained under matching_local_audit and are not plotted.",
            "HARMONY replaces matching in D rather than being stacked on it; exact cross-stage pool equality is not verified for the author-reported points.",
            "Retrieval and generation are distinct tasks; retrieval candidate-library scope was not supplied for the reported aggregates.",
            "Historical DFT/pseudo training protocols are not exactly matched.",
            "Every NIST stage uses all 1,215 test records. The forward rankers did not produce outputs for 17 multicomponent records; these count as incorrect, with no exclusions. Agent scores include actual answers to these records.",
            "NIST HARMONY B/C use the completed inferred-metadata SG(14,3) protocol. The topology-only SpecGNN B point retains its historical SG(7,3) export on the same candidates; it consumes no metadata.",
            "B's SpecGNN and single-pool HARMONY share frozen pseudo-generator pools: NIST epoch805 and SDBS epoch590. Expanded-pool HARMONY points use the complete union with corresponding epoch999 candidates. Author-reported matching pool equality is not verified.",
            "Enlarged-pool matching and SpecGNN have not been evaluated; their single-pool points must not be interpreted as same-pool controls for the enlarged-pool point.",
            "D explicitly separates single pseudo590 HARMONY from the same-generator epoch590/999 checkpoint ensemble. Its expanded-pool point uses exactly C's dual-channel fixed-workflow score and identity policy.",
        ],
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n")
    AGENT_AUDIT.write_text(json.dumps(agent, indent=2) + "\n")
    for path, rows in ((AUDIT_CSV, records), (AGENT_RECORDS, agent_rows),
                       (MODALITY_CSV, inputs["modality_records"])):
        with path.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
    return audit


# =====================================================================
# Main
# =====================================================================


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nist-pseudo-candidates",
        type=Path,
        help="Override B's NIST pool; saved rerank provenance must match",
    )
    parser.add_argument("--pretraining-reported", type=Path, default=REPORTED_PRETRAINING)
    return parser.parse_args()


def main():
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")
    fonts = apply_main_figure_style(ROOT)
    inputs = load_main_inputs(args.nist_pseudo_candidates, args.pretraining_reported)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure = create_final_figure(
        inputs["comparisons"], inputs["agent"], inputs["reported_rows"],
        inputs["modality_comparisons"], inputs["peptide_cases"], fonts
    )
    save_main_figure(figure, OUTPUT_PNG, pdf_path=OUTPUT_PDF, panel_labels="ABCDEF")
    plt.close(figure)
    audit = export_audit(inputs)
    print(
        json.dumps(
            {
                "figure": str(OUTPUT_PNG),
                "status": audit["status"],
                "reported_pretraining": inputs["reported_rows"],
                "datasets": inputs["comparisons"],
                "agent_correct": inputs["agent"]["correct"],
                "modality_correct": {row["dataset"] + ":" + row["modality"]: row["correct"] for row in inputs["modality_comparisons"]},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
