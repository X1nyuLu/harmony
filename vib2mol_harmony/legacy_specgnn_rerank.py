"""Rerank a fixed legacy Vib2Mol pool with topology-only SpecGNN.

Use the same exported candidates and held-out evaluation cohort as
``legacy_clean_rerank``. A checkpoint trained on HarmoSpec-v3 is only an
exploratory diagnostic because many legacy NIST test molecules occur in its
training split. A fair comparison requires a checkpoint trained with the
legacy NIST/SDBS test molecules excluded.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .utils import ROOT
from .utils import sha256, target_identity
from .legacy_clean_rerank import build_cohort
from .legacy_sdbs_rerank import legacy_cursor_indices, read_jsonl, records, summarize
from .rerank import score_specgnn


def verify_scope(checkpoint, scope):
    parts = set(checkpoint.resolve().parts)
    clean = {"harmospec-v3-fullml-legacy-both-clean-v1",
             "harmospec-legacy-nist-sdbs-joint-v1"}
    if scope == "clean-heldout" and not (parts & clean):
        raise ValueError(
            "Clean-heldout scope requires a checkpoint in the clean-base or "
            "legacy-joint dataset directory; otherwise use "
            "--checkpoint-scope overlap-exploratory"
        )


def compare_same_pool(specgnn_details, harmony_dir, candidate_sha,
                      candidates=None):
    manifest = json.loads((harmony_dir / "manifest.json").read_text())
    if manifest["candidate_file_sha256"] != candidate_sha:
        raise ValueError("HARMONY and SpecGNN used different candidate pools")
    harmony = read_jsonl(harmony_dir / "per_record.jsonl")
    if len(harmony) != len(specgnn_details):
        raise ValueError("HARMONY and SpecGNN cohorts have different lengths")
    paired = []
    ambiguous = []
    margins = []
    for index, (spec, harm) in enumerate(zip(specgnn_details, harmony)):
        if (spec["index"], spec["filename"]) != (
            harm["index"], harm["filename"]
        ):
            raise ValueError("HARMONY and SpecGNN record order differs")
        result = (spec["specgnn_correct"], harm["harmony_correct"])
        paired.append(result)
        if len(spec["scores"]) > 1:
            ambiguous.append(result)
        if candidates is None or len(spec["scores"]) < 2:
            continue
        candidate = candidates[index]
        if candidate["target_inchikey"] not in candidate["prediction_inchikeys"]:
            continue
        truth_index = candidate["prediction_inchikeys"].index(
            candidate["target_inchikey"])
        scores_a, scores_b = spec["scores"], harm["scores"]
        if any(value is None or not math.isfinite(value)
               for value in scores_a + scores_b):
            continue
        margins.append({
            "specgnn_true_cosine": scores_a[truth_index],
            "harmony_true_cosine": scores_b[truth_index],
            "specgnn_margin": scores_a[truth_index] - max(
                value for position, value in enumerate(scores_a)
                if position != truth_index),
            "harmony_margin": scores_b[truth_index] - max(
                value for position, value in enumerate(scores_b)
                if position != truth_index),
        })
    return {
        "records": len(paired),
        "specgnn_top1": float(np.mean([a for a, _ in paired])),
        "harmony_top1": float(np.mean([b for _, b in paired])),
        "harmony_minus_specgnn": float(np.mean([b - a for a, b in paired])),
        "harmony_only_correct": sum(b and not a for a, b in paired),
        "specgnn_only_correct": sum(a and not b for a, b in paired),
        "ambiguous_records": len(ambiguous),
        "ambiguous_specgnn_top1": (
            float(np.mean([a for a, _ in ambiguous])) if ambiguous else None),
        "ambiguous_harmony_top1": (
            float(np.mean([b for _, b in ambiguous])) if ambiguous else None),
        "target_in_pool_common_score_records": len(margins),
        "target_candidate_cosine": {
            name: float(np.mean([item[f"{name}_true_cosine"]
                                 for item in margins])) if margins else None
            for name in ("specgnn", "harmony")
        },
        "target_vs_best_decoy_margin": {
            name: float(np.mean([item[f"{name}_margin"]
                                 for item in margins])) if margins else None
            for name in ("specgnn", "harmony")
        },
        "candidate_pool_sha256": candidate_sha,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nist", "sdbs"), required=True)
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument(
        "--input-modality", choices=("both", "ir", "raman"), default="both",
        help="Score only the spectral channel used to generate the candidates",
    )
    parser.add_argument("--specgnn-ckpt", type=Path, required=True)
    parser.add_argument("--checkpoint-scope", choices=(
        "clean-heldout", "overlap-exploratory"), required=True)
    parser.add_argument("--joint-test", type=Path, default=(
        ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1/test.lmdb"))
    parser.add_argument("--joint-manifest", type=Path, default=(
        ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1/manifest.json"))
    parser.add_argument("--metadata-dir", type=Path, default=(
        ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2"))
    parser.add_argument("--harmony-dir", type=Path,
                        help="Optional same-pool HARMONY rerank directory")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "nist" and args.input_modality == "both":
        # The original NIST LMDB contains IR only. Preserve the historical
        # default CLI while recording the effective scoring modality.
        args.input_modality = "ir"
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run on GPU-VPS or use --device cpu")
    verify_scope(args.specgnn_ckpt, args.checkpoint_scope)

    source = (ROOT / "../vib2mol-v1/datasets/vibench" / args.dataset /
              f"{args.dataset}_test.lmdb").resolve()
    candidate_file = args.candidates_dir / "candidates.jsonl"
    candidate_manifest = json.loads(
        (args.candidates_dir / "manifest.json").read_text())
    candidate_modality = candidate_manifest.get("input_modality", "both")
    if args.dataset == "nist":
        if args.input_modality != "ir":
            raise ValueError("Legacy NIST supports IR-only evaluation")
        if candidate_modality not in ("both", "ir"):
            raise ValueError("NIST candidate modality differs from IR")
    elif candidate_modality != args.input_modality:
        raise ValueError("Candidate generation and SpecGNN scoring modalities differ")
    joint_manifest = json.loads(args.joint_manifest.read_text())
    source_sha = sha256(source)
    if candidate_manifest["legacy_test_sha256"] != source_sha:
        raise ValueError("Candidate pool and legacy test LMDB differ")
    if not candidate_manifest.get("full_cohort"):
        raise ValueError("A complete candidate pool is required")
    if joint_manifest["source_holdout_sha256"][f"{args.dataset}/test"] != source_sha:
        raise ValueError("Joint clean training uses a different test holdout")
    if candidate_manifest.get("record_order") != (
        "legacy LMDB cursor order (lexicographic numeric string keys)"
    ):
        raise ValueError("Unsupported candidate record order")
    candidates = read_jsonl(candidate_file)
    old = records(source)
    cursor_indices = legacy_cursor_indices(source)
    if len(candidates) != len(old):
        raise ValueError("Candidate pool does not cover the full legacy test")
    old, rows, candidates, statuses = build_cohort(
        args, candidates, old, cursor_indices)
    predictions = [{
        "predictions": row["predictions"],
        "prediction_identities": [
            target_identity(value) for value in row["predictions"]
        ],
    } for row in candidates]
    # A one-candidate record has a fixed ranking; only ambiguous records need
    # forward inference. Keep a neutral finite score for summary completeness.
    to_score = [{**row, "predictions": [], "prediction_identities": []}
                if len(row["predictions"]) < 2 else row
                for row in predictions]
    scores, extra = score_specgnn(
        args.specgnn_ckpt, rows, to_score, args.batch_size, device)
    for index, row in enumerate(predictions):
        if len(row["predictions"]) == 1:
            scores[index] = [0.0]
    details, summary = summarize(old, candidates, scores)
    # summarize() is shared with the HARMONY scorer; rename its generic field
    # for method-specific output without changing the comparison logic.
    for detail in details:
        detail["specgnn_correct"] = detail.pop("harmony_correct")
    for cohort in ("all_with_missing_score_fallback",
                   "complete_candidate_coverage_only"):
        if summary[cohort] is not None:
            summary[cohort]["specgnn_reranked_top1"] = summary[cohort].pop(
                "harmony_reranked_top1")
            summary[cohort]["specgnn_only_correct"] = summary[cohort].pop(
                "harmony_only_correct")
    summary.update({
        "dataset": args.dataset,
        "records": len(rows),
        "original_test_records": len(cursor_indices),
        "checkpoint_scope": args.checkpoint_scope,
        "training_overlap_caveat": (
            "Exploratory: legacy test molecules may have been present in "
            "SpecGNN training; not a fair comparison with clean HARMONY."
            if args.checkpoint_scope == "overlap-exploratory" else None
        ),
        "ambiguous_records": sum(len(r["predictions"]) > 1 for r in candidates),
        "singleton_records": sum(len(r["predictions"]) == 1 for r in candidates),
        "unique_candidate_graphs": extra["unique_graphs"],
        "score_rule": (
            f"{args.input_modality} measured-modality cosine, fixed SG(7,3)"
            if args.input_modality != "both" else
            "mean measured-modality cosine, fixed SG(7,3)"
        ),
        "metadata_policy": "SpecGNN ignores metadata",
        "metadata_status": statuses,
    })
    ambiguous = [item for item, row in zip(details, candidates)
                 if len(row["predictions"]) > 1]
    summary["ambiguous_records_only"] = {
        "records": len(ambiguous),
        "formula_filtered_beam_top1": float(np.mean([
            item["base_correct"] for item in ambiguous])) if ambiguous else None,
        "specgnn_reranked_top1": float(np.mean([
            item["specgnn_correct"] for item in ambiguous])) if ambiguous else None,
        "oracle_at_k": float(np.mean([
            item["oracle_at_k"] for item in ambiguous])) if ambiguous else None,
    }
    candidate_sha = sha256(candidate_file)
    if args.harmony_dir:
        comparison = compare_same_pool(
            details, args.harmony_dir, candidate_sha, candidates)
        summary["same_pool_harmony_comparison"] = comparison
    manifest = {
        "dataset": args.dataset,
        "candidate_file_sha256": candidate_sha,
        "input_modality": args.input_modality,
        "specgnn_checkpoint": str(args.specgnn_ckpt.resolve()),
        "specgnn_checkpoint_sha256": sha256(args.specgnn_ckpt),
        "checkpoint_scope": args.checkpoint_scope,
        "joint_manifest_sha256": sha256(args.joint_manifest),
        "score_rule": summary["score_rule"],
        "identity_policy": "full InChIKey",
    }
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "per_record.jsonl").write_text(
        "\n".join(json.dumps(item) for item in details) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
