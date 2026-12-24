"""Evaluate legacy Vib2Mol candidate pools with a held-out HARMONY checkpoint.

SDBS uses source-image metadata. NIST defaults to unknown conditions; an explicit
sidecar opts into retrospective inferred annotations shared with agent inputs.
Those labels used reference identity/spectral matching and are not independently
verified measurement metadata. Keep this protocol separate from historical runs.
"""

import argparse
import hashlib
import json
from pathlib import Path

import lmdb
import numpy as np
import pickle
import torch

from regression_eval import load_model
from utils.metadata import MetadataCollater

from .utils import ROOT
from .utils import sha256, target_identity
from .legacy_sdbs_rerank import (
    full_inchikey,
    legacy_cursor_indices,
    prepare_rows,
    read_jsonl,
    records,
    summarize,
)
from .rerank import HarmonyForward, candidate_entries, score_harmony


def heldout_nist_indices(path):
    """Return original old-NIST test indices retained in the joint evaluation."""
    environment = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            indices = set()
            for index in range(length):
                row = pickle.loads(transaction.get(str(index).encode()))
                if row.get("source") != "nist":
                    continue
                prefix = "legacy-nist:test:"
                identifier = row.get("source_record_id", "")
                if not identifier.startswith(prefix):
                    raise ValueError(f"Unexpected NIST record ID: {identifier}")
                indices.add(int(identifier.removeprefix(prefix)))
            return indices
    finally:
        environment.close()


def build_cohort(args, candidates, old, cursor_indices):
    if args.dataset == "sdbs":
        sidecar = read_jsonl(args.metadata_dir / "test.jsonl")
        if len(sidecar) != len(old):
            raise ValueError("SDBS provenance sidecar and test LMDB differ")
        selected = list(range(len(old)))
        source_indices = cursor_indices
        ordered_old = [old[index] for index in source_indices]
        ordered_sidecar = [sidecar[index] for index in source_indices]
        rows, statuses = prepare_rows(
            ordered_old, ordered_sidecar, "provenance", source_indices
        )
        input_modality = getattr(args, "input_modality", "both")
        if input_modality != "both":
            availability = {
                "ir": [False, True], "raman": [True, False]
            }[input_modality]
            for row in rows:
                row["modality_available"] = np.asarray(availability, dtype=bool)
    else:
        allowed = heldout_nist_indices(args.joint_test)
        selected = [
            position for position, index in enumerate(cursor_indices)
            if index in allowed
        ]
        if len(selected) != len(allowed):
            raise ValueError("Joint NIST test indices differ from old NIST LMDB")
        source_indices = [cursor_indices[position] for position in selected]
        ordered_old = [
            {**old[index], "filename": str(index)} for index in source_indices
        ]
        rows = [{
            "metadata": {"ir": {}, "raman": {}},
            "spectrum": np.stack([
                np.zeros_like(record["ir"]), record["ir"]
            ]).astype(np.float32),
            "modality_available": np.asarray([False, True], dtype=bool),
        } for record in ordered_old]
        statuses = {"ir": {"unknown_no_image_id": len(rows)}}
        sidecar = getattr(args, "nist_metadata_sidecar", None)
        if sidecar is not None:
            from collections import Counter
            from scripts.evaluation.nist_inferred_metadata import load_conditions
            source = (ROOT / "../vib2mol-v1/datasets/vibench/nist/nist_test.lmdb").resolve()
            conditions = load_conditions(sidecar, old, source)
            for row, index in zip(rows, source_indices):
                # Match the value-only MCP payload. Annotation provenance lives
                # in the manifest/question, not a model-side inference mask.
                row["metadata"]["ir"] = conditions[index]["values"]
            statuses = {"ir": dict(Counter(
                conditions[index]["match_status"] for index in source_indices))}

    chosen = []
    for local_index, (position, source_index, record) in enumerate(
        zip(selected, source_indices, ordered_old)
    ):
        candidate = candidates[position]
        if (candidate["index"] != position
                or candidate["source_index"] != source_index
                or candidate["target_smiles"] != record["kekule_smiles"]
                or candidate["target_inchikey"] != full_inchikey(
                    record["kekule_smiles"]
                )):
            raise ValueError(f"Candidate/source mismatch at {position}")
        if args.dataset == "sdbs" and candidate["filename"] != str(
            record["filename"]
        ):
            raise ValueError(f"SDBS filename mismatch at {position}")
        chosen.append({**candidate, "index": local_index,
                       "filename": str(record.get("filename", source_index))})
    return ordered_old, rows, chosen, statuses


def cached_forward(args):
    """Load only Stage B; require every Stage-A harmonic to be in a signed cache."""
    forward = object.__new__(HarmonyForward)
    forward.cache_dir = args.harmonic_cache_dir
    forward.model = load_model(args.harmonet_ckpt, torch.device(args.device))
    forward.collator = MetadataCollater(ROOT / "datasets/harmospec-v3")
    forward.device = torch.device(args.device)
    forward.failed_theory = {}
    forward.force_sources = {}
    forward.direct_failures = {}
    return forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nist", "sdbs"), required=True)
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--harmonet-ckpt", type=Path, required=True)
    parser.add_argument("--harmonic-cache-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, default=(
        ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2"
    ))
    parser.add_argument("--nist-metadata-sidecar", type=Path,
                        help="Opt into audited inferred NIST test conditions; use a new output directory")
    parser.add_argument("--joint-test", type=Path, default=(
        ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1/test.lmdb"
    ))
    parser.add_argument("--joint-manifest", type=Path, default=(
        ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1/manifest.json"
    ))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sg-window", type=int, default=14, help="0 disables; use 7 for historical runs")
    parser.add_argument("--sg-order", type=int, default=3)
    parser.add_argument(
        "--allow-cpu-stage-a", action="store_true",
        help="Permit uncached Stage-A inference on CPU (slow; use only when GPU is unavailable)",
    )
    parser.add_argument(
        "--input-modality", choices=("both", "ir", "raman"), default="both",
        help="Score only the modality used to generate the candidate pool",
    )
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.nist_metadata_sidecar is not None and args.dataset != "nist":
        parser.error("--nist-metadata-sidecar is defined only for NIST")

    source = (ROOT / "../vib2mol-v1/datasets/vibench" / args.dataset
              / f"{args.dataset}_test.lmdb").resolve()
    candidate_file = args.candidates_dir / "candidates.jsonl"
    candidate_manifest = json.loads(
        (args.candidates_dir / "manifest.json").read_text()
    )
    if candidate_manifest.get("input_modality", "both") != args.input_modality:
        raise ValueError("Candidate generation and HARMONY scoring modalities differ")
    if args.dataset == "nist" and args.input_modality != "both":
        raise ValueError("This single-modality experiment is defined for SDBS only")
    joint_manifest = json.loads(args.joint_manifest.read_text())
    if candidate_manifest["legacy_test_sha256"] != sha256(source):
        raise ValueError("Candidate pool and legacy test LMDB differ")
    if not candidate_manifest.get("full_cohort"):
        raise ValueError("Only a complete candidate pool is accepted")
    if joint_manifest["source_holdout_sha256"][
        f"{args.dataset}/test"
    ] != sha256(source):
        raise ValueError("Joint HARMONY training has a different holdout source")
    if candidate_manifest.get("record_order") != (
        "legacy LMDB cursor order (lexicographic numeric string keys)"
    ):
        raise ValueError("Candidate pool has an unsupported record order")
    candidates = read_jsonl(candidate_file)
    old = records(source)
    cursor_indices = legacy_cursor_indices(source)
    if len(candidates) != len(old):
        raise ValueError("Candidate pool does not cover the entire legacy test")
    old, rows, candidates, metadata_status = build_cohort(
        args, candidates, old, cursor_indices
    )

    from scripts.harmospec.predict_smiles import DEFAULT_CHECKPOINTS

    expected_stage_a = {
        name: sha256(ROOT / DEFAULT_CHECKPOINTS[name])
        for name in (
            "energy", "forces", "energy_forces", "Hi", "Hij",
            "dedipole", "depolar",
        )
    }
    cache_manifest = args.harmonic_cache_dir / "stage_a_manifest.json"
    if cache_manifest.is_file():
        if json.loads(cache_manifest.read_text()) != expected_stage_a:
            raise ValueError("Harmonic cache uses different Stage-A checkpoints")
    elif args.cached_only or (
        args.harmonic_cache_dir.exists()
        and any(args.harmonic_cache_dir.iterdir())
    ):
        raise FileNotFoundError(f"Unversioned harmonic cache: {cache_manifest}")
    else:
        args.harmonic_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_manifest.write_text(json.dumps(expected_stage_a, indent=2) + "\n")
    predictions = [{
        "predictions": row["predictions"],
        "prediction_identities": [
            target_identity(value) for value in row["predictions"]
        ],
    } for row in candidates]
    skip_singletons = args.dataset == "nist"
    unique = sorted({
        canonical for row_index, _, _, canonical in candidate_entries(predictions)
        if canonical is not None and (
            not skip_singletons or len(predictions[row_index]["predictions"]) > 1
        )
    })
    missing = [canonical for canonical in unique if not (
        args.harmonic_cache_dir
        / f"{hashlib.sha256(canonical.encode()).hexdigest()[:24]}.npz"
    ).is_file()]
    if args.cached_only and missing:
        raise RuntimeError(
            f"{len(missing)}/{len(unique)} candidate harmonics are uncached; "
            "run without --cached-only on a GPU before CPU-only rescoring"
        )
    if args.cached_only:
        forward = cached_forward(args)
    else:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if args.device == "cpu" and not args.allow_cpu_stage_a:
            raise RuntimeError(
                "Uncached Stage-A inference on CPU requires --allow-cpu-stage-a"
            )
        forward = HarmonyForward(
            torch.device(args.device), args.harmonic_cache_dir,
            args.harmonet_ckpt, gradient_fallback=True,
        )
    from utils.spectral_postprocessing import validate_sg
    validate_sg(args.sg_window, args.sg_order)
    forward.sg_window, forward.sg_order = args.sg_window, args.sg_order
    manifest = {
        "dataset": args.dataset,
        "records": len(rows),
        "original_test_records": len(cursor_indices),
        "candidate_file_sha256": sha256(candidate_file),
        "harmonet_sha256": sha256(args.harmonet_ckpt),
        "stage_a_manifest_sha256": sha256(cache_manifest),
        "joint_manifest_sha256": sha256(args.joint_manifest),
        "metadata_policy": (
            "SDBS source-image provenance" if args.dataset == "sdbs"
            else "retrospective inferred NIST annotations; unresolved remains unknown"
            if args.nist_metadata_sidecar is not None else "unknown; no target-spectrum-inferred labels"
        ),
        "metadata_status": metadata_status,
        **({"input_modality": args.input_modality}
           if args.input_modality != "both" else {}),
        "cached_only": args.cached_only,
        "harmonic_cache_dir": str(args.harmonic_cache_dir.resolve()),
        "score": (
            f"{args.input_modality} measured-modality cosine, HARMONY SG({args.sg_window},{args.sg_order})"
            if args.input_modality != "both" else
            f"mean measured-modality cosine, HARMONY SG({args.sg_window},{args.sg_order})"
        ),
        "identity_policy": "full InChIKey",
        "excluded_nist_records": (
            len(cursor_indices) - len(rows) if args.dataset == "nist" else 0
        ),
    }
    if args.nist_metadata_sidecar is not None:
        manifest["inferred_metadata"] = {
            "sidecar": str(args.nist_metadata_sidecar.resolve()),
            "sidecar_sha256": sha256(args.nist_metadata_sidecar),
            "summary_sha256": sha256(args.nist_metadata_sidecar.parent / "summary.json"),
            "loader_sha256": sha256(ROOT / "scripts/evaluation/nist_inferred_metadata.py"),
            "model_payload": "five scientific values; same as MCP; no inference-confidence mask",
            "caveat": "Recovery used reference identities and spectral similarity; not independently verified labels.",
        }
    output_manifest = args.output_dir / "manifest.json"
    if output_manifest.is_file():
        if json.loads(output_manifest.read_text()) != manifest:
            raise ValueError("Existing output directory has different provenance")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Unversioned output: {args.output_dir}")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    scores, extra = score_harmony(
        forward, rows, predictions, args.output_dir,
        skip_singletons=skip_singletons,
    )
    details, summary = summarize(old, candidates, scores)
    decisions_complete = [
        len(row["predictions"]) <= 1 or all(
            value is not None for value in values
        )
        for row, values in zip(candidates, scores)
    ]
    summary.update({
        "dataset": args.dataset,
        "full_cohort": (candidate_manifest.get("full_cohort") is True
                        and len(rows) == len(cursor_indices)),
        "records": len(rows),
        "original_test_records": len(cursor_indices),
        "candidate_pool_oracle": summary[
            "all_with_missing_score_fallback"
        ]["oracle_at_k"],
        "missing_harmonic_candidates_at_start": len(missing),
        "score_failures": extra["failures"],
        "force_source_counts": extra["force_source_counts"],
        "ranking_only_singletons": skip_singletons,
        "ranking_decision_complete_fraction": float(np.mean(decisions_complete)),
        "singleton_records": sum(
            len(row["predictions"]) == 1 for row in candidates
        ),
        "legacy_native_matching_top1": (
            candidate_manifest.get("legacy_metrics", {})
            .get("Re-ranking", {}).get("top-1")
            if args.dataset == "sdbs" else None
        ),
    })
    if args.nist_metadata_sidecar is not None:
        summary.update(metadata_policy=manifest["metadata_policy"],
                       inferred_metadata=manifest["inferred_metadata"],
                       metadata_status=metadata_status)
    (args.output_dir / "per_record.jsonl").write_text(
        "\n".join(json.dumps(row) for row in details) + "\n"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
