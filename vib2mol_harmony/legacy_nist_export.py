"""Export original Vib2Mol-v1 NIST IR beam candidates without editing its LMDB.

The old NIST records have no Raman column. This adapter supplies an unused
zero Raman array to the legacy collator, then removes that channel before the
model forward. Beam decoding, canonicalization and formula rejection remain
the original Vib2Mol-v1 implementation.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .utils import ROOT
from .utils import sha256
from .legacy_native_inference import native_generation, native_matching
from .legacy_sdbs_rerank import (
    full_inchikey,
    legacy_cursor_indices,
    native_code_fingerprints,
    records,
)


DEFAULT_GENERATOR = (
    ROOT / "../vib2mol-v1/checkpoints/nist/ir-kekule_smiles-formula/"
    "vib2mol_matching_shared/2025-07-18-02-00-a0b44c/epoch999.pth"
)


def load_legacy_model(module, checkpoint, model_name, device):
    state = module.load_checkpoint(str(checkpoint), device)
    kwargs = {"spectral_channel": 1}
    vocab_size = module.infer_vocab_size(state)
    if vocab_size is not None:
        kwargs["vocab_size"] = vocab_size
    model = module.build_model(model_name, **kwargs).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def matching_order(module, model, cohort, selected, device, batch_size=None, topk=5):
    """Compatibility entry point using the complete native CLI rerank path."""
    if batch_size is not None and batch_size != topk * 32:
        raise ValueError("Native matching requires batch size topk * 32")
    frame = module.pd.DataFrame(cohort)
    if "raman" not in frame:
        frame["raman"] = [np.zeros_like(value) for value in frame["ir"]]
    _, rankings = native_matching(
        module, model, selected, frame, device, topk, spectral_types=["ir"])
    return rankings


def matching_metrics(candidates, rankings, positions, topk):
    if not positions:
        raise ValueError("Empty matching evaluation cohort")
    result = {"records": len(positions)}
    for k in (1, 3, 5, 10):
        if k <= topk:
            result[f"top-{k}"] = float(np.mean([
                candidates[i]["target_inchikey"] in [
                    full_inchikey(smiles) for smiles, _ in rankings[i][:k]
                ] for i in positions
            ]))
    result["formula_filtered_beam_top1"] = float(np.mean([
        candidates[i]["target_inchikey"] in
        candidates[i]["prediction_inchikeys"][:1] for i in positions
    ]))
    result["oracle_at_k"] = float(np.mean([
        candidates[i]["target_inchikey"] in
        candidates[i]["prediction_inchikeys"] for i in positions
    ]))
    return result


def clean_nist_indices(joint_test):
    indices = set()
    for record in records(joint_test):
        if record.get("source") != "nist":
            continue
        identifier = record.get("source_record_id", "")
        prefix = "legacy-nist:test:"
        if not identifier.startswith(prefix):
            raise ValueError(f"Unexpected joint NIST record ID: {identifier}")
        indices.add(int(identifier.removeprefix(prefix)))
    return indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-repo", type=Path,
                        default=ROOT / "../vib2mol-v1")
    parser.add_argument("--split", choices=("eval", "test"), default="test")
    parser.add_argument("--generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--generator-model", choices=(
        "vib2mol_matching_shared", "vib2mol_matching_shared_mask"
    ), default="vib2mol_matching_shared")
    parser.add_argument("--matcher", type=Path,
                        help="Optionally score the frozen pool with native v1 matching")
    parser.add_argument("--matcher-model", choices=(
        "vib2mol_matching_shared", "vib2mol_matching_shared_mask"
    ), default="vib2mol_matching_shared_mask")
    parser.add_argument("--matching-batch-size", type=int,
                        help="Compatibility flag; must equal native topk * 32")
    parser.add_argument("--joint-test", type=Path, default=(
        ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1/test.lmdb"
    ))
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=3.5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if not 1 <= args.topk <= args.beam_size:
        raise ValueError("Require 1 <= topk <= beam size")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Limit must be positive")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU-VPS")
    legacy = args.legacy_repo.resolve()
    test_file = (legacy / "datasets/vibench/nist"
                 / f"nist_{args.split}.lmdb")
    checkpoint_file = args.generator.resolve()
    matcher_file = args.matcher.resolve() if args.matcher else None
    joint_test = args.joint_test.resolve()
    if matcher_file and not matcher_file.is_file():
        raise FileNotFoundError(matcher_file)
    if matcher_file and (args.split != "test" or not joint_test.is_file()):
        raise ValueError("Matched clean-cohort evaluation requires test split and joint test LMDB")
    if args.batch_size < 1:
        raise ValueError("Batch sizes must be positive")
    if args.matching_batch_size is not None and args.matching_batch_size != args.topk * 32:
        raise ValueError("Native matching requires --matching-batch-size = topk * 32")
    if not test_file.is_file() or not checkpoint_file.is_file():
        raise FileNotFoundError("Legacy test LMDB or generator checkpoint missing")
    by_key = records(test_file)
    source_indices = legacy_cursor_indices(test_file)
    if args.limit is not None:
        source_indices = source_indices[:args.limit]
    cohort = [by_key[index] for index in source_indices]

    previous = Path.cwd()
    os.chdir(legacy)
    sys.path.insert(0, str(legacy))
    try:
        specification = importlib.util.spec_from_file_location(
            "legacy_nist_infer_lm", legacy / "scripts/infer_lm.py"
        )
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        module.seed_everything(624)
        device = torch.device(args.device)
        model = load_legacy_model(module, checkpoint_file, args.generator_model, device)
        filtered, frame, legacy_metrics = native_generation(
            module, model, "nist", device, args.beam_size,
            temperature=args.temperature, batch_size=args.batch_size,
            split=args.split, limit=args.limit, spectral_types=["ir"],
        )
        if (len(filtered) != len(cohort) or frame["kekule_smiles"].tolist() !=
                [record["kekule_smiles"] for record in cohort]):
            raise ValueError("Generation returned the wrong cohort size")
        selected = [
            list(dict.fromkeys(module.canonicalize_smiles(s) for s in candidates))[:args.topk]
            for candidates in filtered
        ]
        rankings = None
        if matcher_file:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            matcher = load_legacy_model(module, matcher_file, args.matcher_model, device)
            legacy_metrics["Re-ranking"], rankings = native_matching(
                module, matcher, filtered, frame, device, args.topk,
                spectral_types=["ir"],
            )
        module.print_metrics_table(legacy_metrics)
    finally:
        os.chdir(previous)
        sys.path.pop(0)

    candidates = []
    for position, (source_index, record, predictions) in enumerate(
        zip(source_indices, cohort, selected)
    ):
        identities = [full_inchikey(value) for value in predictions]
        if any(identity is None for identity in identities):
            raise ValueError(f"Invalid selected candidate at {position}")
        candidates.append({
            "index": position,
            "source_index": source_index,
            "filename": str(source_index),
            "target_smiles": record["kekule_smiles"],
            "target_inchikey": full_inchikey(record["kekule_smiles"]),
            "formula": record["formula"],
            "predictions": predictions,
            "prediction_inchikeys": identities,
        })
    counts = [len(row["predictions"]) for row in candidates]
    summary = {
        "records": len(candidates),
        "zero_candidate_records": counts.count(0),
        "mean_candidates_per_record": float(np.mean(counts)),
        "formula_filtered_beam_top1": float(np.mean([
            row["target_inchikey"] in row["prediction_inchikeys"][:1]
            for row in candidates
        ])),
        "oracle_at_k": float(np.mean([
            row["target_inchikey"] in row["prediction_inchikeys"]
            for row in candidates
        ])),
        "topk": {
            str(k): float(np.mean([
                row["target_inchikey"] in row["prediction_inchikeys"][:k]
                for row in candidates
            ])) for k in (1, 3, 5, 10) if k <= args.topk
        },
    }
    manifest = {
        "scope": f"Original Vib2Mol-v1 NIST IR {args.split} beam candidates",
        "split": args.split,
        "records": len(candidates),
        "full_cohort": args.limit is None,
        "limit": args.limit,
        "generator_model": args.generator_model,
        "generator_checkpoint": str(checkpoint_file),
        "generator_sha256": sha256(checkpoint_file),
        "legacy_test": str(test_file),
        "legacy_test_sha256": sha256(test_file),
        "record_order": "legacy LMDB cursor order (lexicographic numeric string keys)",
        "beam_size": args.beam_size,
        "rerank_topk": args.topk,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
        "legacy_metrics": legacy_metrics,
        "matching_protocol": "native infer_lm.rerank; padded topk slots, batch=topk*32, torch.topk",
        "native_code_sha256": native_code_fingerprints(legacy),
        "identity_policy": "full InChIKey, matching legacy infer_lm.py",
        "formula_policy": "legacy generation and formula reject sampling",
        "candidate_summary": summary,
        "nist_raman_policy": "unused dummy zero channel; IR-only model input",
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "candidates.jsonl").write_text(
        "\n".join(json.dumps(row) for row in candidates) + "\n"
    )
    if rankings is not None:
        allowed = clean_nist_indices(joint_test)
        positions = [i for i, index in enumerate(source_indices) if index in allowed]
        matching_summary = {
            "full_original_test": matching_metrics(
                candidates, rankings, list(range(len(candidates))), args.topk
            ),
            "clean_harmony_cohort": matching_metrics(
                candidates, rankings, positions, args.topk
            ),
            "matcher_model": args.matcher_model,
            "matcher_checkpoint": str(matcher_file),
            "matcher_sha256": sha256(matcher_file),
            "candidate_pool_sha256": sha256(args.output_dir / "candidates.jsonl"),
            "joint_test_sha256": sha256(joint_test),
            "identity_policy": "full InChIKey",
            "input_modality": "ir",
            "full_cohort": args.limit is None,
            "native_cli_metrics": legacy_metrics["Re-ranking"],
            "matching_protocol": manifest["matching_protocol"],
        }
        for k in (1, 3, 5, 10):
            key = f"top-{k}"
            if key in legacy_metrics["Re-ranking"] and not np.isclose(
                    matching_summary["full_original_test"][key],
                    legacy_metrics["Re-ranking"][key], atol=1e-12, rtol=0):
                raise ValueError("Saved rankings disagree with native CLI metrics")
        (args.output_dir / "matching_summary.json").write_text(
            json.dumps(matching_summary, indent=2) + "\n"
        )
        (args.output_dir / "matching_per_record.jsonl").write_text("\n".join(
            json.dumps({
                "index": i, "source_index": source_indices[i],
                "target_smiles": candidates[i]["target_smiles"],
                "in_clean_harmony_cohort": source_indices[i] in allowed,
                "predictions": [smiles for smiles, _ in pool],
                "matching_scores": [score for _, score in pool],
                "matching_correct": bool(pool) and full_inchikey(pool[0][0]) ==
                    candidates[i]["target_inchikey"],
            }) for i, pool in enumerate(rankings)
        ) + "\n")
        manifest["matching_summary"] = matching_summary
        print(json.dumps(matching_summary, indent=2))
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
