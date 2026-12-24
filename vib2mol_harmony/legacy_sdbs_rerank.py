"""Exploratory HARMONY reranking on the original Vib2Mol-v1 SDBS test set.

``export`` runs the unmodified legacy generator and records its formula-filtered
beam candidates. ``merge`` interleaves two frozen candidate pools and removes
duplicate molecular identities. ``matching-rerank`` and ``rerank`` score the
same frozen pool with the legacy matcher and HARMONY, respectively. HARMONY uses
the original spectra, never the refreshed spectra, and optionally adds
provenance-matched metadata from a separate audit.
The current HARMONY checkpoint has training overlap with this legacy test set;
this command deliberately requires an explicit acknowledgement of that fact.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import time

import lmdb
import numpy as np
import torch
from rdkit import Chem

from .utils import ROOT
from .utils import sha256
from .legacy_native_inference import native_generation, native_matching


DEFAULT_LEGACY = (ROOT / "../vib2mol-v1").resolve()
DEFAULT_GENERATOR = (
    "checkpoints/sdbs/ir-raman-kekule_smiles-formula/"
    "vib2mol_matching_shared/2025-07-18-02-20-a2c37b/epoch999.pth"
)
DEFAULT_MATCHER = (
    "checkpoints/sdbs/ir-raman-kekule_smiles/"
    "vib2mol_matching_shared/2025-07-16-15-24-9a8d24/epoch999.pth"
)
DEFAULT_GENERATOR_MODEL = "vib2mol_matching_shared"
DEFAULT_MATCHER_MODEL = "vib2mol_matching_shared"
DEFAULT_LEGACY_HARMONET = (
    ROOT / "checkpoints/harmospec-legacy-sdbs-fullml-v1/exp_ir-exp_raman/"
    "harmonet_graph_crossattn_all_heavy_nodes_seam/"
    "2026-09-23-09-42-e8ee09/epoch68.pth"
)


def native_code_fingerprints(legacy):
    """Record the native implementations used by this inference run."""
    return {
        str(path.relative_to(legacy)): sha256(path)
        for path in (
            legacy / "scripts/infer_lm.py", legacy / "models/base.py",
            legacy / "models/Vib2Mol_Matching_shared.py",
            legacy / "models/Vib2Mol_Matching_shared_mask.py",
            legacy / "models/modules.py",
        )
    }


def matching_record_outputs(candidates, rankings, metrics):
    """Validate serialized rankings against the metrics printed by native v1."""
    if len(candidates) != len(rankings) or not candidates:
        raise ValueError("Native matching returned the wrong record count")
    rows = []
    for record, pool in zip(candidates, rankings):
        predictions = [smiles for smiles, _ in pool]
        rows.append({
            "index": record["index"], "source_index": record["source_index"],
            "filename": record["filename"],
            "target_smiles": record["target_smiles"],
            "predictions": predictions,
            "matching_scores": [score for _, score in pool],
            "matching_correct": bool(pool) and full_inchikey(predictions[0]) ==
                record["target_inchikey"],
        })
    for key, value in metrics.items():
        if not key.startswith("top-"):
            continue
        k = int(key.removeprefix("top-"))
        saved = np.mean([
            record["target_inchikey"] in [
                full_inchikey(smiles) for smiles in row["predictions"][:k]]
            for record, row in zip(candidates, rows)
        ])
        if not np.isclose(saved, value, atol=1e-12, rtol=0):
            raise ValueError(f"Saved rankings disagree with native CLI {key}")
    return rows


def records(path):
    environment = lmdb.open(
        str(path), readonly=True, lock=False, subdir=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            return [
                pickle.loads(transaction.get(str(index).encode()))
                for index in range(length)
            ]
    finally:
        environment.close()


def legacy_cursor_indices(path):
    """Return the numeric record keys in the exact order used by infer_lm.py."""
    environment = lmdb.open(
        str(path), readonly=True, lock=False, subdir=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            indices = [
                int(key) for key, _ in transaction.cursor() if key != b"length"
            ]
        if len(indices) != length or sorted(indices) != list(range(length)):
            raise ValueError("Legacy SDBS LMDB does not have contiguous numeric keys")
        return indices
    finally:
        environment.close()


def full_inchikey(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    try:
        return Chem.MolToInchiKey(molecule)
    except (ValueError, RuntimeError):
        return None


def read_jsonl(path):
    path = Path(path)
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def legacy_rerank_candidates(smiles_list, canonicalize, topk):
    """Match infer_lm.rerank's real (non-padding) candidate slots exactly."""
    selected = list(dict.fromkeys(
        canonicalize(value) for value in smiles_list
    ))[:topk]
    if any(value is None for value in selected):
        raise ValueError("Invalid formula-filtered candidate")
    return selected


def merge_candidate_rows(first, second, max_candidates=None):
    """Interleave two aligned beams, deduplicating by full molecular identity."""
    identity_fields = (
        "index", "source_index", "filename", "target_smiles",
        "target_inchikey", "formula",
    )
    merged = []
    for row_index, (left, right) in enumerate(zip(first, second)):
        if any(left.get(field) != right.get(field) for field in identity_fields):
            raise ValueError(f"Candidate cohorts differ at row {row_index}")
        if left["index"] != row_index:
            raise ValueError(f"Unexpected candidate row index at {row_index}")
        sources = (left, right)
        for source in sources:
            smiles = source["predictions"]
            identities = source["prediction_inchikeys"]
            if len(smiles) != len(identities):
                raise ValueError(f"Prediction/identity count differs at {row_index}")
            if any(
                identity is None or full_inchikey(value) != identity
                for value, identity in zip(smiles, identities)
            ):
                raise ValueError(f"Invalid candidate identity at {row_index}")

        predictions = []
        identities = []
        provenance = []
        positions = {}
        longest = max(len(source["predictions"]) for source in sources)
        for rank in range(longest):
            for source_index, source in enumerate(sources):
                if rank >= len(source["predictions"]):
                    continue
                identity = source["prediction_inchikeys"][rank]
                origin = {"source": source_index, "rank": rank + 1}
                if identity in positions:
                    provenance[positions[identity]].append(origin)
                else:
                    positions[identity] = len(predictions)
                    predictions.append(source["predictions"][rank])
                    identities.append(identity)
                    provenance.append([origin])
        if max_candidates is not None:
            predictions = predictions[:max_candidates]
            identities = identities[:max_candidates]
            provenance = provenance[:max_candidates]
        merged.append({
            **{field: left[field] for field in identity_fields},
            "predictions": predictions,
            "prediction_inchikeys": identities,
            "prediction_provenance": provenance,
        })
    if len(first) != len(second):
        raise ValueError("Candidate cohorts have different record counts")
    return merged


def merge(args):
    """Create a new, immutable two-generator pool for HARMONY reranking."""
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    inputs = []
    for directory in args.candidates_dir:
        manifest_file = directory / "manifest.json"
        candidate_file = directory / "candidates.jsonl"
        manifest = json.loads(manifest_file.read_text())
        rows = read_jsonl(candidate_file)
        if manifest.get("record_order") != (
            "legacy LMDB cursor order (lexicographic numeric string keys)"
        ):
            raise ValueError(f"Unsupported record order: {directory}")
        if manifest.get("records") != len(rows):
            raise ValueError(f"Candidate count differs from manifest: {directory}")
        if manifest.get("identity_policy") != (
            "full InChIKey, matching legacy infer_lm.py"
        ) or manifest.get("formula_policy") != (
            "legacy generation and formula reject sampling"
        ):
            raise ValueError(f"Candidate protocol differs: {directory}")
        inputs.append((directory, manifest_file, candidate_file, manifest, rows))
    first_manifest, second_manifest = inputs[0][3], inputs[1][3]
    for field in ("legacy_test_sha256", "full_cohort", "limit"):
        if first_manifest.get(field) != second_manifest.get(field):
            raise ValueError(f"Candidate manifests differ in {field}")
    input_modality = first_manifest.get("input_modality", "both")
    if second_manifest.get("input_modality", "both") != input_modality:
        raise ValueError("Cannot merge candidate pools from different input modalities")
    source_name = Path(first_manifest["legacy_test"]).name
    if source_name not in ("sdbs_test.lmdb", "nist_test.lmdb"):
        raise ValueError(f"Unsupported legacy candidate source: {source_name}")
    dataset_name = source_name.removesuffix("_test.lmdb")

    rows = merge_candidate_rows(
        inputs[0][4], inputs[1][4], args.max_candidates
    )
    counts = [len(row["predictions"]) for row in rows]
    n_records = len(rows)
    summary = {
        "records": n_records,
        "zero_candidate_records": sum(count == 0 for count in counts),
        "mean_candidates_per_record": float(np.mean(counts)) if counts else None,
        "candidate_count_histogram": {
            str(count): counts.count(count) for count in sorted(set(counts))
        },
        "oracle_all": float(np.mean([
            row["target_inchikey"] in row["prediction_inchikeys"]
            for row in rows
        ])) if rows else None,
        "oracle_at_k": {
            str(k): float(np.mean([
                row["target_inchikey"] in row["prediction_inchikeys"][:k]
                for row in rows
            ]))
            for k in (1, 3, 5, 10, 20, 50)
            if rows
        },
    }
    manifest = {
        "scope": (
            f"Original Vib2Mol-v1 {dataset_name.upper()} test; "
            "two-checkpoint candidate union without HARMONY inference"
        ),
        "dataset": dataset_name,
        "pool_type": "two_generator_round_robin_full_inchikey_union",
        "input_modality": input_modality,
        "records": n_records,
        "full_cohort": first_manifest["full_cohort"],
        "limit": first_manifest.get("limit"),
        "legacy_test": first_manifest["legacy_test"],
        "legacy_test_sha256": first_manifest["legacy_test_sha256"],
        "record_order": first_manifest["record_order"],
        "identity_policy": first_manifest["identity_policy"],
        "formula_policy": first_manifest["formula_policy"],
        "max_candidates": args.max_candidates,
        "source_pools": [{
            "directory": str(directory.resolve()),
            "manifest_sha256": sha256(manifest_file),
            "candidate_sha256": sha256(candidate_file),
            "generator_checkpoint": source_manifest.get("generator_checkpoint"),
            "generator_sha256": source_manifest.get("generator_sha256"),
            "beam_size": source_manifest.get("beam_size"),
            "temperature": source_manifest.get("temperature", 3.5),
            "rerank_topk": source_manifest.get("rerank_topk"),
        } for directory, manifest_file, candidate_file, source_manifest, _ in inputs],
        "legacy_matching_status": "not evaluated on the merged candidate pool",
        "candidate_summary": summary,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "candidates.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n"
    )
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(summary, indent=2))


def validate_harmony_comparison(summary_path, candidate_file,
                                candidate_manifest, candidates):
    """Validate same-pool full scoring, including pre-full_cohort clean outputs."""
    summary_path = Path(summary_path)
    manifest = json.loads((summary_path.parent / "manifest.json").read_text())
    summary = json.loads(summary_path.read_text())
    if manifest.get("candidate_file_sha256") != sha256(candidate_file):
        raise ValueError("HARMONY used a different candidate pool")
    count = len(candidates)
    cohort = summary.get("all_with_missing_score_fallback", {})
    if (candidate_manifest.get("full_cohort") is not True
            or candidate_manifest.get("records") != count
            or summary.get("complete_record_fraction") != 1.0
            or cohort.get("records") != count):
        raise ValueError("HARMONY comparison lacks complete full-cohort scores")
    if "full_cohort" in summary:
        if summary["full_cohort"] is not True:
            raise ValueError("HARMONY explicitly reports a partial cohort")
    else:
        # Older clean outputs omit this flag, but record the source cohort size.
        if (summary.get("records") != count
                or summary.get("original_test_records") != count
                or manifest.get("records") != count
                or manifest.get("original_test_records") != count):
            raise ValueError("Cannot establish full cohort from legacy clean provenance")
    if (manifest.get("legacy_test_sha256") is not None
            and manifest["legacy_test_sha256"] != candidate_manifest["legacy_test_sha256"]):
        raise ValueError("HARMONY used a different legacy test split")
    if manifest.get("input_modality", "both") != candidate_manifest.get("input_modality", "both"):
        raise ValueError("HARMONY and matching candidate modalities differ")
    details = read_jsonl(summary_path.parent / "per_record.jsonl")
    if len(details) != count:
        raise ValueError("HARMONY per-record result count differs from candidates")
    for candidate, detail in zip(candidates, details):
        scores = detail.get("scores", [])
        if ((detail.get("index"), detail.get("filename")) !=
                (candidate["index"], candidate["filename"])
                or detail.get("complete_coverage") is not True
                or len(scores) != len(candidate["predictions"])
                or any(value is None or not np.isfinite(value) for value in scores)):
            raise ValueError("HARMONY per-record scores are incomplete or misaligned")
    top1 = cohort.get("harmony_reranked_top1")
    if (count == 0 or top1 is None or not np.isfinite(top1)
            or not np.isclose(top1, np.mean([row["harmony_correct"] for row in details]),
                              atol=1e-12, rtol=0)):
        raise ValueError("HARMONY summary differs from per-record accuracy")
    return float(top1)


def matching_rerank(args):
    """Apply the unmodified Vib2Mol-v1 matcher to a frozen candidate pool."""
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run matching rerank on GPU-VPS")
    legacy = args.legacy_repo.resolve()
    test_file = legacy / "datasets/vibench/sdbs/sdbs_test.lmdb"
    matcher = (legacy / args.matcher).resolve()
    candidate_file = args.candidates_dir / "candidates.jsonl"
    candidate_manifest = json.loads(
        (args.candidates_dir / "manifest.json").read_text()
    )
    for path in (test_file, matcher, candidate_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    if candidate_manifest.get("record_order") != (
        "legacy LMDB cursor order (lexicographic numeric string keys)"
    ):
        raise ValueError("Candidate export predates the legacy cursor-order fix")
    if candidate_manifest["legacy_test_sha256"] != sha256(test_file):
        raise ValueError("SDBS test LMDB changed since candidate export")
    candidates = read_jsonl(candidate_file)
    old_by_key = records(test_file)
    if candidate_manifest["records"] != len(candidates):
        raise ValueError("Candidate file count differs from its manifest")
    if candidate_manifest["full_cohort"] and len(candidates) != len(old_by_key):
        raise ValueError("Full-cohort candidate pool is incomplete")
    if args.limit is not None:
        candidates = candidates[:args.limit]
    source_indices = legacy_cursor_indices(test_file)[:len(candidates)]
    old = [old_by_key[index] for index in source_indices]
    for index, (source_index, record, row) in enumerate(
        zip(source_indices, old, candidates)
    ):
        if (
            row["index"] != index
            or row["source_index"] != source_index
            or row["filename"] != str(record["filename"])
            or row["target_smiles"] != record["kekule_smiles"]
            or row["target_inchikey"] != full_inchikey(record["kekule_smiles"])
            or len(row["predictions"]) != len(row["prediction_inchikeys"])
        ):
            raise ValueError(f"Candidate/source mismatch at {index}")
    actual_max = max((len(row["predictions"]) for row in candidates), default=0)
    topk = max(actual_max, candidate_manifest.get("rerank_topk", 0))
    if actual_max < 1:
        raise ValueError("Candidate pool is empty")

    harmony_top1 = None
    if args.harmony_summary is not None:
        if args.limit is not None:
            raise ValueError("Cannot compare a limited smoke run to full HARMONY")
        harmony_top1 = validate_harmony_comparison(
            args.harmony_summary, candidate_file, candidate_manifest, candidates
        )

    previous = Path.cwd()
    os.chdir(legacy)
    sys.path.insert(0, str(legacy))
    try:
        specification = importlib.util.spec_from_file_location(
            "legacy_sdbs_infer_lm", legacy / "scripts/infer_lm.py"
        )
        if specification is None or specification.loader is None:
            raise ImportError("Cannot load legacy SDBS inference script")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        module.seed_everything(624)
        checkpoint = module.load_checkpoint(str(matcher), device)
        spectral_types = candidate_manifest.get("spectral_types", ["ir", "raman"])
        input_modality = candidate_manifest.get("input_modality", "both")
        model_kwargs = {"spectral_channel": len(spectral_types)}
        vocab_size = module.infer_vocab_size(checkpoint)
        if vocab_size is not None:
            model_kwargs["vocab_size"] = vocab_size
        model = module.build_model(args.matcher_model, **model_kwargs).to(device)
        load_result = model.load_state_dict(checkpoint, strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise ValueError(
                "Matcher architecture/checkpoint mismatch: "
                f"missing={load_result.missing_keys[:8]}, "
                f"unexpected={load_result.unexpected_keys[:8]}"
            )
        frame = module.pd.DataFrame(old)
        metrics, rankings = native_matching(
            module, model, [row["predictions"] for row in candidates],
            frame, device, topk, spectral_types=spectral_types,
            ir_only=(args.matcher_model == "vib2mol_matching_shared_mask"
                     and input_modality == "ir"),
            raman_only=(args.matcher_model == "vib2mol_matching_shared_mask"
                        and input_modality == "raman"),
        )
        module.print_metrics_table({"Re-ranking": metrics})
    finally:
        os.chdir(previous)
        sys.path.pop(0)

    summary = {
        "records": len(candidates),
        "candidate_pool_type": candidate_manifest.get(
            "pool_type", "single_generator"
        ),
        "max_candidates_per_record": topk,
        "matching_model": args.matcher_model,
        "input_modality": input_modality,
        "matching_protocol": "native infer_lm.rerank; padded topk slots, batch=topk*32, torch.topk",
        "matching_top1": metrics["top-1"],
        "matching_metrics": metrics,
        "harmony_top1_same_pool": harmony_top1,
        "harmony_minus_matching_top1": (
            harmony_top1 - metrics["top-1"]
            if harmony_top1 is not None else None
        ),
        "full_cohort": args.limit is None and candidate_manifest["full_cohort"],
        "scope": "Original SDBS test; consult referenced HARMONY provenance for training scope",
    }
    manifest = {
        "candidate_file_sha256": sha256(candidate_file),
        "candidate_manifest_sha256": sha256(args.candidates_dir / "manifest.json"),
        "legacy_test_sha256": sha256(test_file),
        "matcher_checkpoint": str(matcher),
        "matcher_sha256": sha256(matcher),
        "matcher_model": args.matcher_model,
        "native_code_sha256": native_code_fingerprints(legacy),
        "matching_protocol": summary["matching_protocol"],
        "harmony_summary": (
            str(args.harmony_summary.resolve())
            if args.harmony_summary is not None else None
        ),
        "limit": args.limit,
    }
    details = matching_record_outputs(candidates, rankings, metrics)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.output_dir / "per_record.jsonl").write_text(
        "\n".join(json.dumps(row) for row in details) + "\n")
    print(json.dumps(summary, indent=2))


def export(args):
    """Run the legacy model in its own Python process and save a frozen beam."""
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    legacy = args.legacy_repo.resolve()
    generator = (legacy / args.generator).resolve()
    matcher = (legacy / args.matcher).resolve()
    test_file = legacy / "datasets/vibench/sdbs" / f"sdbs_{args.split}.lmdb"
    required_files = (generator, test_file) if args.skip_matching else (
        generator, matcher, test_file)
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run export on GPU-VPS")

    # This subcommand does not import HARMONY model modules. Putting the legacy
    # repository first resolves its own `models` and `utils` packages exactly
    # as its original inference script does.
    previous = Path.cwd()
    os.chdir(legacy)
    sys.path.insert(0, str(legacy))
    try:
        specification = importlib.util.spec_from_file_location(
            "legacy_sdbs_infer_lm", legacy / "scripts/infer_lm.py"
        )
        if specification is None or specification.loader is None:
            raise ImportError("Cannot load legacy SDBS inference script")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        module.seed_everything(624)
        device = torch.device(args.device)
        checkpoint = module.load_checkpoint(str(generator), device)
        input_modality = getattr(args, "input_modality", "both")
        is_mask_model = args.generator_model == "vib2mol_matching_shared_mask"
        if is_mask_model:
            spectral_types = ["ir", "raman"]
            input_mask_policy = (
                "Both measured spectra are supplied; the mask checkpoint replaces "
                "the unused channel with its learned mask token during inference"
                if input_modality != "both" else "Both measured spectra are used"
            )
        else:
            spectral_types = (
                ["ir", "raman"] if input_modality == "both"
                else [input_modality]
            )
            input_mask_policy = (
                "Only the selected measured spectral channel is supplied to a "
                "single-channel checkpoint"
                if input_modality != "both" else "Both measured spectra are used"
            )
        model_kwargs = {"spectral_channel": len(spectral_types)}
        vocab_size = module.infer_vocab_size(checkpoint)
        if vocab_size is not None:
            model_kwargs["vocab_size"] = vocab_size
        model = module.build_model(args.generator_model, **model_kwargs).to(device)
        generation_load = model.load_state_dict(checkpoint, strict=False)
        if generation_load.missing_keys or generation_load.unexpected_keys:
            raise ValueError(
                "Generator architecture/checkpoint mismatch: "
                f"missing={generation_load.missing_keys[:8]}, "
                f"unexpected={generation_load.unexpected_keys[:8]}"
            )
        candidates, frame, metrics = native_generation(
            module, model, "sdbs", device, args.beam_size,
            temperature=args.temperature, batch_size=args.batch_size,
            split=args.split, limit=args.limit, spectral_types=spectral_types,
            ir_only=is_mask_model and input_modality == "ir",
            raman_only=is_mask_model and input_modality == "raman",
        )
        del model
        rankings = None
        if not args.skip_matching:
            matching_checkpoint = module.load_checkpoint(str(matcher), device)
            matching_kwargs = {"spectral_channel": len(spectral_types)}
            matching_vocab = module.infer_vocab_size(matching_checkpoint)
            if matching_vocab is not None:
                matching_kwargs["vocab_size"] = matching_vocab
            matching_model = module.build_model(
                args.matcher_model, **matching_kwargs
            ).to(device)
            matching_load = matching_model.load_state_dict(
                matching_checkpoint, strict=False
            )
            if matching_load.missing_keys or matching_load.unexpected_keys:
                raise ValueError(
                    "Matcher architecture/checkpoint mismatch: "
                    f"missing={matching_load.missing_keys[:8]}, "
                    f"unexpected={matching_load.unexpected_keys[:8]}"
                )
            metrics["Re-ranking"], rankings = native_matching(
                module, matching_model, candidates, frame, device, args.topk,
                spectral_types=spectral_types,
                ir_only=(args.matcher_model == "vib2mol_matching_shared_mask"
                         and input_modality == "ir"),
                raman_only=(args.matcher_model == "vib2mol_matching_shared_mask"
                            and input_modality == "raman"),
            )
        module.print_metrics_table(metrics)
    finally:
        os.chdir(previous)
        sys.path.pop(0)

    old_by_key = records(test_file)
    source_indices = legacy_cursor_indices(test_file)
    if args.limit is not None:
        source_indices = source_indices[: args.limit]
    old = [old_by_key[index] for index in source_indices]
    if len(old) != len(frame) or len(candidates) != len(old):
        raise ValueError("Legacy inference output and SDBS test record counts differ")
    lines = []
    for index, (source_index, row, smiles_list) in enumerate(
        zip(source_indices, old, candidates)
    ):
        if row["kekule_smiles"] != frame.iloc[index]["kekule_smiles"]:
            raise ValueError(f"Legacy record order changed at {index}")
        # Repeat the canonicalization/deduplication in infer_lm.rerank before
        # taking topk. Its remaining slots are padded with '*' and masked;
        # only real candidates need a forward-spectrum score.
        selected = legacy_rerank_candidates(
            smiles_list, module.canonicalize_smiles, args.topk
        )
        lines.append(json.dumps({
            "index": index,
            "source_index": source_index,
            "filename": str(row["filename"]),
            "target_smiles": row["kekule_smiles"],
            "target_inchikey": full_inchikey(row["kekule_smiles"]),
            "formula": row["formula"],
            "predictions": selected,
            "prediction_inchikeys": [full_inchikey(value) for value in selected],
        }))
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "candidates.jsonl").write_text("\n".join(lines) + "\n")
    saved_candidates = [json.loads(line) for line in lines]
    candidate_counts = [len(row["predictions"]) for row in saved_candidates]
    candidate_summary = {
        "zero_candidate_records": sum(count == 0 for count in candidate_counts),
        "mean_candidates_per_record": float(np.mean(candidate_counts)),
        "candidate_count_histogram": {
            str(count): candidate_counts.count(count)
            for count in range(args.topk + 1)
            if count in candidate_counts
        },
        "oracle_at_k": {
            str(k): float(np.mean([
                row["target_inchikey"] in row["prediction_inchikeys"][:k]
                for row in saved_candidates
            ]))
            for k in (1, 3, 5, 10, 20, 50)
            if k <= args.topk
        },
    }
    manifest = {
        "scope": (
            f"Original Vib2Mol-v1 SDBS {args.split} candidate export; "
            "no HARMONY inference"
        ),
        "split": args.split,
        "records": len(lines),
        "beam_size": args.beam_size,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "input_modality": input_modality,
        "input_mask_policy": input_mask_policy,
        "spectral_types": spectral_types,
        "rerank_topk": args.topk,
        "generator_model": args.generator_model,
        "matcher_model": args.matcher_model,
        "limit": args.limit,
        "full_cohort": args.limit is None,
        "generator_checkpoint": str(generator),
        "generator_sha256": sha256(generator),
        "matcher_checkpoint": str(matcher) if not args.skip_matching else None,
        "matcher_sha256": sha256(matcher) if not args.skip_matching else None,
        "matching_skipped": args.skip_matching,
        "legacy_test": str(test_file),
        "legacy_test_sha256": sha256(test_file),
        "legacy_metrics": metrics,
        "native_code_sha256": native_code_fingerprints(legacy),
        "matching_protocol": "native infer_lm.rerank; padded topk slots, batch=topk*32, torch.topk",
        "candidate_summary": candidate_summary,
        "identity_policy": "full InChIKey, matching legacy infer_lm.py",
        "formula_policy": "legacy generation and formula reject sampling",
        "record_order": "legacy LMDB cursor order (lexicographic numeric string keys)",
    }
    if rankings is not None:
        details = matching_record_outputs(saved_candidates, rankings, metrics["Re-ranking"])
        (args.output_dir / "matching_per_record.jsonl").write_text(
            "\n".join(json.dumps(row) for row in details) + "\n")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({
        "records": len(lines), "legacy_metrics": metrics,
        "candidate_summary": candidate_summary,
    }, indent=2))


def prepare_rows(old, sidecar, metadata_mode, source_indices=None):
    rows = []
    status_counts = {"ir": {}, "raman": {}}
    if source_indices is None:
        source_indices = range(len(old))
    for index, record in enumerate(old):
        item = sidecar[index]
        if (
            source_indices[index] != item["index"]
            or str(record["filename"]) != item["filename"]
        ):
            raise ValueError(f"Metadata sidecar differs from old test at {index}")
        metadata = {}
        for modality in ("ir", "raman"):
            match = item[modality]
            status = match["match_status"]
            status_counts[modality][status] = status_counts[modality].get(status, 0) + 1
            if metadata_mode == "unknown":
                metadata[modality] = {}
            elif metadata_mode in ("source_unique", "provenance"):
                accepted = (
                    {"image_provenance_unique"} if metadata_mode == "provenance"
                    else {"source_unique", "image_provenance_unique"}
                )
                metadata[modality] = (
                    match["selected_metadata"] if status in accepted else {}
                )
            else:
                metadata[modality] = match["selected_metadata"] or {}
        rows.append({
            "metadata": metadata,
            "spectrum": np.stack(
                [record["raman"], record["ir"]], axis=0
            ).astype(np.float32),
            "modality_available": np.asarray([True, True], dtype=bool),
        })
    return rows, status_counts


def summarize(old, candidates, scores):
    from .rerank import ordered_positions

    if len(old) != len(candidates) or len(old) != len(scores):
        raise ValueError("Cohort size differs")
    details = []
    for index, (record, row, values) in enumerate(zip(old, candidates, scores)):
        if (
            index != row["index"]
            or str(record["filename"]) != row["filename"]
            or full_inchikey(record["kekule_smiles"]) != row["target_inchikey"]
            or len(row["predictions"]) != len(values)
        ):
            raise ValueError(f"Candidate/source mismatch at {index}")
        order = ordered_positions(values)
        identities = row["prediction_inchikeys"]
        target = row["target_inchikey"]
        complete = all(value is not None for value in values)
        details.append({
            "index": index,
            "filename": row["filename"],
            "base_correct": bool(identities and identities[0] == target),
            "harmony_correct": bool(order and identities[order[0]] == target),
            "oracle_at_k": target in identities,
            "complete_coverage": complete,
            "selected_original_rank": order[0] + 1 if order else None,
            "selected_candidate_provenance": (
                row["prediction_provenance"][order[0]]
                if order and "prediction_provenance" in row else None
            ),
            "scores": values,
        })
    complete = [item for item in details if item["complete_coverage"]]

    def rates(items):
        if not items:
            return None
        return {
            "records": len(items),
            "formula_filtered_beam_top1": float(np.mean([
                item["base_correct"] for item in items
            ])),
            "harmony_reranked_top1": float(np.mean([
                item["harmony_correct"] for item in items
            ])),
            "oracle_at_k": float(np.mean([item["oracle_at_k"] for item in items])),
            "harmony_only_correct": sum(
                item["harmony_correct"] and not item["base_correct"]
                for item in items
            ),
            "base_only_correct": sum(
                item["base_correct"] and not item["harmony_correct"]
                for item in items
            ),
        }

    return details, {
        "all_with_missing_score_fallback": rates(details),
        "complete_candidate_coverage_only": rates(complete),
        "complete_record_fraction": len(complete) / len(details),
        "fallback_policy": (
            "Missing scores rank after scored candidates; report the complete "
            "candidate coverage subset separately."
        ),
    }


def rerank(args):
    from .rerank import HarmonyForward, score_harmony, target_identity
    from scripts.harmospec.predict_smiles import DEFAULT_CHECKPOINTS

    if not args.acknowledge_training_overlap:
        raise ValueError(
            "Current HARMONY has old-SDBS-test training overlap; pass "
            "--acknowledge-training-overlap for exploratory evaluation"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run rerank on GPU-VPS")
    legacy = args.legacy_repo.resolve()
    test_file = legacy / "datasets/vibench/sdbs/sdbs_test.lmdb"
    candidate_file = args.candidates_dir / "candidates.jsonl"
    candidate_manifest = json.loads((args.candidates_dir / "manifest.json").read_text())
    if candidate_manifest.get("record_order") != (
        "legacy LMDB cursor order (lexicographic numeric string keys)"
    ):
        raise ValueError("Candidate export predates the legacy cursor-order fix")
    if candidate_manifest["legacy_test_sha256"] != sha256(test_file):
        raise ValueError("SDBS test LMDB changed since candidate export")
    old_by_key = records(test_file)
    candidates = read_jsonl(candidate_file)
    sidecar_file = args.metadata_dir / "test.jsonl"
    sidecar_by_key = read_jsonl(sidecar_file)
    cursor_indices = legacy_cursor_indices(test_file)
    if (
        len(old_by_key) != len(sidecar_by_key)
        or candidate_manifest["records"] != len(candidates)
    ):
        raise ValueError("Old SDBS, candidate, and metadata counts differ")
    if candidate_manifest["full_cohort"] and len(old_by_key) != len(candidates):
        raise ValueError("Full-cohort candidate file is incomplete")
    if args.limit is not None:
        candidates = candidates[: args.limit]
    source_indices = cursor_indices[: len(candidates)]
    if [row["source_index"] for row in candidates] != source_indices:
        raise ValueError("Candidate rows differ from the legacy LMDB cursor order")
    old = [old_by_key[index] for index in source_indices]
    sidecar = [sidecar_by_key[index] for index in source_indices]
    rows, status_counts = prepare_rows(
        old, sidecar, args.metadata_mode, source_indices
    )
    predictions = []
    for row in candidates:
        predictions.append({
            "predictions": row["predictions"],
            "prediction_identities": [
                target_identity(value) if full_inchikey(value) else None
                for value in row["predictions"]
            ],
        })
    stage_a_hashes = {
        name: sha256(ROOT / DEFAULT_CHECKPOINTS[name])
        for name in ("energy", "forces", "energy_forces", "Hi", "Hij", "dedipole", "depolar")
    }
    cache_dir = args.harmonic_cache_dir or (args.output_dir / "harmonic_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = cache_dir / "stage_a_manifest.json"
    if cache_manifest.exists():
        if json.loads(cache_manifest.read_text()) != stage_a_hashes:
            raise ValueError("Shared harmonic cache uses different Stage-A checkpoints")
    elif list(cache_dir.glob("*.npz")):
        raise ValueError("Unversioned harmonic cache is not safe to reuse")
    else:
        cache_manifest.write_text(json.dumps(stage_a_hashes, indent=2))
    manifest = {
        "scope": "EXPLORATORY ONLY: legacy SDBS test overlaps HARMONY training",
        "legacy_test_sha256": sha256(test_file),
        "candidate_file_sha256": sha256(candidate_file),
        "metadata_sidecar_sha256": sha256(sidecar_file),
        "metadata_mode": args.metadata_mode,
        "harmonet_sha256": sha256(args.harmonet_ckpt),
        "stage_a_checkpoint_sha256": stage_a_hashes,
        "harmonic_cache_dir": str(cache_dir.resolve()),
        "limit": args.limit,
        "candidate_full_cohort": candidate_manifest["full_cohort"],
        "score": f"mean IR/Raman cosine, HARMONY SG({args.sg_window},{args.sg_order}), original SDBS spectra",
        "force_policy": "strict direct force; gradient force only after a recorded direct failure",
        "metadata_status_counts": status_counts,
    }
    output_manifest = args.output_dir / "manifest.json"
    if output_manifest.exists():
        current = json.loads(output_manifest.read_text())
        if current != manifest:
            raise ValueError("Output cache provenance differs; choose another directory")
    else:
        if args.output_dir.exists() and any(
            path != cache_dir for path in args.output_dir.iterdir()
        ):
            raise FileExistsError(
                f"Nonempty unversioned output directory: {args.output_dir}"
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_manifest.write_text(json.dumps(manifest, indent=2))
    started = time.perf_counter()
    forward = HarmonyForward(
        device, cache_dir, args.harmonet_ckpt, gradient_fallback=True
    )
    from utils.spectral_postprocessing import validate_sg
    validate_sg(args.sg_window, args.sg_order)
    forward.sg_window, forward.sg_order = args.sg_window, args.sg_order
    scores, extra = score_harmony(forward, rows, predictions, args.output_dir)
    details, summary = summarize(old, candidates, scores)
    legacy_top1 = (
        candidate_manifest.get("legacy_metrics", {})
        .get("Re-ranking", {})
        .get("top-1")
    )
    complete_comparison = (
        summary["complete_record_fraction"] == 1.0
        and args.limit is None
        and candidate_manifest["full_cohort"]
    )
    summary.update({
        "metadata_mode": args.metadata_mode,
        "exploratory_training_overlap": True,
        "elapsed_seconds": time.perf_counter() - started,
        "failures": extra["failures"],
        "full_cohort": args.limit is None and candidate_manifest["full_cohort"],
        "candidate_pool_type": candidate_manifest.get("pool_type", "single_generator"),
        "base_policy": (
            "first candidate of round-robin merged pool"
            if candidate_manifest.get("pool_type") else
            "first formula-filtered beam candidate"
        ),
        "legacy_matching_top1": legacy_top1,
        "harmony_minus_legacy_matching_top1": (
            summary["all_with_missing_score_fallback"]["harmony_reranked_top1"]
            - legacy_top1 if complete_comparison and legacy_top1 is not None
            else None
        ),
        "comparison_status": (
            "complete, identical candidate cohort" if complete_comparison
            and legacy_top1 is not None else
            "merged pool: native matching not evaluated on this pool"
            if complete_comparison and legacy_top1 is None else
            "smoke run or incomplete HARMONY coverage; aggregate delta withheld"
        ),
        "force_source_counts": extra["force_source_counts"],
    })
    (args.output_dir / "per_record.jsonl").write_text(
        "\n".join(json.dumps(item) for item in details) + "\n"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--legacy-repo", type=Path, default=DEFAULT_LEGACY)
    export_parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    export_parser.add_argument("--matcher", default=DEFAULT_MATCHER)
    export_parser.add_argument(
        "--generator-model", default=DEFAULT_GENERATOR_MODEL,
        choices=("vib2mol_matching_shared", "vib2mol_matching_shared_mask"),
    )
    export_parser.add_argument(
        "--matcher-model", default=DEFAULT_MATCHER_MODEL,
        choices=("vib2mol_matching_shared", "vib2mol_matching_shared_mask"),
    )
    export_parser.add_argument("--beam-size", type=int, default=10)
    export_parser.add_argument("--batch-size", type=int, default=128)
    export_parser.add_argument("--split", choices=("eval", "test"), default="test")
    export_parser.add_argument("--temperature", type=float, default=3.5)
    export_parser.add_argument(
        "--input-modality", choices=("both", "ir", "raman"), default="both",
        help="Mask one channel in a dual-channel model, or use a single-channel checkpoint",
    )
    export_parser.add_argument("--topk", type=int, default=5)
    export_parser.add_argument("--skip-matching", action="store_true")
    export_parser.add_argument("--limit", type=int, help="Smoke test only")
    export_parser.add_argument("--device", default="cuda:0")
    export_parser.add_argument("--output-dir", type=Path, required=True)
    merge_parser = subparsers.add_parser("merge")
    merge_parser.add_argument(
        "--candidates-dir", type=Path, nargs=2, required=True,
        metavar=("FIRST", "SECOND"),
    )
    merge_parser.add_argument(
        "--max-candidates", type=int,
        help="Optional per-record cap after round-robin identity deduplication",
    )
    merge_parser.add_argument("--output-dir", type=Path, required=True)
    matching_parser = subparsers.add_parser("matching-rerank")
    matching_parser.add_argument(
        "--legacy-repo", type=Path, default=DEFAULT_LEGACY
    )
    matching_parser.add_argument("--candidates-dir", type=Path, required=True)
    matching_parser.add_argument("--matcher", default=DEFAULT_MATCHER)
    matching_parser.add_argument(
        "--matcher-model", default=DEFAULT_MATCHER_MODEL,
        choices=("vib2mol_matching_shared", "vib2mol_matching_shared_mask"),
    )
    matching_parser.add_argument("--harmony-summary", type=Path)
    matching_parser.add_argument("--device", default="cuda:0")
    matching_parser.add_argument("--limit", type=int, help="Smoke test only")
    matching_parser.add_argument("--output-dir", type=Path, required=True)
    rerank_parser = subparsers.add_parser("rerank")
    rerank_parser.add_argument("--sg-window", type=int, default=14, help="0 disables; 7 reproduces historical runs")
    rerank_parser.add_argument("--sg-order", type=int, default=3)
    rerank_parser.add_argument("--legacy-repo", type=Path, default=DEFAULT_LEGACY)
    rerank_parser.add_argument("--candidates-dir", type=Path, required=True)
    rerank_parser.add_argument(
        "--metadata-dir", type=Path,
        default=ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2",
    )
    rerank_parser.add_argument(
        "--metadata-mode",
        choices=("unknown", "provenance", "source_unique", "mapped"),
        default="provenance",
    )
    rerank_parser.add_argument(
        "--harmonet-ckpt", type=Path, default=DEFAULT_LEGACY_HARMONET
    )
    rerank_parser.add_argument("--harmonic-cache-dir", type=Path)
    rerank_parser.add_argument("--device", default="cuda:0")
    rerank_parser.add_argument("--limit", type=int)
    rerank_parser.add_argument("--acknowledge-training-overlap", action="store_true")
    rerank_parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.stage == "export":
        if args.beam_size < 1 or args.topk < 1 or args.topk > args.beam_size:
            raise ValueError("Require 1 <= topk <= beam_size")
        if not np.isfinite(args.temperature) or args.temperature <= 0:
            raise ValueError("--temperature must be finite and positive")
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        export(args)
    elif args.stage == "merge":
        if args.max_candidates is not None and args.max_candidates < 1:
            raise ValueError("--max-candidates must be positive")
        merge(args)
    elif args.stage == "matching-rerank":
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        matching_rerank(args)
    else:
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        rerank(args)


if __name__ == "__main__":
    main()
