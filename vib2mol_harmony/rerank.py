"""Rerank fixed Vib2Mol beams with matching or forward spectral agreement.

The candidate pool is read from an existing generation evaluation. No test
identity, target SMILES, or formula-derived candidate filtering enters a score.
The true identity is used only after ranking to calculate evaluation metrics.

Forward scorers are deliberately separate: SpecGNN uses a topology-only
experimental-spectrum predictor, whereas HARMONY runs its full 3D/Stage-A/
Stage-B workflow with each query's modality-specific experimental metadata.

This module contains shared scorers only. The former local-model CLI is
archived; use legacy_clean_rerank or legacy_specgnn_rerank for current runs.
"""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, rdBase
from torch_geometric.data import Batch, Data

from .utils import ROOT, target_identity
from utils.spectral_postprocessing import smooth_prediction, DEFAULT_SG_WINDOW, DEFAULT_SG_ORDER


def canonical_candidate(smiles):
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def cosine(first, second):
    a = np.maximum(np.asarray(first, dtype=np.float64), 0)
    b = np.maximum(np.asarray(second, dtype=np.float64), 0)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else None


def spectral_scores(predicted, observed, availability):
    """Equal-weight mean over measured modalities; never cross IR with Raman."""
    values = {}
    for index, name in enumerate(("raman", "ir")):
        if availability[index]:
            values[name] = cosine(predicted[name], observed[index])
    finite = [value for value in values.values() if value is not None]
    values["combined"] = (
        float(np.mean(finite)) if len(finite) == sum(availability) else None
    )
    return values


def smooth_normalize(spectrum, window=7, order=3):
    """Keep SpecGNN's historical default; HarmonyForward passes its own rule."""
    filtered = smooth_prediction(np.asarray(spectrum, dtype=np.float32), window, order)
    filtered = np.maximum(filtered, 0)
    return filtered / max(float(filtered.max()), 1e-12)


def ordered_positions(scores):
    """Missing scores go last; preserve original beam rank when scores tie."""
    return sorted(
        range(len(scores)),
        key=lambda index: (
            scores[index] is None or not math.isfinite(scores[index]),
            (
                -scores[index]
                if scores[index] is not None and math.isfinite(scores[index])
                else 0
            ),
            index,
        ),
    )


def candidate_entries(predictions):
    """Deduplicate equivalent SMILES for forward inference, not beam slots."""
    entries = []
    for row_index, row in enumerate(predictions):
        for position, (smiles, identity) in enumerate(
            zip(row["predictions"], row["prediction_identities"])
        ):
            canonical = canonical_candidate(smiles)
            if canonical is not None:
                try:
                    derived_identity = target_identity(canonical)
                except ValueError:
                    canonical = None
                else:
                    if derived_identity != identity:
                        raise ValueError(
                            "Saved candidate identity conflicts with RDKit"
                        )
            entries.append((row_index, position, smiles, canonical))
    return entries


@torch.inference_mode()
def score_specgnn(checkpoint, rows, predictions, batch_size, device):
    """Predict experimental spectra from each unique candidate graph."""
    from regression_eval import load_model
    from utils.functions import smile2graph

    model = load_model(checkpoint, device)
    if getattr(model, "_evaluation_label", "") != "SpecGNN Original":
        raise ValueError(
            "Forward baseline must be the topology-only SpecGNN checkpoint"
        )
    entries = candidate_entries(predictions)
    unique = sorted(
        {canonical for _, _, _, canonical in entries if canonical is not None}
    )
    graphs = {}
    for canonical in unique:
        try:
            node, edge_index, edge = smile2graph(canonical)
            graphs[canonical] = Data(x=node, edge_index=edge_index, edge_attr=edge)
        except (ValueError, RuntimeError, IndexError, TypeError):
            continue
    spectra = defaultdict(dict)
    # Dataset channels are [Raman, IR], whereas SpecGNN modality IDs are
    # 0=IR and 1=Raman. Only run heads needed by this cohort.
    names = tuple(
        (modality, name) for modality, name, channel in (
            (0, "ir", 1), (1, "raman", 0)
        ) if any(row["modality_available"][channel] for row in rows)
    )
    for modality, name in names:
        keys = list(graphs)
        for start in range(0, len(keys), batch_size):
            chunk = keys[start : start + batch_size]
            samples = [graphs[key].clone() for key in chunk]
            for sample in samples:
                sample.modality = torch.tensor(modality, dtype=torch.long)
            batch = Batch.from_data_list(samples).to(device)
            result = model(batch, return_loss=False)["hidden_states"]
            for key, value in zip(chunk, result.cpu().numpy()):
                spectra[key][name] = smooth_normalize(value)
    scores = [[None] * len(row["predictions"]) for row in predictions]
    components = [[None] * len(row["predictions"]) for row in predictions]
    for row_index, position, _smiles, canonical in entries:
        if canonical is None or any(
            row_name not in spectra[canonical]
            for index, row_name in ((0, "raman"), (1, "ir"))
            if rows[row_index]["modality_available"][index]
        ):
            continue
        value = spectral_scores(
            spectra[canonical],
            rows[row_index]["spectrum"],
            rows[row_index]["modality_available"],
        )
        scores[row_index][position] = value["combined"]
        components[row_index][position] = value
    return scores, {"components": components, "unique_graphs": len(graphs)}


class HarmonyForward:
    """Persistent production Stage-A models plus a metadata-aware Stage-B model."""
    sg_window = DEFAULT_SG_WINDOW
    sg_order = DEFAULT_SG_ORDER

    def __init__(self, device, cache_dir, harmonet_checkpoint,
                 gradient_fallback=False):
        from regression_eval import load_model
        from scripts.conformers.batched_fire import BatchedFIREOptimizer
        from scripts.conformers.generate import SpectrumPredictor
        from scripts.harmospec.build_full_ml_dataset import (
            conformer_args,
            make_batch_evaluator,
            make_relaxation_calculator,
        )
        from scripts.harmospec.build_legacy_sdbs_harmonet import stage_a_args
        from utils.metadata import MetadataCollater

        self.args = stage_a_args(str(device), "direct")
        for value in (
            self.args.energy_ckpt,
            self.args.force_ckpt,
            self.args.Hi_ckpt,
            self.args.Hij_ckpt,
            self.args.dd_ckpt,
            self.args.dp_ckpt,
            harmonet_checkpoint,
        ):
            if not Path(value).is_file():
                raise FileNotFoundError(value)
        self.worker_args = conformer_args(self.args)
        calculator = make_relaxation_calculator(self.args, device)
        evaluator = make_batch_evaluator(calculator, self.args, device)
        self.optimizer = BatchedFIREOptimizer(
            evaluator=evaluator,
            device=device,
            fmax=self.args.fmax,
            max_steps=self.args.batched_fire_steps,
        )
        self.calculator = calculator
        self.predictor = SpectrumPredictor(self.worker_args, device)
        self.model = load_model(harmonet_checkpoint, device).eval()
        self.collator = MetadataCollater(ROOT / "datasets/harmospec-v3")
        self.device = device
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.failed_theory = {}
        self.force_sources = {}
        self.direct_failures = {}
        self.gradient_fallback = gradient_fallback
        self.gradient_route = None

    def _gradient_route(self):
        """Load the conservative-force model only after direct optimization fails."""
        if self.gradient_route is None:
            from scripts.conformers.batched_fire import BatchedFIREOptimizer
            from scripts.harmospec.build_full_ml_dataset import (
                conformer_args, make_batch_evaluator,
                make_relaxation_calculator,
            )
            from scripts.harmospec.build_legacy_sdbs_harmonet import stage_a_args

            args = stage_a_args(str(self.device), "gradient")
            calculator = make_relaxation_calculator(args, self.device)
            evaluator = make_batch_evaluator(calculator, args, self.device)
            optimizer = BatchedFIREOptimizer(
                evaluator=evaluator, device=self.device,
                fmax=args.fmax, max_steps=args.batched_fire_steps,
            )
            self.gradient_route = (args, conformer_args(args), optimizer, calculator)
        return self.gradient_route

    def harmonic(self, canonical):
        from scripts.harmospec.build_full_ml_dataset import (
            normalize_spectrum,
            optimize_single_molecule_strict,
        )

        key = hashlib.sha256(canonical.encode()).hexdigest()[:24]
        if canonical in self.failed_theory:
            raise RuntimeError(self.failed_theory[canonical])
        cache = self.cache_dir / f"{key}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if str(saved["canonical"].item()) != canonical:
                    raise ValueError(f"HARMONY cache collision: {cache}")
                self.force_sources[canonical] = str(saved["force_source"].item())
                return {name: saved[name] for name in ("ir", "raman")}
        try:
            try:
                prepared, optimized, _trace = optimize_single_molecule_strict(
                    canonical, self.worker_args, self.optimizer,
                    self.calculator, self.args,
                )
                force_source = "direct"
            except Exception as direct_error:
                if not self.gradient_fallback:
                    raise
                self.direct_failures[canonical] = (
                    f"{type(direct_error).__name__}: {direct_error}"
                )
                gradient_args, worker_args, optimizer, calculator = (
                    self._gradient_route()
                )
                prepared, optimized, _trace = optimize_single_molecule_strict(
                    canonical, worker_args, optimizer, calculator, gradient_args,
                )
                force_source = "gradient_fallback"
            predicted = self.predictor(prepared["numbers"], optimized.positions)
        except Exception as error:
            self.failed_theory[canonical] = f"{type(error).__name__}: {error}"
            raise
        result = {
            "ir": normalize_spectrum(predicted["ir_spectrum"]),
            "raman": normalize_spectrum(predicted["raman_spectrum"]),
        }
        self.force_sources[canonical] = force_source
        if cache.exists():
            raise RuntimeError(f"Concurrent HARMONY cache writer: {cache}")
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary, canonical=canonical, force_source=force_source, **result
        )
        temporary.replace(cache)
        return result

    def experimental(self, canonical, theory, metadata, available=None):
        from scripts.harmospec.predict_smiles import graph_sample

        output = {}
        with torch.inference_mode():
            for modality, name in ((0, "ir"), (1, "raman")):
                availability_index = 1 if name == "ir" else 0
                if available is not None and not available[availability_index]:
                    continue
                condition = dict(metadata.get(name) or {})
                sample = graph_sample(
                    canonical, theory, modality, condition, self.collator
                )
                # Preserve the actual measurement's availability/inference
                # masks instead of reconstructing them from guessed values.
                sample.metadata_record = condition
                batch = self.collator([sample]).to(self.device)
                predicted = self.model(batch, return_loss=False)["hidden_states"]
                output[name] = smooth_normalize(predicted[0].cpu().numpy(), self.sg_window, self.sg_order)
        return output


def score_harmony(forward, rows, predictions, output_dir,
                  skip_singletons=False):
    """Resume from per-record scores; theory cache is shared across records."""
    entries = candidate_entries(predictions)
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry[0]].append(entry)
    record_dir = output_dir / "harmony_record_cache"
    record_dir.mkdir(parents=True, exist_ok=True)
    sg_protocol = [forward.sg_window, forward.sg_order]
    scores = []
    components = []
    failures = []
    force_sources = {}
    for row_index, row in enumerate(rows):
        path = record_dir / f"{row_index:04d}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get("sg_protocol", [7, 3]) != sg_protocol:
                raise ValueError(f"SG settings changed; use a new output directory: {path}")
            if saved["candidate_smiles"] != predictions[row_index]["predictions"]:
                raise ValueError(f"Stale per-record HARMONY cache: {path}")
        else:
            values = [None] * len(predictions[row_index]["predictions"])
            parts = [None] * len(values)
            sources = [None] * len(values)
            direct_failures = [None] * len(values)
            errors = []
            memo = {}
            entries_to_score = (
                [] if skip_singletons and len(values) <= 1
                else grouped[row_index]
            )
            for _, position, _smiles, canonical in entries_to_score:
                if canonical is None:
                    errors.append({"rank": position + 1, "error": "Invalid SMILES"})
                    continue
                try:
                    if canonical not in memo:
                        theory = forward.harmonic(canonical)
                        spectrum = forward.experimental(
                            canonical, theory, row["metadata"],
                            row["modality_available"],
                        )
                        memo[canonical] = spectral_scores(
                            spectrum, row["spectrum"], row["modality_available"]
                        )
                    parts[position] = memo[canonical]
                    values[position] = parts[position]["combined"]
                    sources[position] = forward.force_sources[canonical]
                    direct_failures[position] = forward.direct_failures.get(canonical)
                except Exception as error:
                    errors.append(
                        {
                            "rank": position + 1,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
            saved = {
                "sg_protocol": sg_protocol,
                "candidate_smiles": predictions[row_index]["predictions"],
                "scores": values,
                "components": parts,
                "force_sources": sources,
                "direct_failures": direct_failures,
                "failures": errors,
            }
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(saved))
            temporary.replace(path)
            print(f"HARMONY {row_index + 1}/{len(rows)}", flush=True)
        scores.append(saved["scores"])
        components.append(saved["components"])
        failures.extend(
            {"record_index": row_index, **item} for item in saved["failures"]
        )
        for (_, position, _smiles, canonical) in grouped[row_index]:
            if canonical is None:
                continue
            source = saved.get("force_sources", [None] * len(saved["scores"]))[position]
            if source is not None:
                previous = force_sources.setdefault(canonical, source)
                if previous != source:
                    raise ValueError(f"Conflicting force route for {canonical}")
    counts = {
        name: sum(value == name for value in force_sources.values())
        for name in ("direct", "gradient_fallback")
    }
    return scores, {
        "components": components, "failures": failures,
        "force_source_counts": counts,
    }


def summarize(predictions, scores, selected_indices, bootstrap=2000):
    """Report complete-coverage accuracy separately from fallback accuracy."""
    if len(scores) != len(predictions):
        raise ValueError("Score/cohort count differs")
    details = []
    for source_index, row, values in zip(selected_indices, predictions, scores):
        if len(values) != len(row["predictions"]):
            raise ValueError(f"Score/candidate count differs at {source_index}")
        rank = ordered_positions(values)
        identities = row["prediction_identities"]
        details.append(
            {
                "source_index": source_index,
                "identity": row["identity"],
                "base_correct": bool(identities and identities[0] == row["identity"]),
                "reranked_correct": bool(
                    identities and identities[rank[0]] == row["identity"]
                ),
                "oracle_at_k": row["identity"] in identities,
                "complete_coverage": all(value is not None for value in values),
                "selected_original_rank": rank[0] + 1,
                "order": [position + 1 for position in rank],
                "scores": values,
            }
        )
    complete = [row for row in details if row["complete_coverage"]]

    def rates(cohort):
        if not cohort:
            return None
        return {
            "records": len(cohort),
            "base_top1": float(np.mean([row["base_correct"] for row in cohort])),
            "reranked_top1": float(
                np.mean([row["reranked_correct"] for row in cohort])
            ),
            "oracle_at_k": float(np.mean([row["oracle_at_k"] for row in cohort])),
        }

    def paired(cohort):
        if not cohort:
            return None
        groups = defaultdict(list)
        for index, row in enumerate(cohort):
            groups[row["identity"]].append(index)
        group_indices = list(groups.values())
        delta = np.asarray(
            [int(row["reranked_correct"]) - int(row["base_correct"]) for row in cohort],
            dtype=float,
        )
        rng = np.random.default_rng(624)
        draws = np.empty(bootstrap)
        for iteration in range(bootstrap):
            selected = rng.integers(0, len(group_indices), len(group_indices))
            resampled = np.concatenate([group_indices[index] for index in selected])
            draws[iteration] = delta[resampled].mean()
        return {
            "gain_top1": float(delta.mean()),
            "molecule_cluster_bootstrap_gain_ci95": [
                float(value) for value in np.quantile(draws, [0.025, 0.975])
            ],
            "molecules": len(groups),
        }

    return details, {
        "all_with_missing_score_fallback": rates(details),
        "complete_candidate_coverage_only": rates(complete),
        "complete_record_fraction": len(complete) / len(details),
        "all_paired": paired(details),
        "complete_paired": paired(complete),
        "base_only_correct": int(
            sum(row["base_correct"] and not row["reranked_correct"] for row in details)
        ),
        "rerank_only_correct": int(
            sum(row["reranked_correct"] and not row["base_correct"] for row in details)
        ),
        "missing_score_policy": (
            "Unscored candidates retain original relative beam order after scored "
            "candidates; primary comparison uses complete coverage only."
        ),
    }


def compare_forward_methods(specgnn_rows, harmony_rows, bootstrap=2000):
    """Compare both forward rankers on identical, fully scored candidates."""
    if len(specgnn_rows) != len(harmony_rows):
        raise ValueError("Forward method cohort sizes differ")
    common = []
    for specgnn, harmony in zip(specgnn_rows, harmony_rows):
        if (
            specgnn["source_index"] != harmony["source_index"]
            or specgnn["identity"] != harmony["identity"]
        ):
            raise ValueError("Forward methods use different records")
        if specgnn["complete_coverage"] and harmony["complete_coverage"]:
            common.append((specgnn, harmony))
    if not common:
        return {"common_complete_records": 0, "comparison": None}
    base = np.asarray([int(left["base_correct"]) for left, _ in common])
    spec = np.asarray([int(left["reranked_correct"]) for left, _ in common])
    harmony = np.asarray([int(right["reranked_correct"]) for _, right in common])
    groups = defaultdict(list)
    for index, (left, _) in enumerate(common):
        groups[left["identity"]].append(index)
    group_indices = list(groups.values())
    rng = np.random.default_rng(624)
    delta = harmony - spec
    draws = np.empty(bootstrap)
    for iteration in range(bootstrap):
        chosen = rng.integers(0, len(group_indices), len(group_indices))
        sampled = np.concatenate([group_indices[index] for index in chosen])
        draws[iteration] = delta[sampled].mean()
    return {
        "common_complete_records": len(common),
        "common_molecules": len(groups),
        "base_top1": float(base.mean()),
        "specgnn_top1": float(spec.mean()),
        "harmony_top1": float(harmony.mean()),
        "harmony_minus_specgnn": float(delta.mean()),
        "harmony_minus_specgnn_cluster_ci95": [
            float(value) for value in np.quantile(draws, [0.025, 0.975])
        ],
        "harmony_only_correct": int(((harmony == 1) & (spec == 0)).sum()),
        "specgnn_only_correct": int(((harmony == 0) & (spec == 1)).sum()),
    }


if __name__ == "__main__":
    raise SystemExit(
        "Shared forward scorers only. Use python -m "
        "vib2mol_harmony.legacy_clean_rerank --help or "
        "vib2mol_harmony.legacy_specgnn_rerank --help. "
        "The retired local-model CLI is preserved in "
        "archive/vib2mol_harmony_20261003/vib2mol_harmony/rerank.py."
    )
