"""Evaluator-only comparison of frozen Codex answers and SDBS forward reranking.

The first valid SMILES printed in each final answer is treated as Codex's
top-ranked structure. Reference-aware E/Z is primary; strict full InChIKey
remains a secondary audit. Do not mount this script into an agent task.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation.structure_identity import IDENTITY_POLICY, IDENTITY_DESCRIPTION, identity_scores

RESULTS = ROOT / "results"
FENCED_SMILES = re.compile(r"`{3}(?:smiles|text)?\s*\n([^\n]+)", re.IGNORECASE)
INLINE_SMILES = re.compile(r"(?<!`)`(?!`)([^`\n]+)`(?!`)")


def read_json(path):
    return json.loads(path.read_text())


def first_smiles(response):
    """Choose the earliest valid SMILES, regardless of code-fence style."""
    candidates = [(match.start(), match.group(1).strip())
                  for pattern in (FENCED_SMILES, INLINE_SMILES)
                  for match in pattern.finditer(response)]
    for _, value in sorted(candidates):
        if any(character.isspace() for character in value):
            continue
        molecule = Chem.MolFromSmiles(value)
        if molecule is not None:
            return value, molecule
    return None, None


def score_cohort(name, benchmark_dir, run_dir, pipeline, candidates, *,
                 allow_subset=False, allow_superset=False):
    """Score one benchmark, optionally within a larger frozen merged run."""
    answers = read_json(benchmark_dir / "evaluator_only" / "answers.json")
    selection = read_json(run_dir / "selection.json")
    status = read_json(run_dir / "status.json")
    selected = {row["task_id"] for row in selection["tasks"]}
    requested = {answer["tasks"][0] for answer in answers}
    if ((selected != requested
         and not (allow_subset and selected <= requested)
         and not (allow_superset and requested <= selected))
            or set(status) != selected):
        raise ValueError(f"{name}: question, selection, and status sets differ")

    rows = []
    for answer in answers:
        task = answer["tasks"][0]
        if task not in selected:
            continue
        if len(answer["tasks"]) != 1 or status[task]["status"] != "completed":
            raise ValueError(f"{name}: task {task} is incomplete or ambiguous")
        source_index = answer["source_index"]
        filename = str(answer["filename"])
        reference = pipeline[filename]
        candidate = candidates[filename]
        if (reference["index"] != candidate["index"]
                or candidate["source_index"] != source_index
                or candidate["target_inchikey"] != answer["inchikey"]
                or candidate["formula"] != answer["formula"]):
            raise ValueError(f"{name}: pipeline source mismatch for {filename}")
        response_path = run_dir / task / "response.txt"
        smiles, molecule = first_smiles(response_path.read_text())
        key = Chem.MolToInchiKey(molecule) if molecule is not None else None
        formula = rdMolDescriptors.CalcMolFormula(molecule) if molecule is not None else None
        target_key = answer["inchikey"]
        strict, reference_correct, connectivity = identity_scores(smiles, answer["smiles"])
        rank = reference["selected_original_rank"]
        selected_smiles = candidate["predictions"][rank - 1] if rank is not None else None
        pipeline_strict, pipeline_correct, _ = identity_scores(selected_smiles, answer["smiles"])
        if strict != (key == target_key) or pipeline_strict != reference["harmony_correct"]:
            raise ValueError(f"{name}: strict identity audit differs for {filename}")
        rows.append({
            "cohort": name,
            "source_index": source_index,
            "filename": answer["filename"],
            "task_id": task,
            "target_smiles": answer["smiles"],
            "target_inchikey": target_key,
            "formula": answer["formula"],
            "formal_charge": answer.get("formal_charge", 0),
            "codex_first_smiles": smiles,
            "codex_first_inchikey": key,
            "codex_first_formula": formula,
            "codex_formula_match": formula == answer["formula"],
            "codex_full_correct": strict,
            "codex_reference_correct": reference_correct,
            "codex_connectivity_correct": connectivity,
            "pipeline_full_correct": reference["harmony_correct"],
            "pipeline_selected_smiles": selected_smiles,
            "pipeline_reference_correct": pipeline_correct,
            "pipeline_candidate_hit": reference["oracle_at_k"],
            "pipeline_reference_candidate_hit": any(
                identity_scores(smi, answer["smiles"])[1] for smi in candidate["predictions"]),
            "pipeline_complete_coverage": reference["complete_coverage"],
            "codex_response": str(response_path.relative_to(ROOT)),
        })
    return rows


def exact_discordance_pvalue(pipeline_only, codex_only):
    """Two-sided exact McNemar/binomial p-value for paired binary outcomes."""
    count = pipeline_only + codex_only
    if not count:
        return 1.0
    tail = sum(math.comb(count, k) for k in range(min(pipeline_only, codex_only) + 1))
    return min(1.0, 2.0 * tail / 2**count)


def summarize(rows):
    count = len(rows)
    codex = sum(row["codex_full_correct"] for row in rows)
    pipeline = sum(row["pipeline_full_correct"] for row in rows)
    both = sum(row["codex_full_correct"] and row["pipeline_full_correct"] for row in rows)
    pipeline_only = sum(row["pipeline_full_correct"] and not row["codex_full_correct"] for row in rows)
    codex_only = sum(row["codex_full_correct"] and not row["pipeline_full_correct"] for row in rows)
    strict_metrics = {
        "records": count,
        "codex_full_inchikey_top1": codex,
        "codex_accuracy": codex / count,
        "pipeline_full_inchikey_top1": pipeline,
        "pipeline_accuracy": pipeline / count,
        "pipeline_minus_codex_percentage_points": 100 * (pipeline - codex) / count,
        "both_correct": both,
        "pipeline_only_correct": pipeline_only,
        "codex_only_correct": codex_only,
        "both_wrong": count - both - pipeline_only - codex_only,
        "exact_paired_pvalue": exact_discordance_pvalue(pipeline_only, codex_only),
        "codex_connectivity_top1": sum(row["codex_connectivity_correct"] for row in rows),
        "codex_formula_matches": sum(row["codex_formula_match"] for row in rows),
        "pipeline_candidate_hits": sum(row["pipeline_candidate_hit"] for row in rows),
    }
    return {"records": count, "identity_policy": IDENTITY_POLICY,
            "reference_aware": summarize_reference(rows),
            "strict": strict_metrics}


def summarize_reference(rows):
    """Primary comparison; strict legacy fields remain unchanged above."""
    count = len(rows)
    codex = sum(row["codex_reference_correct"] for row in rows)
    pipeline = sum(row["pipeline_reference_correct"] for row in rows)
    codex_only = sum(row["codex_reference_correct"] and not row["pipeline_reference_correct"]
                     for row in rows)
    pipeline_only = sum(row["pipeline_reference_correct"] and not row["codex_reference_correct"]
                        for row in rows)
    return {
        "records": count,
        "codex_correct": codex,
        "codex_accuracy": codex / count,
        "pipeline_correct": pipeline,
        "pipeline_accuracy": pipeline / count,
        "codex_only_correct": codex_only,
        "pipeline_only_correct": pipeline_only,
        "both_correct": codex - codex_only,
        "both_wrong": count - codex - pipeline_only,
        "exact_paired_pvalue": exact_discordance_pvalue(codex_only, pipeline_only),
        "pipeline_candidate_hits": sum(row["pipeline_reference_candidate_hit"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-benchmark", type=Path,
                        default=RESULTS / "harmony_agent_sdbs_inverse264_en_v1")
    parser.add_argument("--main-run", type=Path,
                        default=RESULTS / "codex_sdbs_inverse_en_full264_no_mcp_v1_w4")
    parser.add_argument("--supplement-benchmark", type=Path,
                        default=RESULTS / "harmony_agent_sdbs_inverse18_supplement_en_v1")
    parser.add_argument("--supplement-run", type=Path,
                        default=RESULTS / "codex_sdbs_inverse18_no_mcp_v4")
    parser.add_argument("--pipeline-per-record", type=Path,
                        default=RESULTS / "vib2mol_legacy_sdbs" /
                        "clean_joint_epoch22_shared999_mask999_b10_t35_k5" / "per_record.jsonl")
    parser.add_argument("--pipeline-candidates", type=Path,
                        default=RESULTS / "vib2mol_legacy_sdbs" /
                        "merged_shared999_mask999_b10_t35_k5" / "candidates.jsonl")
    parser.add_argument("--output-dir", type=Path,
                        default=RESULTS / "codex_sdbs_inverse282_reference_ez_v1")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    pipeline = {str(row["filename"]): row for row in
                map(json.loads, args.pipeline_per_record.open())}
    candidates = {str(row["filename"]): row for row in
                  map(json.loads, args.pipeline_candidates.open())}
    if len(pipeline) != len(candidates):
        raise ValueError("Pipeline and candidate files have different sizes")
    main_rows = score_cohort("main264", args.main_benchmark, args.main_run,
                             pipeline, candidates)
    supplement_rows = score_cohort("supplement18", args.supplement_benchmark,
                                   args.supplement_run, pipeline, candidates)
    rows = sorted(main_rows + supplement_rows, key=lambda row: row["source_index"])
    if (len(rows) != len(pipeline)
            or {str(row["filename"]) for row in rows} != set(pipeline)
            or len({row["source_index"] for row in rows}) != len(rows)):
        raise ValueError("Merged questions do not cover the full pipeline cohort exactly once")
    summary = {
        "identity_policy": IDENTITY_POLICY,
        "identity_description": IDENTITY_DESCRIPTION,
        "primary_metrics": "reference_aware; strict legacy metrics retained separately",
        "protocol": "Frozen English Codex runs; first valid final-answer SMILES; identical original SDBS indices",
        "main264": summarize(main_rows),
        "supplement18": summarize(supplement_rows),
        "all282": summarize(rows),
        "sources": {
            "main_benchmark": str(args.main_benchmark),
            "main_run": str(args.main_run),
            "supplement_benchmark": str(args.supplement_benchmark),
            "supplement_run": str(args.supplement_run),
            "pipeline_per_record": str(args.pipeline_per_record),
            "pipeline_candidates": str(args.pipeline_candidates),
        },
        "caveats": [
            "The supplement contains 17 charged records and one duplicate-connectivity record; it is not representative of the main cohort.",
            "The exact paired p-value describes this fixed cohort; it does not correct for benchmark selection or training overlap.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_record.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
