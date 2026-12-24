"""Rescore frozen SDBS systems without rerunning generation or inference.

Outputs are evaluator-only. Original rankings, responses, summaries and agent
backend fingerprints are never modified. Primary: reference-aware E/Z;
secondary: exact full standard InChIKey and connectivity-only comparison.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from rdkit import RDLogger

from .evaluate_codex_sdbs_inverse import RESULTS, read_json, score_cohort, exact_discordance_pvalue
from .structure_identity import IDENTITY_POLICY, IDENTITY_DESCRIPTION, identity_scores


OLD_POOL = RESULTS / "vib2mol_legacy_sdbs/merged_shared999_mask999_b10_t35_k5/candidates.jsonl"
OLD_DETAIL = RESULTS / "vib2mol_legacy_sdbs/clean_joint_epoch22_shared999_mask999_b10_t35_k5/per_record.jsonl"
NEW_ROOT = RESULTS / "vib2mol_legacy_sdbs/pseudo590_999_both_b10_t35_k5_v1"
SINGLE_ROOT = RESULTS / "vib2mol_legacy_sdbs/pseudo590_both_b10_t35_k5_v1"
SMOKE = RESULTS / "codex_sdbs_inverse_en_smoke10_pseudo590_999_sg7_v1"
COHORTS = (
    ("main264", "harmony_agent_sdbs_inverse264_en_v1",
     "codex_sdbs_inverse_en_full264_no_mcp_v1_w4",
     "codex_sdbs_inverse_en_full264_fallback_v4_w2"),
    ("supplement18", "harmony_agent_sdbs_inverse18_supplement_en_v1",
     "codex_sdbs_inverse18_no_mcp_v4", "codex_sdbs_inverse18_mcp_v1"),
)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fixed_rows(name, pool_path, detail_path, correct_field="harmony_correct"):
    pool = {str(row["filename"]): row for row in read_jsonl(pool_path)}
    details = read_jsonl(detail_path)
    if len(details) != 282 or len(pool) != 282 or {str(r["filename"]) for r in details} != set(pool):
        raise ValueError(f"Incomplete or duplicate fixed cohort: {name}")
    output = []
    for detail in details:
        row = pool[str(detail["filename"])]
        if row["index"] != detail["index"]:
            raise ValueError(f"Fixed record order mismatch: {name}")
        rank = detail["selected_original_rank"]
        selected = row["predictions"][rank - 1] if rank is not None else None
        strict, aware, connectivity = identity_scores(selected, row["target_smiles"])
        if strict != detail[correct_field]:
            raise ValueError(f"Historical strict score mismatch: {name}:{row['filename']}")
        output.append({
            "method": name, "source_index": row["source_index"],
            "filename": str(row["filename"]), "prediction": selected,
            "target": row["target_smiles"], "strict": strict,
            "reference_aware": aware, "connectivity": connectivity,
            "strict_pool_hit": detail["oracle_at_k"],
            "reference_pool_hit": any(identity_scores(s, row["target_smiles"])[1]
                                      for s in row["predictions"]),
        })
    return output


def agent_rows(name, rows):
    return [{
        "method": name, "source_index": r["source_index"],
        "filename": str(r["filename"]), "prediction": r["codex_first_smiles"],
        "target": r["target_smiles"], "strict": r["codex_full_correct"],
        "reference_aware": r["codex_reference_correct"],
        "connectivity": r["codex_connectivity_correct"],
    } for r in rows]


def metric(rows):
    count = len(rows)
    result = {"records": count}
    for policy in ("strict", "reference_aware", "connectivity"):
        correct = sum(r[policy] for r in rows)
        result[policy] = {"correct": correct, "top1": correct / count}
    result["newly_accepted"] = sum(r["reference_aware"] and not r["strict"] for r in rows)
    if all("strict_pool_hit" in r for r in rows):
        for policy in ("strict", "reference"):
            result[policy + "_oracle"] = sum(r[policy + "_pool_hit"] for r in rows) / count
    return result


def paired_metrics(first, second):
    """Paired binary outcomes on identical source records; no independence claim."""
    first = {r["source_index"]: r["reference_aware"] for r in first}
    second = {r["source_index"]: r["reference_aware"] for r in second}
    if set(first) != set(second):
        raise ValueError("Paired comparison has different source records")
    gained = sum(first[k] and not second[k] for k in first)
    lost = sum(second[k] and not first[k] for k in first)
    return {"records": len(first), "first_only_correct": gained,
            "second_only_correct": lost,
            "first_minus_second": (gained - lost) / len(first),
            "exact_paired_pvalue": exact_discordance_pvalue(gained, lost)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=RESULTS / "sdbs_systems_reference_ez_v1")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    pipeline = {str(r["filename"]): r for r in read_jsonl(OLD_DETAIL)}
    candidates = {str(r["filename"]): r for r in read_jsonl(OLD_POOL)}
    methods = {"codex_no_mcp": [], "codex_mcp_legacy": []}
    source_files = [OLD_POOL, OLD_DETAIL]
    for name, benchmark, pure, agent in COHORTS:
        for label, run in (("codex_no_mcp", pure), ("codex_mcp_legacy", agent)):
            rows = score_cohort(name, RESULTS / benchmark, RESULTS / run, pipeline, candidates)
            methods[label].extend(agent_rows(label, rows))
            source_files.extend([RESULTS / benchmark / "evaluator_only/answers.json",
                                 RESULTS / run / "selection.json", RESULTS / run / "status.json"])
            source_files.extend(RESULTS / run / r["task_id"] / "response.txt" for r in rows)
    fixed = (
        ("fixed_legacy_ensemble", OLD_POOL, OLD_DETAIL, "harmony_correct"),
        ("fixed_pseudo590_999_ensemble", NEW_ROOT / "candidates_merged/candidates.jsonl",
         NEW_ROOT / "harmony/per_record.jsonl", "harmony_correct"),
        ("fixed_pseudo590_harmony", SINGLE_ROOT / "candidates/candidates.jsonl",
         SINGLE_ROOT / "harmony/per_record.jsonl", "harmony_correct"),
        ("fixed_pseudo590_specgnn", SINGLE_ROOT / "candidates/candidates.jsonl",
         SINGLE_ROOT / "specgnn/per_record.jsonl", "specgnn_correct"),
    )
    for name, pool, detail, field in fixed:
        methods[name] = fixed_rows(name, pool, detail, field)
        source_files.extend((pool, detail))
    full = {name: metric(rows) for name, rows in methods.items()}
    subcohorts = {}
    for name, benchmark, *_ in COHORTS:
        indices = {r["source_index"] for r in read_json(
            RESULTS / benchmark / "evaluator_only/answers.json")}
        subcohorts[name] = {method: metric([r for r in rows if r["source_index"] in indices])
                           for method, rows in methods.items()}
    expected = set(range(282))
    if any(len(rows) != 282 or {r["source_index"] for r in rows} != expected
           for rows in methods.values()):
        raise ValueError("Full system comparison is not paired on all 282 source records")
    smoke_selection = read_json(SMOKE / "selection.json")
    # Public selections intentionally omit target/source indices.
    answers = {task: answer for answer in read_json(
        RESULTS / COHORTS[0][1] / "evaluator_only/answers.json")
        for task in answer["tasks"]}
    smoke_ids = {answers[r["task_id"]]["source_index"] for r in smoke_selection["tasks"]}
    if len(smoke_ids) != 10:
        raise ValueError("Expected a frozen ten-record selection")
    smoke = {name: metric([r for r in rows if r["source_index"] in smoke_ids])
             for name, rows in methods.items()}
    smoke_rows = []
    skipped = []
    for run in sorted(RESULTS.glob("codex_sdbs_inverse_en_smoke10*")):
        if not (run / "status.json").is_file():
            continue
        state = read_json(run / "status.json")
        if len(state) != 10 or any(r["status"] != "completed" for r in state.values()):
            skipped.append(str(run))
            continue
        rows = score_cohort("smoke10", RESULTS / COHORTS[0][1], run,
                            pipeline, candidates, allow_subset=True)
        if {r["source_index"] for r in rows} != smoke_ids:
            skipped.append(str(run) + " (different selection)")
            continue
        rows = agent_rows(run.name, rows)
        smoke[run.name] = metric(rows)
        smoke_rows.extend(rows)
        source_files.extend([run / "selection.json", run / "status.json"])
        source_files.extend(run / t / "response.txt" for t in state)
    summary = {
        "identity_policy": IDENTITY_POLICY, "identity_description": IDENTITY_DESCRIPTION,
        "primary_metric": "reference_aware.top1", "full282": full, "smoke10": smoke,
        "subcohorts": subcohorts,
        "paired_full282": {method: paired_metrics(methods["codex_mcp_legacy"], rows)
                           for method, rows in methods.items() if method != "codex_mcp_legacy"},
        "skipped_incomplete_or_different_runs": skipped,
        "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(set(source_files))},
        "caveats": [
            "Only unlabelled E/Z is ignored; other stereochemistry is NOT discarded.",
            "Existing rankings, candidate deduplication, spectra and responses are unchanged.",
            "Different generators, guidance and search budgets are system comparisons, not isolated ablations.",
            "Matching/user-reported aggregates lack saved per-record selected SMILES and cannot be safely rescored here.",
            "The ten smoke records are not a population accuracy estimate.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    records = [dict(r, cohort="full282") for rows in methods.values() for r in rows]
    records.extend(dict(r, cohort="smoke10") for r in smoke_rows)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (args.output_dir / "per_record.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"output": str(args.output_dir), "full282": full, "smoke10": smoke}, indent=2))


if __name__ == "__main__":
    main()
