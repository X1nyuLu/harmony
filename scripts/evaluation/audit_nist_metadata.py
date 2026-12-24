"""Read-only consistency audit of NIST prompts, fixed inputs and actual MCP jobs.

Writes only its audit report. Does not change prompts/runs or launch paid calls.
Default checks allow partial runs; --require-fixed-results --require-complete
also require the new fixed outputs and completed agent cohorts.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

from harmony_mcp.configuration import ROOT
from harmony_mcp.build_nist_inverse_benchmark import read_records
from scripts.evaluation.nist_inferred_metadata import (
    FIELDS, condition_text, file_sha256, load_conditions,
)


def read(path):
    return json.loads(Path(path).read_text())


def normalize_condition(payload):
    """Canonical IR values; missing is unknown, never explicitly no medium."""
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("Metadata must be an object")
    if "ir" in payload or "raman" in payload:
        if "ir" not in payload or set(payload) - {"ir", "raman"}:
            raise ValueError("Missing IR condition or mixed common/modality metadata")
        payload = payload["ir"]
    if not isinstance(payload, dict) or set(payload) - set(FIELDS):
        raise ValueError("Unexpected scientific metadata fields")
    result = {k: "unknown" for k in FIELDS[:-1]}
    result["matrix_boundary_cm1"] = None
    for field, value in payload.items():
        if field == "matrix_boundary_cm1":
            if value is not None and (isinstance(value, bool)
                    or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or not 400 <= value <= 4000):
                raise ValueError("Invalid matrix boundary")
            result[field] = float(value) if value is not None else None
        else:
            if not isinstance(value, str):
                raise ValueError("Categorical values must be strings; use unknown, not null")
            result[field] = value.lower()
    return result


def job_id(result):
    for block in (result or {}).get("content", []):
        if block.get("type") != "text":
            continue
        try:
            value = json.loads(block["text"])
        except (ValueError, KeyError):
            continue
        if isinstance(value, dict) and re.fullmatch(r"[0-9a-f]{32}", str(value.get("job_id", ""))):
            return value["job_id"]
    return None


def audit_calls(events, expected, job_root, input_hash):
    """Check submitted forward calls, both agent arguments and worker requests."""
    errors, checked = [], 0
    for event in events:
        item = event.get("item", {})
        if (event.get("type") != "item.completed" or item.get("type") != "mcp_tool_call"
                or item.get("tool") not in {"submit_prediction", "submit_candidate_verification"}):
            continue
        result = item.get("result") or {}
        if item.get("error") or result.get("isError"):
            continue  # A rejected tool call did not execute a scientific prediction.
        identifier = job_id(result)
        if identifier is None:
            errors.append({"tool": item["tool"], "error": "No auditable scientific job ID"})
            continue
        checked += 1
        args = item.get("arguments") or {}
        try:
            actual = normalize_condition(args.get("metadata"))
            if actual != expected:
                errors.append({"job_id": identifier, "stage": "agent_arguments",
                               "expected": expected, "actual": actual})
            request = read(job_root / identifier / "request.json")
            actual = normalize_condition(request.get("metadata"))
            if actual != expected:
                errors.append({"job_id": identifier, "stage": "worker_request",
                               "expected": expected, "actual": actual})
            if item["tool"] == "submit_candidate_verification":
                if set(request.get("observed", {})) != {"ir"}:
                    errors.append({"job_id": identifier, "error": "Verification is not IR-only"})
                if request.get("input_provenance", {}).get("ir", {}).get("sha256") != input_hash:
                    errors.append({"job_id": identifier, "error": "Verification input spectrum differs"})
        except (ValueError, OSError, KeyError) as exc:
            errors.append({"job_id": identifier, "error": str(exc)})
    return checked, errors


def audit(args):
    benchmark = args.benchmark.resolve()
    manifest = read(benchmark / "evaluator_only/manifest.json")
    annotation = manifest["metadata_annotation"]
    sidecar = Path(annotation["sidecar"])
    if file_sha256(sidecar) != annotation["sidecar_sha256"]:
        raise ValueError("Metadata sidecar changed after benchmark freeze")
    source = Path(manifest["source"])
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("NIST source changed after benchmark freeze")
    originals = read_records(source)
    conditions = load_conditions(sidecar, originals, source)
    answers = read(benchmark / "evaluator_only/answers.json")
    by_task = {a["tasks"][0]: a for a in answers}
    selected = read(benchmark / "selection.json")
    tasks = {t["task_id"]: t for t in selected["tasks"]}
    if len(tasks) != len(selected["tasks"]) or set(tasks) != set(by_task):
        raise ValueError("Benchmark task/reference sets differ")
    errors, runs, fixed = [], {}, []
    for identifier, task in tasks.items():
        answer = by_task[identifier]
        expected = conditions[answer["source_index"]]
        path = Path(task["question_path"])
        if normalize_condition(answer["metadata"]) != expected["values"]:
            errors.append({"task": identifier, "error": "Frozen answer metadata differs from sidecar"})
        if (file_sha256(path) != task["question_sha256"]
                or condition_text(expected) not in path.read_text()
                or file_sha256(path.parent / "ir.txt") != task["input_sha256"]["ir"]):
            errors.append({"task": identifier, "error": "Question/condition/spectrum hash differs"})
    for setting, directory in (("no_mcp", args.no_mcp_run), ("mcp", args.mcp_run)):
        frozen, status = read(directory / "selection.json"), read(directory / "status.json")
        run_tasks = {t["task_id"]: t for t in frozen["tasks"]}
        if set(run_tasks) != set(tasks) or set(status) != set(tasks):
            raise ValueError(f"{setting}: cohort differs")
        if frozen.get("metadata_annotation", {}).get("sidecar_sha256") != annotation["sidecar_sha256"]:
            errors.append({"run": setting, "error": "Run has no matching inferred-metadata protocol"})
        for identifier, task in run_tasks.items():
            if any(task.get(k) != tasks[identifier].get(k) for k in ("question_sha256", "input_sha256")):
                errors.append({"run": setting, "task": identifier, "error": "Run input differs"})
            path = Path(task["question_path"])
            if file_sha256(path) != task["question_sha256"]:
                errors.append({"run": setting, "task": identifier, "error": "Run prompt changed"})
        counts = dict(Counter(v["status"] for v in status.values()))
        runs[setting] = {"directory": str(directory), "status": counts}
        if args.require_complete and counts.get("completed", 0) != len(tasks):
            errors.append({"run": setting, "error": "Run is incomplete"})
        if setting == "mcp":
            calls, runtime_tasks, no_forward = 0, 0, []
            for identifier, value in status.items():
                if value["status"] != "completed":
                    continue
                events = [json.loads(line) for line in (directory / identifier / "events.jsonl").read_text().splitlines()
                          if line.strip()]
                expected = conditions[by_task[identifier]["source_index"]]["values"]
                count, failures = audit_calls(events, expected, args.job_root, tasks[identifier]["input_sha256"]["ir"])
                calls += count
                runtime_tasks += count > 0
                if count == 0:
                    no_forward.append(identifier)
                errors.extend({"task": identifier, **failure} for failure in failures)
            runs[setting].update(checked_forward_jobs=calls, tasks_with_forward=runtime_tasks,
                                 completed_without_forward=len(no_forward))
    from vib2mol_harmony.legacy_clean_rerank import build_cohort
    from vib2mol_harmony.legacy_sdbs_rerank import legacy_cursor_indices, read_jsonl
    for pool, output in zip(args.candidates, args.fixed_outputs):
        fixed_args = SimpleNamespace(dataset="nist", joint_test=Path(manifest["joint_test"]),
                                     nist_metadata_sidecar=sidecar)
        _, rows, candidates, statuses = build_cohort(
            fixed_args, read_jsonl(pool / "candidates.jsonl"), originals, legacy_cursor_indices(source))
        for row, candidate in zip(rows, candidates):
            expected = conditions[candidate["source_index"]]["values"]
            if normalize_condition(row["metadata"]) != expected:
                errors.append({"fixed_pool": str(pool), "index": candidate["source_index"],
                               "error": "Fixed model input differs"})
        entry = {"pool": str(pool), "input_records_checked": len(rows), "metadata_status": statuses,
                 "output": str(output), "results_present": (output / "summary.json").is_file()}
        if entry["results_present"]:
            m = read(output / "manifest.json")
            if m.get("inferred_metadata", {}).get("sidecar_sha256") != annotation["sidecar_sha256"]:
                errors.append({"fixed_output": str(output), "error": "Fixed output is not the inferred-metadata protocol"})
            if m["candidate_file_sha256"] != file_sha256(pool / "candidates.jsonl"):
                errors.append({"fixed_output": str(output), "error": "Fixed candidate pool differs"})
        elif args.require_fixed_results:
            errors.append({"fixed_output": str(output), "error": "Fixed result not produced yet"})
        fixed.append(entry)
    return {"passed": not errors, "benchmark": str(benchmark), "records": len(tasks),
            "inferred": sum(c["inferred"] for c in conditions.values()),
            "unknown": sum(not c["inferred"] for c in conditions.values()),
            "sidecar_sha256": annotation["sidecar_sha256"], "runs": runs, "fixed": fixed,
            "errors": errors, "paid_calls": 0,
            "scope": "Identical supplied conditions and completed MCP forward requests; "
                     "cannot prove an LLM's internal interpretation. Pending jobs remain unaudited."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "results/harmony_agent_nist_inverse1215_inferred_en_v1")
    parser.add_argument("--no-mcp-run", type=Path, default=ROOT / "results/codex_nist_inverse_en_full1215_inferred_no_mcp_v1")
    parser.add_argument("--mcp-run", type=Path, default=ROOT / "results/codex_nist_inverse_en_full1215_inferred_mcp_v1")
    parser.add_argument("--job-root", type=Path, default=ROOT / "results/harmony_mcp")
    base = ROOT / "results/vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1"
    pools = [base / "candidates", base / "ensemble/candidates_merged"]
    parser.add_argument("--candidates", nargs=2, type=Path, default=pools)
    parser.add_argument("--fixed-outputs", nargs=2, type=Path,
                        default=[p / "harmony_inferred_sg14_v1" for p in pools])
    parser.add_argument("--require-fixed-results", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/nist_metadata_consistency_v1/report.json")
    args = parser.parse_args()
    result = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit("Metadata consistency audit FAILED; do not pool these results")


if __name__ == "__main__":
    main()
