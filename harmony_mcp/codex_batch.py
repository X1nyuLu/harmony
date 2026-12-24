"""Run frozen Codex benchmark questions in separate sessions, with safe resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import uuid

from .configuration import ROOT
from .codex_mapping_smoke import agent_model, checked_csv


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def update_status(output, task_id, result):
    """Merge one result under a cross-process lock for shared-output shards."""
    with (output / "status.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            statuses = json.loads((output / "status.json").read_text())
            if task_id not in statuses:
                raise ValueError(f"Task missing from shared status: {task_id}")
            statuses[task_id] = result
            write_json(output / "status.json", statuses)
            return statuses
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def preserve_incomplete_attempt(output, task_id):
    """Keep a partial attempt intact before the CLI creates its fixed output path."""
    directory = output / task_id
    log = output / f"{task_id}.launcher.log"
    if not directory.exists() and not log.exists():
        return None
    archive = output / "_attempt_archive"
    archive.mkdir(exist_ok=True)
    attempt = f"{task_id}-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
    if directory.exists():
        directory.rename(archive / attempt)
    if log.exists():
        log.rename(archive / f"{attempt}.launcher.log")
    return archive / attempt


def peptide_protocol(selection):
    backend = selection.get("peptide_backend", "vib2mol")
    if backend == "vib2mol":
        from scripts.peptide.agent_models import protocol
        return protocol()
    if backend == "paired_review":
        from scripts.peptide.peptide_review_d import protocol
        return protocol(selection)
    if backend != "harmony":
        raise ValueError(f"Unknown peptide backend: {backend}")
    from scripts.peptide.harmony_agent_d import serving_protocol
    return serving_protocol(selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "results/harmony_agent_sdbs_benchmark100_v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=625)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--selection", type=Path, help="Replay an existing frozen selection verbatim")
    parser.add_argument("--resume", action="store_true",
                        help="Continue pending/failed tasks in an existing output directory")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate a resume without launching agent tasks")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Freeze a new selection/backend and pending statuses without LLM calls; then resume")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Partition resumed tasks across independent workers")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="Zero-based shard index for --num-shards")
    parser.add_argument("--worker-namespace", default=None,
                        help="Host-local resident-worker namespace; use a distinct value per VPS")
    parser.add_argument('--allow-guidance-change', action='store_true',
                        help='Explicitly evaluate the same questions under a new search policy; recorded separately')
    parser.add_argument("--mcp", action="store_true")
    parser.add_argument("--peptide-agent", action="store_true", help="Use the peptide tools specified by the frozen selection")
    parser.add_argument('--mcp-only', action='store_true')
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if args.resume and args.selection:
        parser.error("--resume reads the frozen selection from --output; omit --selection")
    if args.check_only and not args.resume:
        parser.error("--check-only requires --resume")
    if args.prepare_only and args.resume:
        parser.error("--prepare-only initializes a new run; omit --resume")
    if args.prepare_only and not args.selection:
        parser.error("--prepare-only requires --selection")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Require 0 <= --shard-index < --num-shards and --num-shards >= 1")
    if not args.resume and (args.num_shards != 1 or args.shard_index != 0):
        parser.error("Sharding is supported only with --resume")
    if args.peptide_agent:
        args.mcp_only = True
    if args.mcp_only:
        args.mcp = True
    if args.cpu_only and not args.mcp:
        parser.error('--cpu-only requires --mcp or --mcp-only')
    model = agent_model()
    if args.mcp and not args.peptide_agent:
        from .configuration import load_config, validate_assets, validate_vib2mol_assets
        config = load_config()
        validate_assets(config)
        validate_vib2mol_assets(config)
    if args.mcp:
        # Fail before starting any agent if the scientific backend is unavailable.
        if not args.cpu_only and not args.check_only and not args.prepare_only:
            subprocess.run([sys.executable, '-c',
                            'import torch; assert torch.cuda.is_available(), "MCP benchmark requires CUDA; run on GPU host"'], check=True)
    output = args.output.resolve()
    if args.resume or args.selection:
        selection_path = output / "selection.json" if args.resume else args.selection
        protocol = json.loads(selection_path.read_text())
        if protocol.get("model") not in (None, model) or (args.resume and not protocol.get("model")):
            raise ValueError("HARMONY_AGENT_MODEL must match the frozen selection")
        if protocol.get("reasoning_effort", "xhigh") != "xhigh":
            raise ValueError("Frozen reasoning effort differs from the batch protocol")
        peptide_selection = protocol.get("peptide_agent", False)
        if peptide_selection != args.peptide_agent:
            parser.error("Use --peptide-agent only with the autonomous peptide selection")
    if args.resume:
        if not output.is_dir():
            raise FileNotFoundError(f"Cannot resume missing output directory: {output}")
        frozen = protocol
        selected = frozen["tasks"]
        statuses = json.loads((output / "status.json").read_text())
        if set(statuses) != {task["task_id"] for task in selected}:
            raise ValueError("Stored status and selection task sets differ")
        expected = {
            "mcp": args.mcp,
            "mcp_only": args.mcp_only,
            "cpu_only": args.cpu_only,
            "timeout_seconds_per_task": args.timeout,
        }
        for key, value in expected.items():
            if frozen.get(key) != value:
                raise ValueError(f"Resume setting {key} changed: {frozen.get(key)} != {value}")
        for task in selected:
            for name, expected_hash in task.get("csv_sha256", {}).items():
                checked_csv(Path(task["question_path"]), name, expected_hash)
            actual = hashlib.sha256(Path(task["question_path"]).read_bytes()).hexdigest()
            if actual != task["question_sha256"]:
                raise ValueError(f"Question changed: {task['task_id']}")
            for modality, expected_hash in task.get("input_sha256", {}).items():
                spectrum = Path(task["question_path"]).parent / f"{modality}.txt"
                if hashlib.sha256(spectrum.read_bytes()).hexdigest() != expected_hash:
                    raise ValueError(f"Input spectrum changed: {task['task_id']} / {modality}")
        if args.peptide_agent:
            if frozen.get("backend_protocol") != peptide_protocol(frozen):
                raise ValueError("Peptide agent backend changed since initialization")
        elif args.mcp:
            from .guidance import guidance_for_version
            guidance_for_version(frozen["guidance_version"])
            from .experiment import capture_backend_protocol, validate_backend_protocol
            validate_backend_protocol(
                frozen.get("backend_protocol"),
                capture_backend_protocol(frozen["guidance_version"], args.cpu_only))
        assigned = [task for index, task in enumerate(selected)
                    if index % args.num_shards == args.shard_index
                    and statuses[task["task_id"]]["status"] != "completed"]
        print(json.dumps({"resume": str(output),
                          "completed_preserved": sum(value["status"] == "completed"
                                                     for value in statuses.values()),
                          "remaining": sum(value["status"] != "completed"
                                           for value in statuses.values()),
                          "shard": f"{args.shard_index}/{args.num_shards}",
                          "assigned_remaining": len(assigned),
                          "guidance_version": frozen.get("guidance_version")}), flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
    if args.mcp and not args.peptide_agent and not args.resume and not args.prepare_only:
        # An exit-zero agent may still have every tool blocked. Verify permissions
        # once before spending ten independent scientific sessions.
        preflight = [sys.executable, '-m', 'harmony_mcp.codex_preflight',
                     '--output', str(output / '_preflight')]
        if args.mcp_only:
            preflight.append('--mcp-only')
        if args.cpu_only:
            preflight.append('--cpu-only')
        subprocess.run(preflight, cwd=ROOT, check=True)
    if args.resume:
        pass
    elif args.selection:
        frozen = protocol
        selected = frozen['tasks']
        for task in selected:
            for name, expected_hash in task.get("csv_sha256", {}).items():
                checked_csv(Path(task["question_path"]), name, expected_hash)
            actual = hashlib.sha256(Path(task['question_path']).read_bytes()).hexdigest()
            if actual != task['question_sha256']:
                raise ValueError(f"Question changed: {task['task_id']}")
            for modality, expected in task.get('input_sha256', {}).items():
                spectrum = Path(task['question_path']).parent / f'{modality}.txt'
                if hashlib.sha256(spectrum.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Input spectrum changed: {task['task_id']} / {modality}")
        if frozen.get('guidance_version') and args.mcp and not args.peptide_agent:
            from .guidance import SEARCH_GUIDANCE_VERSION
            if frozen['guidance_version'] != SEARCH_GUIDANCE_VERSION and not args.allow_guidance_change:
                raise ValueError('Frozen benchmark and current MCP guidance versions differ')
        if args.peptide_agent:
            frozen["backend_protocol"] = peptide_protocol(frozen)
        elif args.mcp:
            from .guidance import SEARCH_GUIDANCE_VERSION
            frozen['source_guidance_version'] = frozen.get('guidance_version')
            frozen['guidance_version'] = SEARCH_GUIDANCE_VERSION
            frozen['allow_guidance_change'] = args.allow_guidance_change
            from .experiment import capture_backend_protocol
            frozen['backend_protocol'] = capture_backend_protocol(
                SEARCH_GUIDANCE_VERSION, args.cpu_only)
        frozen.update(model=model, reasoning_effort="xhigh", mcp=args.mcp, replay_of=str(args.selection.resolve()),
                      local_python_and_files=not args.mcp_only, cpu_only=args.cpu_only,
                      mcp_only=args.mcp_only, timeout_seconds_per_task=args.timeout)
        write_json(output / 'selection.json', frozen)
    elif args.mcp:
        raise ValueError('MCP comparison requires --selection from the baseline')
    else:
        tasks = json.loads((args.benchmark / "agent/questions.json").read_text())
        answers = json.loads((args.benchmark / "evaluator_only/answers.json").read_text())
        group_for = {task_id: a["group_id"] for a in answers for task_id in a["tasks"]}
        rng = random.Random(args.seed)
        selected, used = [], set()
        for kind in ("forward_prediction", "structure_proposal"):
            for modalities in (["ir"], ["ir"], ["raman"], ["raman"], ["ir", "raman"]):
                eligible = [t for t in tasks if t["task_type"] == kind and t["modalities"] == modalities and group_for[t["task_id"]] not in used]
                if not eligible:
                    raise ValueError('Legacy ten-task sampler requires mixed tasks; use --selection for inverse-only benchmarks')
                task = rng.choice(eligible)
                used.add(group_for[task["task_id"]])
                question = args.benchmark / "agent" / task["question"]
                selected.append({**task, "question_path": str(question.resolve()),
                                 "question_sha256": hashlib.sha256(question.read_bytes()).hexdigest()})
        write_json(output / "selection.json", {"seed": args.seed, "tasks": selected, "unique_molecules": len(used),
                   "model": model, "reasoning_effort": "xhigh", "mcp": False, "web_search": False,
                   "cpu_only": False, "mcp_only": False,
                   "local_python_and_files": True, "timeout_seconds_per_task": args.timeout,
                   "sampling": "5 forward + 5 inverse; each 2 IR, 2 Raman, 1 dual; distinct molecules; no performance-based selection"})
    if not args.resume:
        statuses = {t["task_id"]: {"status": "pending"} for t in selected}
        write_json(output / "status.json", statuses)
    if args.prepare_only:
        print(json.dumps({"prepared": str(output), "tasks": len(selected),
                          "guidance_version": frozen.get("guidance_version"),
                          "no_llm_calls": True}), flush=True)
        return
    if args.check_only:
        return

    def run(task):
        identifier = task["task_id"]
        started = time.time()
        if args.resume:
            preserved = preserve_incomplete_attempt(output, identifier)
            if preserved is not None:
                print(json.dumps({"task": identifier, "previous_attempt_preserved": str(preserved)}), flush=True)
        command = [sys.executable, "-m", "harmony_mcp.codex_mapping_smoke", "--direct-question", "--local-tools",
                   "--effort", "xhigh", "--timeout", str(args.timeout), "--question", task["question_path"],
                   "--output", str(output / identifier)]
        for name, expected_hash in task.get("csv_sha256", {}).items():
            command.extend(["--csv-attachment", name, expected_hash])
        if args.peptide_agent:
            command.extend(['--peptide-fold', str(task['fold'])])
            if frozen.get("peptide_backend") == "paired_review":
                command.extend(["--peptide-review", task["arm"]])
            if frozen.get("peptide_backend") == "harmony" or (
                frozen.get("peptide_backend") == "paired_review" and task["arm"] == "harmony"
            ):
                command.extend(["--peptide-harmony-bank", task["prediction_bank"], task["prediction_sha256"]])
        if args.mcp:
            command.append('--mcp')
        if args.mcp_only:
            command.append('--mcp-only')
        if args.cpu_only:
            command.append('--cpu-only')
        with (output / f"{identifier}.launcher.log").open("w") as log:
            environment = os.environ.copy()
            environment["HARMONY_AGENT_MODEL"] = model
            if args.mcp:
                environment["HARMONY_SEARCH_GUIDANCE_VERSION"] = frozen["guidance_version"]
                environment["HARMONY_WORKER_NAMESPACE"] = args.worker_namespace or socket.gethostname()
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        audit_path = output / identifier / 'execution_audit.json'
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
        return {"status": "completed" if result.returncode == 0 else "failed", "returncode": result.returncode,
                "execution_audit": audit, "scientific_success": "not_evaluated",
                "started_at": started, "finished_at": time.time(), "elapsed_seconds": time.time() - started}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        remaining = [task for index, task in enumerate(selected)
                     if index % args.num_shards == args.shard_index
                     and statuses[task["task_id"]]["status"] != "completed"]
        futures = {executor.submit(run, task): task for task in remaining}
        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "failed", "error": str(exc)}
            if args.resume:
                statuses = update_status(output, task["task_id"], result)
            else:
                statuses[task["task_id"]] = result
                write_json(output / "status.json", statuses)
            print(json.dumps({"task": task["task_id"], **result}), flush=True)
    if args.resume:
        statuses = json.loads((output / "status.json").read_text())
    print(json.dumps({"output": str(output), "completed": sum(v["status"] == "completed" for v in statuses.values()), "total": len(selected)}))


if __name__ == "__main__":
    main()
