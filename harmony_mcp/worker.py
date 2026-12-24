"""Serial resident workers, shared across MCP sessions and candidate predictions."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from .backend import ROOT, job_directory, save_state
from .provenance import capture, runtime_files


def worker_identity():
    """Keep resident queues local even when job artifacts share a filesystem."""
    return {"worker_host": socket.gethostname(),
            "worker_namespace": os.environ.get("HARMONY_WORKER_NAMESPACE", "")}


@contextlib.contextmanager
def locked(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def submit(directory):
    state = json.loads((directory / "state.json").read_text())
    try:
        start = time.monotonic()
        provenance = capture(state, directory)
        provenance["runtime_files"] = runtime_files(provenance["files"])
        (directory / "provenance.json").write_text(json.dumps(provenance, indent=2))
        request_path = directory / "request.json"
        request = json.loads(request_path.read_text()) if request_path.exists() else {}
        inverse = state.get("report_path") == "proposal/report.json"
        python = state["command"][0] if inverse else os.environ.get("HARMONY_PYTHON", state["command"][0])
        command = state["command"]
        device = request.get("device") or command[command.index("--device") + 1]
        signature = {"python": python, "device": device, "inverse": inverse,
                     **worker_identity(),
                     "deployment": state.get("deployment") or request.get("config"),
                     "legacy_repo": request.get("legacy_repo"),
                     "files": {k: v for k, v in provenance["runtime_files"].items()
                               if k != "request" and not k.startswith("input:")},
                     "environment": {k: os.environ.get(k) for k in
                                     ("CUDA_VISIBLE_DEVICES", "HARMONY_CPU_ONLY", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        pool = directory.parent / "_resident" / key
        pool.mkdir(parents=True, exist_ok=True)
        state.update(provenance_path=str(directory / "provenance.json"),
                     fingerprint_seconds=time.monotonic() - start, resident_pool=str(pool))
        save_state(directory, state)
        with locked(pool / "launch.lock"):
            (pool / (directory.name + ".pending")).write_text(str(directory.resolve()))
            with (pool / "lease.lock").open("a") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    fcntl.flock(lease, fcntl.LOCK_UN)
                    with (pool / "daemon.log").open("ab") as log:
                        subprocess.Popen([python, "-u", "-m", "harmony_mcp.worker", "--serve", str(pool)],
                                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        # A lightweight watchdog survives client disconnects and reports daemon startup/crash errors.
        watch_start = time.monotonic()
        while True:
            state = json.loads((directory / "state.json").read_text())
            if state["status"] in {"completed", "failed"}:
                return
            if time.monotonic() - watch_start > 15:
                with (pool / "lease.lock").open("a") as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        raise RuntimeError(f"Resident worker exited; inspect {pool / 'daemon.log'}")
            time.sleep(1)
    except Exception as exc:
        state.update(status="failed", returncode=1, error=str(exc), finished_at=time.time())
        save_state(directory, state)


def execute(directory, runtime):
    state = json.loads((directory / "state.json").read_text())
    state.update(status="running", started_at=time.time(), worker_pid=os.getpid(),
                 model_resources_reused=bool(runtime))
    save_state(directory, state)
    start = time.monotonic()
    with (directory / "run.log").open("a", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                from .provenance import fingerprint
                provenance = json.loads((directory / "provenance.json").read_text())
                for asset in provenance.get("runtime_files", provenance["files"]).values():
                    if fingerprint(asset["path"]) != asset:
                        raise RuntimeError(f"Asset changed after submission: {asset['path']}; resubmit job")
                report_path = state.get("report_path", "prediction/report.json")
                if report_path == "proposal/report.json":
                    from .inverse_worker import run
                    run(directory, runtime=runtime)
                elif report_path == "verification/report.json":
                    from .verification import run
                    run(directory, runtime=runtime)
                elif report_path == "prediction/report.json":
                    from scripts.harmospec.predict_smiles import main
                    main(state["command"][3:], runtime=runtime)
                else:
                    raise ValueError(f"Unsupported resident task: {report_path}")
                if not (directory / report_path).is_file():
                    raise RuntimeError("Scientific worker produced no report")
                state.update(returncode=0, status="completed")
            except Exception as exc:
                traceback.print_exc()
                state.update(returncode=1, status="failed", error=str(exc))
                runtime.clear()
    state.update(finished_at=time.time(), execution_seconds=time.monotonic() - start)
    save_state(directory, state)


def serve(pool):
    runtime = {}
    idle_since = time.monotonic()
    idle_seconds = float(os.environ.get("HARMONY_WORKER_IDLE_SECONDS", "600"))
    with (pool / "lease.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for claimed in pool.glob("*.active"):
            directory = Path(claimed.read_text())
            state = json.loads((directory / "state.json").read_text())
            if state["status"] not in {"completed", "failed"}:
                state.update(status="failed", error="Resident worker terminated during execution", finished_at=time.time())
                save_state(directory, state)
            claimed.unlink(missing_ok=True)
        while True:
            with locked(pool / "launch.lock"):
                pending = sorted(pool.glob("*.pending"), key=lambda p: p.stat().st_mtime_ns)
                if not pending and time.monotonic() - idle_since >= idle_seconds:
                    fcntl.flock(lease, fcntl.LOCK_UN)
                    return
                claimed = pending[0].with_suffix(".active") if pending else None
                if claimed:
                    pending[0].rename(claimed)
            if claimed:
                directory = Path(claimed.read_text())
                state = json.loads((directory / "state.json").read_text())
                if state["status"] not in {"completed", "failed"}:
                    execute(directory, runtime)
                claimed.unlink(missing_ok=True)
                idle_since = time.monotonic()
            else:
                time.sleep(0.5)


def main():
    if sys.argv[1] == "--serve":
        serve(Path(sys.argv[2]))
    else:
        submit(job_directory(sys.argv[1]))


if __name__ == "__main__":
    main()
