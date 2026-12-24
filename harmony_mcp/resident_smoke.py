"""Check real model reuse and repeatability without invoking an LLM."""
import argparse
import json
from pathlib import Path
import time

from .backend import submit_prediction, get_job_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smiles", default="CCO")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    states = []
    for _ in range(2):
        job = submit_prediction(args.smiles, metadata={}, device=args.device)
        deadline = time.monotonic() + args.timeout
        while True:
            state = get_job_status(job["job_id"])
            if state["status"] == "failed":
                raise RuntimeError(json.dumps(state))
            if state["status"] == "completed":
                states.append(state)
                print(json.dumps({k: state.get(k) for k in
                                  ("job_id", "worker_pid", "model_resources_reused", "execution_seconds", "fingerprint_seconds")}), flush=True)
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(job["job_id"])
            time.sleep(1)
    import numpy as np
    arrays = [np.load(Path(s["output_dir"]) / "prediction/spectra.npz") for s in states]
    for key in ("predicted_ir", "predicted_raman", "theory_ir", "theory_raman"):
        np.testing.assert_allclose(arrays[0][key], arrays[1][key], atol=1e-4, rtol=1e-4)
    assert states[0]["worker_pid"] == states[1]["worker_pid"], "Different resident processes"
    assert states[1]["model_resources_reused"], "Models were not reused"
    print("PASS: same resident PID, reused models, spectra agree (atol=rtol=1e-4).")


if __name__ == "__main__":
    main()
