"""Real MCP forward -> inverse -> verification smoke; synthetic input, NOT accuracy evaluation."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .configuration import ROOT


async def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trace = []

    async def call(session, name, arguments):
        response = await session.call_tool(name, arguments)
        if response.isError:
            raise RuntimeError(str(response.content))
        data = response.structuredContent or json.loads(response.content[0].text)
        trace.append({"tool": name, "arguments": arguments, "result": data})
        (output / "trace.json").write_text(json.dumps(trace, indent=2))
        return data

    async def finish(session, submitted):
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            state = await call(session, "get_job_status", {"job_id": submitted["job_id"]})
            if state["status"] == "failed":
                raise RuntimeError(json.dumps(state))
            if state["status"] == "completed":
                return state
            await asyncio.sleep(3)
        raise TimeoutError(f"Still pending: {submitted['job_id']}; inspect job, do not automatically resubmit")

    env = {**os.environ, "HARMONY_TOOL_SETTING": "both", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "harmony_mcp.server"],
                                  cwd=str(ROOT), env=env)
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            forward = await finish(session, await call(session, "submit_prediction", {
                "smiles": "CCO", "metadata": {}, "device": args.device}))
            path = str(Path(forward["output_dir"]) / "prediction/spectra.csv")
            observed = {"ir": {"path": path, "column": 3}, "raman": {"path": path, "column": 4}}
            proposal = await finish(session, await call(session, "propose_structures", {
                "observed": observed, "formula": "C2H6O", "beam_size": 10,
                "max_length": 64, "device": args.device}))
            candidates = [row["smiles"] for row in proposal["report"]["candidates"][:2]]
            if not candidates:
                raise RuntimeError("No formula-consistent candidates: proposal ran but closed-loop smoke did not complete")
            verification = await finish(session, await call(session, "submit_candidate_verification", {
                "observed": observed, "candidates": candidates, "metadata": {}, "device": args.device}))
            if not verification["report"]["complete"]:
                raise RuntimeError("Incomplete candidate verification; inspect trace")
            report = {"complete": True, "scope": "Synthetic ethanol integration test, not scientific accuracy or agent reasoning benchmark",
                      "jobs": [s["job_id"] for s in (forward, proposal, verification)],
                      "ranking": verification["report"]["ranking"]}
            (output / "summary.json").write_text(json.dumps(report, indent=2))
            print(json.dumps({"complete": True, "output": str(output), "jobs": report["jobs"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--output", required=True, type=Path)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
