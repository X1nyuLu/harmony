"""Exercise the real STDIO protocol, without loading GPU models."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np

from .backend import ROOT


async def main():
    setting = os.environ.get("HARMONY_TOOL_SETTING", "forward")
    params = StdioServerParameters(command=sys.executable,
                                  args=["-m", "harmony_mcp.server"], cwd=str(ROOT),
                                  env={**os.environ, "HARMONY_TOOL_SETTING": setting})
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            listing = await session.list_tools()
            names = {tool.name for tool in listing.tools}
            expected = {"inspect_spectrum", "compare_spectra", "get_job_status"}
            if setting in {"forward", "both"}:
                expected |= {"submit_prediction", "rank_candidate_spectra", "submit_candidate_verification"}
            if setting in {"inverse", "both"}:
                expected |= {"propose_structures", "extract_spectral_peaks", "validate_structures"}
            assert names == expected, (names, expected)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "spectrum.txt"
                np.savetxt(path, [[400, 1], [500, 2], [600, 3]])
                result = await session.call_tool("compare_spectra", {
                    "reference": str(path), "prediction": str(path)})
                assert not result.isError, result
                if setting in {"inverse", "both"}:
                    peaks = await session.call_tool("extract_spectral_peaks", {"path": str(path)})
                    assert not peaks.isError, peaks
                    validation = await session.call_tool("validate_structures", {
                        "candidates": ["CCO", "OCC", "CC"], "formula": "C2H6O"})
                    assert not validation.isError, validation
                    checked = validation.structuredContent or json.loads(validation.content[0].text)
                    assert checked['eligible_unique_smiles'] == ['CCO'], checked
                payload = result.structuredContent or json.loads(result.content[0].text)
                assert abs(payload["cosine"] - 1) < 1e-10
                if setting not in {"forward", "both"}:
                    denied = await session.call_tool("rank_candidate_spectra", {})
                    assert denied.isError
                    print(f"STDIO tool setting {setting}: schemas, comparison and excluded-tool rejection passed.")
                    return
                ranking = await session.call_tool("rank_candidate_spectra", {
                    "observed": {"ir": {"path": str(path)}},
                    "candidates": [{"id": "test", "spectra": {"ir": {"path": str(path)}}}]})
                assert not ranking.isError, ranking
                data = ranking.structuredContent or json.loads(ranking.content[0].text)
                assert data["complete"] and abs(data["ranking"][0]["score"] - 1) < 1e-10
            print("STDIO handshake, tool schemas, spectrum comparison and modality-specific ranking passed.")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=30))
