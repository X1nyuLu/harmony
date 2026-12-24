"""Bundle entry point: safe to launch from any MCP client's working directory."""
import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(__file__).resolve().parent
    # This file is copied to the root of each distribution.
    if root.name == "harmony_mcp":
        root = root.parent
    sys.path.insert(0, str(root))
    os.chdir(root)
    paths = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = str(root) + (os.pathsep + paths if paths else "")
    os.environ.setdefault("HARMONY_DEPLOYMENT_CONFIG", str(root / "harmony_mcp/deployment.json"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    runpy.run_module("harmony_mcp.server", run_name="__main__")


if __name__ == "__main__":
    main()
