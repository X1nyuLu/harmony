#!/usr/bin/env python3
"""Run HarmoSpec quality, metadata, or DFT-similarity audits."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec._audit import dft, metadata, qc


def main():
    implementations = {"qc": qc.main, "metadata": metadata.main, "dft": dft.main}
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(__doc__)
        print("\nusage: python scripts/harmospec/audit.py {qc,metadata,dft} [options]")
        return
    audit = sys.argv[1]
    if audit not in implementations:
        choices = ", ".join(implementations)
        raise SystemExit(f"unknown audit {audit!r}; choose one of: {choices}")
    implementations[audit](sys.argv[2:])


if __name__ == "__main__":
    main()
