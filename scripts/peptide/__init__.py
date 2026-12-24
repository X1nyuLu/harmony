"""Peptide Raman preprocessing, evaluation, and fine-tuning tools."""

import os
from pathlib import Path


def vib2mol_python():
    """Preserve the virtual environment even when its executable is a symlink."""
    root = Path(__file__).resolve().parents[2]
    configured = os.environ.get("HARMONY_VIB2MOL_PYTHON")
    return (root / (configured or ".venv-vib2mol-v1/bin/python")).absolute()
