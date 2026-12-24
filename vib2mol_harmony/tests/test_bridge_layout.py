"""Guard the inference-only boundary and unchanged archived scientific helpers."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest import skipUnless

from vib2mol_harmony.utils import ROOT


ARCHIVE = ROOT / "archive/vib2mol_harmony_20261003"


def test_active_imports_do_not_load_retired_training_stack():
    code = """
import importlib
import sys
for name in (
    "rerank", "legacy_native_inference", "legacy_sdbs_rerank",
    "legacy_nist_export", "legacy_clean_rerank", "legacy_specgnn_rerank",
    "sweep_legacy_nist_beam", "sweep_legacy_sdbs_beam", "sdbs_factorial_999",
):
    importlib.import_module("vib2mol_harmony." + name)
for name in (
    "trainer", "workflow", "data", "config", "vib2mol", "channel_ablation",
    "metadata", "evaluation", "distributed", "backbone",
):
    prefix = "vib2mol_harmony." + name
    assert not any(key == prefix or key.startswith(prefix + ".")
                   for key in sys.modules), prefix
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@skipUnless(ARCHIVE.is_dir(), "Historical archive is separate from the source release")
def test_archived_source_checksums_are_preserved():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    for entry in manifest["preserved_source_files"]:
        path = ROOT / entry["preserved_path"]
        assert path.is_file(), path
        with path.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        assert value == entry["sha256"], path


def definitions(path):
    return {
        node.name: ast.dump(node, include_attributes=False)
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


@skipUnless(ARCHIVE.is_dir(), "Historical archive is separate from the source release")
def test_forward_scoring_and_summary_definitions_are_unchanged():
    old = definitions(ARCHIVE / "vib2mol_harmony/rerank.py")
    current = definitions(ROOT / "vib2mol_harmony/rerank.py")
    for name in (
        "canonical_candidate", "cosine", "spectral_scores", "smooth_normalize",
        "ordered_positions", "candidate_entries", "score_specgnn",
        "HarmonyForward", "score_harmony", "summarize", "compare_forward_methods",
    ):
        assert current[name] == old[name], name


@skipUnless(ARCHIVE.is_dir(), "Historical archive is separate from the source release")
def test_shared_identity_and_hash_contracts_are_unchanged():
    old = definitions(ARCHIVE / "vib2mol_harmony/data.py")
    current = definitions(ROOT / "vib2mol_harmony/utils.py")
    for name in ("identity", "target_identity", "sha256"):
        assert current[name] == old[name], name
