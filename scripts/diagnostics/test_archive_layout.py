"""Guard relocation-only changes and canonical evaluator helper compatibility."""

import ast
import hashlib
import json
from pathlib import Path
from unittest import skipUnless


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archive/scripts_20261003"


@skipUnless(ARCHIVE.is_dir(), "Historical archive is excluded from source releases")
def test_script_archive_paths_and_hashes():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    assert len(manifest["files"]) == 13
    for entry in manifest["files"]:
        assert not (ROOT / entry["original_path"]).exists()
        path = ROOT / entry["preserved_path"]
        assert path.is_file()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == entry["preserved_sha256"], path
        tree = ast.parse(path.read_text())
        assert any(
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents"
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == 4
            for node in ast.walk(tree)
        ), path


@skipUnless(ARCHIVE.is_dir(), "Historical archive is excluded from source releases")
def test_agent_demo_uses_unchanged_canonical_smiles_extraction():
    old_path = ARCHIVE / "scripts/harmospec/evaluate_codex_sdbs_inverse.py"
    new_path = ROOT / "scripts/evaluation/evaluate_codex_sdbs_inverse.py"

    def first_smiles_ast(path):
        return next(
            ast.dump(node, include_attributes=False)
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "first_smiles"
        )

    assert first_smiles_ast(old_path) == first_smiles_ast(new_path)
    demo = ROOT / "publication/plotting/figure_agent_inverse_cases.py"
    assert "from scripts.evaluation.evaluate_codex_sdbs_inverse import first_smiles" in demo.read_text()


@skipUnless(ARCHIVE.is_dir(), "Historical archive is excluded from source releases")
def test_active_imports_do_not_depend_on_archived_scripts():
    retired_modules = {
        entry["original_path"].removesuffix(".py").replace("/", ".")
        for entry in json.loads((ARCHIVE / "manifest.json").read_text())["files"]
    }
    for directory in ("scripts", "publication/plotting", "harmony_mcp", "vib2mol_harmony"):
        for path in (ROOT / directory).rglob("*.py"):
            if "__pycache__" in path.parts or path.is_symlink():
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                names = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module] if isinstance(node, ast.ImportFrom) else []
                )
                assert not retired_modules.intersection(names), path
