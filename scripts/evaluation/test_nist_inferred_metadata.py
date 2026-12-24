"""No model calls: inferred condition audit and frozen benchmark derivation."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from harmony_mcp.build_nist_inverse_benchmark import build as build_original
from harmony_mcp.test_nist_inverse_benchmark import NistInverseBenchmarkTests
from scripts.evaluation.build_nist_metadata_benchmark import build
from scripts.evaluation.nist_inferred_metadata import (
    canonical, condition_text, file_sha256, load_conditions,
)


def fixture(tmp_path):
    source, joint, originals = NistInverseBenchmarkTests().fixtures(tmp_path)
    folder = tmp_path / "metadata"
    folder.mkdir()
    selected = {"sample_phase": "gas", "preparation": "gas_cell",
                "matrix_high": "none", "matrix_low": "none", "matrix_boundary_cm1": None}
    rows = [{"legacy_index": i, "legacy_split": "test", "canonical_smiles": canonical(r["smiles"]),
             "match_status": "unique_spectrum_supported" if i else "unresolved",
             "selected_metadata": selected if i else None,
             "candidates": [{"secret_structure": r["smiles"], "cosine_common_mask": 0.999}]
             } for i,r in enumerate(originals)]
    path = folder / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    (folder / "summary.json").write_text(json.dumps({"source_sha256": {"test": file_sha256(source)}}))
    return source, joint, originals, path, rows


def test_loader_uses_numeric_index_not_sidecar_order(tmp_path):
    source, _, originals, path, rows = fixture(tmp_path)
    path.write_text("\n".join(json.dumps(r) for r in reversed(rows)))
    result = load_conditions(path, originals, source)
    assert result[0]["values"]["sample_phase"] == "unknown"
    assert not result[0]["inferred"]
    assert result[1]["values"]["sample_phase"] == "gas"
    assert result[1]["inferred"]


@pytest.mark.parametrize("kind", ["identity", "duplicate", "status", "source"])
def test_loader_rejects_misaligned_sidecars(tmp_path, kind):
    source, _, originals, path, rows = fixture(tmp_path)
    if kind == "identity":
        rows[0]["canonical_smiles"] = "COC"
    elif kind == "duplicate":
        rows[1]["legacy_index"] = 0
    elif kind == "status":
        rows[0]["selected_metadata"] = rows[1]["selected_metadata"]
    else:
        (path.parent / "summary.json").write_text(json.dumps({"source_sha256": {"test": "wrong"}}))
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError):
        load_conditions(path, originals, source)


def test_split_medium_description_preserves_none_and_unknown():
    c = {"inferred": True, "values": {"sample_phase": "unknown", "preparation": "solution_cell",
         "matrix_high": "ccl4", "matrix_low": "none", "matrix_boundary_cm1": 1300}}
    text = condition_text(c)
    assert "high-wavenumber region: carbon tetrachloride" in text
    assert "low-wavenumber region: no matrix medium" in text
    assert "1300 cm⁻¹" in text
    assert "gas phase" not in text
    assert "inferred" in text and "not verified" in text


def test_derivation_preserves_ids_order_spectra_and_unknown_prompt(tmp_path):
    source, joint, _, sidecar, _ = fixture(tmp_path)
    original, output = tmp_path / "original", tmp_path / "inferred"
    with contextlib.redirect_stdout(io.StringIO()):
        build_original(SimpleNamespace(source=source, joint_test=joint, output=original, seed=624))
        result = build(original, sidecar, output)
    assert result["inferred"] == 2
    before = json.loads((original / "selection.json").read_text())
    after = json.loads((output / "selection.json").read_text())
    assert [t["task_id"] for t in before["tasks"]] == [t["task_id"] for t in after["tasks"]]
    assert before["unique_molecules"] == after["unique_molecules"]
    answers = json.loads((output / "evaluator_only/answers.json").read_text())
    unknown = answers[0]["tasks"][0]
    for old, new in zip(before["tasks"], after["tasks"]):
        assert old["input_sha256"] == new["input_sha256"]
        old_path, new_path = Path(old["question_path"]), Path(new["question_path"])
        assert {p.name for p in new_path.parent.iterdir()} == {"question.md", "ir.txt"}
        if old["task_id"] == unknown:
            assert old_path.read_bytes() == new_path.read_bytes()
        else:
            assert "gas phase" in new_path.read_text()
            assert "not verified original" in new_path.read_text()
        assert "secret_structure" not in new_path.read_text()
        assert "cosine_common_mask" not in new_path.read_text()
    assert (output / "evaluator_only").stat().st_mode & 0o777 == 0o700
    with pytest.raises(FileExistsError):
        build(original, sidecar, output)
