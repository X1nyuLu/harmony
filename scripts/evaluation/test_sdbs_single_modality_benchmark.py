import json
import re

import pytest

from scripts.evaluation.build_sdbs_ir_benchmark import build, question_text
from harmony_mcp.translate_inverse_benchmark import sha


@pytest.mark.parametrize("modality,other", [("ir", "raman"), ("raman", "ir")])
def test_only_requested_spectrum_and_its_metadata_are_exposed(tmp_path, modality, other):
    source = tmp_path / "dual"
    folder = source / "agent/Qexample"
    folder.mkdir(parents=True)
    (folder / "question.md").write_text("Original dual-spectrum question")
    (folder / "ir.txt").write_text("400 0\n500 1\n")
    (folder / "raman.txt").write_text("400 1\n500 0\n")
    fields = {"sample_phase": "unknown", "preparation": "kbr_disc",
              "matrix_high": "kbr", "matrix_low": "kbr", "matrix_boundary_cm1": None}
    ir = {"match_status": "image_provenance_unique", "selected_metadata": fields}
    raman = {"match_status": "image_provenance_unique", "selected_metadata": {
        **fields, "sample_phase": "solid", "preparation": "powder", "matrix_high": "none", "matrix_low": "none"}}
    answer = {"source_index": 0, "formula": "C2H6O", "formal_charge": 0, "smiles": "CCO",
              "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "tasks": ["Qexample"],
              "metadata": {"ir": ir, "raman": raman}}
    task = {"task_id": "Qexample", "modalities": ["ir", "raman"],
            "formula": "C2H6O", "question": "Qexample/question.md",
            "question_path": str(folder / "question.md"),
            "question_sha256": sha(folder / "question.md"),
            "input_sha256": {m: sha(folder / f"{m}.txt") for m in ("ir", "raman")}}
    (source / "selection.json").write_text(json.dumps({"tasks": [task]}))
    (source / "evaluator_only").mkdir()
    (source / "evaluator_only/answers.json").write_text(json.dumps([answer]))
    output = tmp_path / "single"
    build([source], output, modality)
    result = output / "agent/Qexample"
    assert {p.name for p in result.iterdir()} == {"question.md", f"{modality}.txt"}
    assert (result / f"{modality}.txt").read_bytes() == (folder / f"{modality}.txt").read_bytes()
    prompt = (result / "question.md").read_text()
    assert not re.search(rf"\b{other}\b", prompt, re.IGNORECASE)
    assert "C2H6O" in prompt and "CCO" not in prompt
    assert ("KBr pellet" if modality == "ir" else "solid powder") in prompt
    frozen = json.loads((output / "selection.json").read_text())
    assert frozen["tasks"][0]["modalities"] == [modality]
    assert set(frozen["tasks"][0]["input_sha256"]) == {modality}
    private = json.loads((output / "evaluator_only/answers.json").read_text())
    assert set(private[0]["metadata"]) == {modality}
    with pytest.raises(FileExistsError):
        build([source], output, modality)


def test_invalid_modality_is_rejected():
    with pytest.raises(ValueError):
        question_text({}, "both")
