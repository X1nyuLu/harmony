"""Revised questions must never inherit old answers; unchanged tasks may reuse them."""
import json
import sys

import pytest

from scripts.evaluation.expand_codex_batch import main
from scripts.evaluation.nist_inferred_metadata import file_sha256


def test_revised_benchmark_reuses_only_identical_completed_tasks(tmp_path, monkeypatch):
    source = tmp_path / "old_run"
    source.mkdir()
    old, new = [], []
    for identifier in ("Qsame", "Qchanged"):
        folder = source / identifier
        folder.mkdir()
        (folder / "question.md").write_text("Old question")
        (folder / "ir.txt").write_text("400 0\n500 1\n")
        (folder / "response.txt").write_text("old answer")
        task = {"task_id": identifier, "question_path": str(folder / "question.md"),
                "question_sha256": file_sha256(folder / "question.md"),
                "input_sha256": {"ir": file_sha256(folder / "ir.txt")}}
        old.append(task)
        target = tmp_path / "new_questions" / identifier
        target.mkdir(parents=True)
        (target / "question.md").write_text("New metadata question" if identifier == "Qchanged" else "Old question")
        (target / "ir.txt").write_bytes((folder / "ir.txt").read_bytes())
        new.append({**task, "question_path": str(target / "question.md"),
                    "question_sha256": file_sha256(target / "question.md")})
    protocol = {"model": "fixture-model", "reasoning_effort": "xhigh"}
    (source / "selection.json").write_text(json.dumps({**protocol, "tasks": old, "mcp": True,
        "backend_protocol": {"frozen": "unchanged"}}))
    (source / "status.json").write_text(json.dumps({t["task_id"]: {"status": "completed"} for t in old}))
    selection = tmp_path / "new_selection.json"
    selection.write_text(json.dumps({**protocol, "tasks": new, "metadata_annotation": {"new": True}}))
    output = tmp_path / "new_run"
    argv = ["expand", "--source-run", str(source), "--selection", str(selection), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="task differ"):
        main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", argv + ["--reuse-unchanged-only"])
    main()
    status = json.loads((output / "status.json").read_text())
    assert status["Qsame"]["status"] == "completed"
    assert status["Qchanged"]["status"] == "pending"
    assert (output / "Qsame/response.txt").read_text() == "old answer"
    assert not (output / "Qchanged").exists()
    saved = json.loads((output / "selection.json").read_text())
    assert saved["metadata_annotation"] == {"new": True}
    assert saved["backend_protocol"] == {"frozen": "unchanged"}
    assert saved["mcp"] is True
    assert (source / "Qchanged/response.txt").is_file()
