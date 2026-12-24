import json

import pytest

from scripts.evaluation.audit_nist_metadata import audit_calls, normalize_condition


def test_unknown_is_not_none_and_missing_is_unknown():
    unknown = normalize_condition({})
    no_medium = normalize_condition({"ir": {"matrix_high": "none", "matrix_low": "none"}})
    assert unknown["matrix_high"] == "unknown"
    assert unknown != no_medium
    assert normalize_condition({"ir": {}}) == unknown
    with pytest.raises(ValueError):
        normalize_condition({"sample_phase": None})
    with pytest.raises(ValueError):
        normalize_condition({"matrix_boundary_cm1": True})


def fixture(tmp_path):
    identifier = "a" * 32
    folder = tmp_path / identifier
    folder.mkdir()
    metadata = {"ir": {"sample_phase": "solid", "preparation": "split_mull",
                      "matrix_high": "fluorolube", "matrix_low": "nujol", "matrix_boundary_cm1": 1330}}
    request = {"metadata": metadata, "observed": {"ir": {}},
               "input_provenance": {"ir": {"sha256": "expected"}}}
    (folder / "request.json").write_text(json.dumps(request))
    event = {"type": "item.completed", "item": {"type": "mcp_tool_call",
             "tool": "submit_candidate_verification", "arguments": {"metadata": metadata},
             "result": {"content": [{"type": "text", "text": json.dumps({"job_id": identifier})}]}}}
    return event, request, folder, normalize_condition(metadata)


def test_actual_request_and_arguments_must_both_match(tmp_path):
    event, request, folder, expected = fixture(tmp_path)
    count, errors = audit_calls([event], expected, tmp_path, "expected")
    assert count == 1 and errors == []
    request["metadata"]["ir"]["matrix_boundary_cm1"] = 1300
    (folder / "request.json").write_text(json.dumps(request))
    _, errors = audit_calls([event], expected, tmp_path, "expected")
    assert any(e.get("stage") == "worker_request" for e in errors)


def test_swapped_media_and_guessed_phase_are_detected(tmp_path):
    event, _, _, expected = fixture(tmp_path)
    event["item"]["arguments"]["metadata"]["ir"]["matrix_high"] = "nujol"
    _, errors = audit_calls([event], expected, tmp_path, "expected")
    assert any(e.get("stage") == "agent_arguments" for e in errors)
    expected["sample_phase"] = "unknown"
    _, errors = audit_calls([event], expected, tmp_path, "expected")
    assert any(e.get("stage") == "agent_arguments" for e in errors)


def test_wrong_spectrum_or_missing_job_cannot_pass(tmp_path):
    event, _, folder, expected = fixture(tmp_path)
    _, errors = audit_calls([event], expected, tmp_path, "different")
    assert any(e.get("error") == "Verification input spectrum differs" for e in errors)
    (folder / "request.json").unlink()
    _, errors = audit_calls([event], expected, tmp_path, "expected")
    assert errors
