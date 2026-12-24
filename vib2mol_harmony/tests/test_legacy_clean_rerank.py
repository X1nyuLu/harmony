import numpy as np
import json
from types import SimpleNamespace

from vib2mol_harmony.utils import target_identity
from vib2mol_harmony.legacy_clean_rerank import build_cohort
from vib2mol_harmony.legacy_sdbs_rerank import full_inchikey
from vib2mol_harmony.rerank import score_harmony


class ForwardStub:
    sg_window = 14
    sg_order = 3
    def __init__(self):
        self.calls = []
        self.force_sources = {}
        self.direct_failures = {}

    def harmonic(self, canonical):
        self.calls.append(canonical)
        self.force_sources[canonical] = "direct"
        return {"ir": np.array([1.0, 0.0]),
                "raman": np.array([0.0, 1.0])}

    def experimental(self, canonical, theory, metadata, available):
        assert available.tolist() == [False, True]
        return {"ir": np.array([1.0, 0.0])}


def test_single_candidate_needs_no_forward_score(tmp_path):
    forward = ForwardStub()
    rows = [
        {"metadata": {}, "spectrum": np.array([[0.0, 0.0], [1.0, 0.0]]),
         "modality_available": np.array([False, True])},
        {"metadata": {}, "spectrum": np.array([[0.0, 0.0], [1.0, 0.0]]),
         "modality_available": np.array([False, True])},
    ]
    predictions = [
        {"predictions": ["CCO"],
         "prediction_identities": [target_identity("CCO")]},
        {"predictions": ["CCO", "CCN"],
         "prediction_identities": [target_identity("CCO"),
                                   target_identity("CCN")]},
    ]
    scores, extra = score_harmony(
        forward, rows, predictions, tmp_path, skip_singletons=True
    )
    assert scores[0] == [None]
    assert scores[1][0] == 1.0
    assert scores[1][1] == 1.0
    assert forward.calls == ["CCO", "CCN"]
    assert not extra["failures"]


def test_sdbs_single_modality_keeps_only_requested_scoring_channel(tmp_path):
    (tmp_path / "test.jsonl").write_text(json.dumps({
        "index": 0, "filename": "908",
        "ir": {"match_status": "image_provenance_unique", "selected_metadata": {}},
        "raman": {"match_status": "image_provenance_unique", "selected_metadata": {}},
    }) + "\n")
    old = [{"filename": "908", "kekule_smiles": "CCO",
            "ir": np.ones(4), "raman": np.ones(4)}]
    candidates = [{"index": 0, "source_index": 0, "filename": "908",
                   "target_smiles": "CCO", "target_inchikey": full_inchikey("CCO"),
                   "predictions": ["CCO"], "prediction_inchikeys": [full_inchikey("CCO")]}]
    for modality, expected in (("ir", [False, True]), ("raman", [True, False])):
        args = SimpleNamespace(dataset="sdbs", metadata_dir=tmp_path,
                               input_modality=modality)
        _, rows, _, _ = build_cohort(args, candidates, old, [0])
        assert rows[0]["modality_available"].tolist() == expected


def test_nist_inferred_conditions_follow_source_index(monkeypatch, tmp_path):
    import vib2mol_harmony.legacy_clean_rerank as module
    import scripts.evaluation.nist_inferred_metadata as metadata
    old = [{"smiles": s, "kekule_smiles": s, "ir": np.ones(4)}
           for s in ("CCO", "CCN", "CCO.O")]
    cursor = [0, 2, 1]
    candidates = [{"index": i, "source_index": index, "target_smiles": old[index]["smiles"],
                   "target_inchikey": full_inchikey(old[index]["smiles"]), "predictions": []}
                  for i,index in enumerate(cursor)]
    conditions = {0: {"values": {"sample_phase": "gas"}, "match_status": "unique_spectrum_supported"},
                  1: {"values": {"sample_phase": "unknown"}, "match_status": "unresolved"}}
    monkeypatch.setattr(module, "heldout_nist_indices", lambda path: {0, 1})
    monkeypatch.setattr(metadata, "load_conditions", lambda *args: conditions)
    args = SimpleNamespace(dataset="nist", joint_test=tmp_path / "joint.lmdb",
                           nist_metadata_sidecar=tmp_path / "test.jsonl")
    _, rows, chosen, statuses = build_cohort(args, candidates, old, cursor)
    assert [c["source_index"] for c in chosen] == [0, 1]
    assert rows[0]["metadata"]["ir"] == {"sample_phase": "gas"}
    assert rows[1]["metadata"]["ir"] == {"sample_phase": "unknown"}
    assert statuses["ir"] == {"unique_spectrum_supported": 1, "unresolved": 1}
    assert all(r["modality_available"].tolist() == [False, True] for r in rows)
