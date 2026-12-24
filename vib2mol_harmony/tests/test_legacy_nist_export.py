from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from vib2mol_harmony.legacy_nist_export import matching_metrics, matching_order
from vib2mol_harmony.legacy_sdbs_rerank import full_inchikey, merge


def test_matching_delegates_to_native_cli_and_supplies_unused_raman(monkeypatch):
    module = SimpleNamespace(pd=pd)
    cohort = [dict(ir=np.ones(4), formula="C2H6O", kekule_smiles="CCO")
              for _ in range(3)]
    pools = [["CCO", "COC"], [], ["CCO"]]
    expected = [[("COC", 0.9), ("CCO", 0.5)], [], [("CCO", 0.5)]]

    def native_stub(native_module, model, selected, frame, device, topk, **kwargs):
        assert native_module is module and selected is pools
        assert device == torch.device("cpu") and topk == 5
        assert kwargs == {"spectral_types": ["ir"]}
        assert all(np.array_equal(row, np.zeros(4)) for row in frame["raman"])
        return {}, expected

    monkeypatch.setattr("vib2mol_harmony.legacy_nist_export.native_matching", native_stub)
    assert matching_order(module, object(), cohort, pools, torch.device("cpu")) is expected
    with pytest.raises(ValueError, match="topk \\* 32"):
        matching_order(module, object(), cohort, pools, torch.device("cpu"), batch_size=64)


def test_matching_reports_original_and_clean_cohorts_separately():
    candidates = [dict(target_inchikey=full_inchikey("CCO"),
                       prediction_inchikeys=[full_inchikey("CCO"),
                                             full_inchikey("COC")]),
                  dict(target_inchikey=full_inchikey("COC"),
                       prediction_inchikeys=[])]
    rankings = [[("COC", 0.9), ("CCO", 0.5)], []]
    full = matching_metrics(candidates, rankings, [0, 1], topk=5)
    clean = matching_metrics(candidates, rankings, [0], topk=5)
    assert full["records"] == 2 and clean["records"] == 1
    assert full["top-1"] == clean["top-1"] == 0
    assert full["top-3"] == 0.5 and clean["top-3"] == 1
    assert full["formula_filtered_beam_top1"] == 0.5
    assert clean["formula_filtered_beam_top1"] == 1
    with pytest.raises(ValueError, match="Empty matching"):
        matching_metrics(candidates, rankings, [], topk=5)


def test_nist_checkpoint_union_preserves_identity_and_provenance(tmp_path):
    directories = [tmp_path / "epoch805", tmp_path / "epoch999"]
    for directory, predictions in zip(directories, (["COC"], ["CCO", "COC"])):
        directory.mkdir()
        row = dict(index=0, source_index=0, filename="0", formula="C2H6O",
                   target_smiles="CCO", target_inchikey=full_inchikey("CCO"),
                   predictions=predictions,
                   prediction_inchikeys=[full_inchikey(s) for s in predictions])
        manifest = dict(
            records=1, full_cohort=True, limit=None, legacy_test="nist_test.lmdb",
            legacy_test_sha256="same-test", generator_checkpoint=directory.name,
            generator_sha256=directory.name, beam_size=10, temperature=3.5,
            rerank_topk=5,
            record_order="legacy LMDB cursor order (lexicographic numeric string keys)",
            identity_policy="full InChIKey, matching legacy infer_lm.py",
            formula_policy="legacy generation and formula reject sampling",
        )
        (directory / "candidates.jsonl").write_text(json.dumps(row)+"\n")
        (directory / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "ensemble"
    merge(SimpleNamespace(candidates_dir=directories, max_candidates=None, output_dir=output))
    row = json.loads((output / "candidates.jsonl").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    assert row["predictions"] == ["COC", "CCO"]
    assert row["source_index"] == 0
    assert row["prediction_provenance"][0] == [dict(source=0, rank=1), dict(source=1, rank=2)]
    assert manifest["dataset"] == "nist"
    assert manifest["candidate_summary"]["oracle_all"] == 1
    assert [s["generator_checkpoint"] for s in manifest["source_pools"]] == ["epoch805", "epoch999"]
    assert manifest["legacy_matching_status"] == "not evaluated on the merged candidate pool"
