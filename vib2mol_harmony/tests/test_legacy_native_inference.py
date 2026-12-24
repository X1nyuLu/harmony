"""CPU tests of passive observation of the actual neighboring v1 rerank code."""

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem

from vib2mol_harmony.legacy_native_inference import native_generation, native_matching
from vib2mol_harmony.legacy_sdbs_rerank import full_inchikey, matching_record_outputs


class DatasetStub:
    def __init__(self, raman, ir, formula, smiles):
        self.rows = [dict(raman=r, ir=i, formula=f, smiles=s)
                     for r, i, f, s in zip(raman, ir, formula, smiles)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class MatcherStub:
    def __init__(self):
        self.calls = []

    def eval(self):
        return self

    def matching(self, data, raman_only=False, ir_only=False):
        assert "raman" not in data and "formula" in data
        assert not raman_only and not ir_only
        self.calls.append(list(data["smiles"]))
        # The first record has ties, the last record has a clear winner.
        return torch.tensor([
            [0.0, 2.0 if int(ir[0]) == 3 and s == "COC" else 0.0]
            for s, ir in zip(data["smiles"], data["ir"])
        ])


def native_module():
    path = Path(__file__).resolve().parents[3] / "vib2mol-v1/scripts/infer_lm.py"
    if not path.is_file():
        pytest.skip("Neighboring Vib2Mol-v1 implementation is unavailable")
    names = {"canonicalize_smiles", "is_valid_smiles", "valid_smiles_rate",
             "check_beam_mols_topk", "evaluate_topk", "rerank"}
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    module = ModuleType("native_rerank_cpu_test")
    module.__dict__.update(
        torch=torch, pd=pd, np=np, Chem=Chem, TestDataset=DatasetStub,
        TestCollator=lambda device, **kwargs: lambda rows: {
            key: [row[key] for row in rows] for key in rows[0]},
        progress_bar=lambda iterable, *args, **kwargs: iterable,
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
         module.__dict__)
    return module


def test_observation_matches_native_padding_ties_and_empty_candidates(monkeypatch):
    module = native_module()
    pools = [["CCO", "COC", "C(C)O"], [], ["CCO"], ["CCO", "COC"]]
    frame = pd.DataFrame([
        dict(ir=np.full(4, i), raman=np.zeros(4), formula="C2H6O", kekule_smiles="CCO")
        for i in range(4)
    ])
    batch_sizes = []
    original_loader = torch.utils.data.DataLoader

    def loader(*args, **kwargs):
        batch_sizes.append(kwargs["batch_size"])
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(torch.utils.data, "DataLoader", loader)
    original_evaluate = module.evaluate_topk
    native_orders = []

    def capture(predictions, targets, topk_values, *args, **kwargs):
        native_orders.extend([list(row) for row in predictions])
        return original_evaluate(predictions, targets, topk_values, *args, **kwargs)

    module.evaluate_topk = capture
    baseline = MatcherStub()
    expected_metrics = module.rerank(
        baseline, pools, frame, 5, ["ir"], torch.device("cpu"), True)
    module.evaluate_topk = original_evaluate
    observed = MatcherStub()
    metrics, rankings = native_matching(
        module, observed, pools, frame, torch.device("cpu"), 5, spectral_types=["ir"])
    assert metrics == expected_metrics
    assert [[s for s, _ in pool] for pool in rankings] == [
        [s for s in row if s != "*"] for row in native_orders]
    assert baseline.calls == observed.calls
    assert len(observed.calls) == 1 and len(observed.calls[0]) == 20
    assert batch_sizes == [160, 160]
    assert rankings[1] == [] and rankings[3][0][0] == "COC"
    assert "matching" not in vars(observed)
    assert module.evaluate_topk is original_evaluate
    assert pools[0] == ["CCO", "COC", "C(C)O"]
    candidates = [dict(index=i, source_index=i, filename=str(i), target_smiles="CCO",
                       target_inchikey=full_inchikey("CCO")) for i in range(4)]
    details = matching_record_outputs(candidates, rankings, metrics)
    assert np.mean([row["matching_correct"] for row in details]) == metrics["top-1"]
    with pytest.raises(ValueError, match="disagree"):
        matching_record_outputs(candidates, rankings, {"top-1": 0.123})


def test_matching_restores_hooks_after_native_failure():
    module = native_module()
    original_evaluate = module.evaluate_topk

    def fail(**kwargs):
        raise RuntimeError("native failure")

    module.rerank = fail
    model = MatcherStub()
    with pytest.raises(RuntimeError, match="native failure"):
        native_matching(module, model, [[]], pd.DataFrame(), "cpu", 5,
                        spectral_types=["ir"])
    assert "matching" not in vars(model)
    assert module.evaluate_topk is original_evaluate


def test_generation_preserves_defaults_and_restores_sweep_hooks():
    class GeneratorStub:
        def beam_infer_lm(self, data, **kwargs):
            return kwargs

    model = GeneratorStub()
    iterator = lambda transaction: iter(range(4))
    opener = lambda path, **kwargs: path
    module = SimpleNamespace(
        iter_lmdb_records=iterator, lmdb=SimpleNamespace(open=opener),
        torch=torch, TestDataset=DatasetStub,
    )
    original_loader = torch.utils.data.DataLoader
    expected = ([[]], pd.DataFrame(), {"Greedy Decoding": {"top-1": 0.0}})

    def generation(**kwargs):
        assert kwargs == dict(model=model, ds="nist", spectral_types=["ir"],
                              device="cpu", beam_size=10, use_formula=True,
                              ir_only=False, raman_only=False)
        assert module.iter_lmdb_records is iterator
        assert module.lmdb.open is opener
        assert torch.utils.data.DataLoader is original_loader
        assert "beam_infer_lm" not in vars(model)
        return expected

    module.molecular_generation = generation
    assert native_generation(module, model, "nist", "cpu", 10) is expected

    def sweep_failure(**kwargs):
        assert list(module.iter_lmdb_records(None)) == [0, 1]
        assert module.lmdb.open("datasets/nist_test.lmdb") == "datasets/nist_eval.lmdb"
        assert model.beam_infer_lm({}, temperature=3.5)["temperature"] == 2.0
        assert torch.utils.data.DataLoader is not original_loader
        raise RuntimeError("sweep failure")

    module.molecular_generation = sweep_failure
    with pytest.raises(RuntimeError, match="sweep failure"):
        native_generation(module, model, "nist", "cpu", 10,
                          temperature=2.0, batch_size=8, split="eval", limit=2)
    assert module.iter_lmdb_records is iterator and module.lmdb.open is opener
    assert torch.utils.data.DataLoader is original_loader
    assert "beam_infer_lm" not in vars(model)
