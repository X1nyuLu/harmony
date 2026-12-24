"""Partition and CLI contract checks; no GPU or model training required."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.peptide import cross_validation as cv


def synthetic_records():
    return [dict(identity=f"{length}:{i}", sequence_length=length)
            for length, count in ((1, 19), (2, 25), (3, 22), (4, 13), (5, 10),
                                  (6, 7), (7, 2), (8, 7), (9, 5), (10, 1))
            for i in range(count)]


def test_folds_are_disjoint_stratified_and_exhaustive():
    records = synthetic_records()
    folds = cv.freeze_folds(records)
    assert folds == cv.freeze_folds(records)
    seen = []
    for groups in folds:
        train, val, test = map(set, (groups['train'], groups['val'], groups['test']))
        assert (len(train), len(val), len(test)) == (93, 6, 12)
        assert not train & val and not train & test and not val & test
        assert len(train | val | test) == 111
        assert sum(records[i]['sequence_length'] == 2 for i in test) == 5
        assert {records[i]['sequence_length'] for i in val} == {2, 3, 4}
        assert all(i in train for i, r in enumerate(records) if r['sequence_length'] not in (2, 3, 4))
        seen.extend(test)
    assert len(seen) == len(set(seen)) == 60


def test_duplicate_molecule_is_rejected():
    records = synthetic_records()
    records[20]['identity'] = records[19]['identity']
    with pytest.raises(ValueError, match='Duplicate molecular identity'):
        cv.freeze_folds(records)


def test_cache_rejects_unconverged_and_changed_pipeline(tmp_path):
    path = tmp_path / 'cache.npz'
    data = dict(signature=np.array('sig'), canonical_smiles=np.array('CC'), valid=np.array(True),
                optimization_converged=np.array(True), optimization_final_fmax_eV_A=np.array(.01),
                ir=np.ones(1024), raman=np.ones(1024))
    np.savez(path, **data)
    assert cv.valid_cache(path, 'sig', 'CC')
    assert not cv.valid_cache(path, 'different', 'CC')
    assert not cv.valid_cache(path, 'sig', 'CCC')
    data['optimization_final_fmax_eV_A'] = np.array(.03)
    np.savez(path, **data)
    assert not cv.valid_cache(path, 'sig', 'CC')


def test_native_fullml_command_matches_frozen_signature(monkeypatch):
    # Integration test against the frozen local preparation, when present.
    work = cv.ROOT / 'datasets/peptide-raman-cv5-v1'
    if not (work / 'build.json').exists():
        pytest.skip('local preparation not available')
    from scripts.harmospec import build_full_ml_dataset as builder
    commands = []
    monkeypatch.setattr(cv, 'run', lambda command, print_only=False: commands.append(list(map(str, command))))
    args = SimpleNamespace(name=work.name, device='cuda:0', assemble_only=False, print_only=True)
    cv.full_ml(args)
    monkeypatch.setattr('sys.argv', commands[0][1:])
    parsed = builder.parse_args()
    expected = json.loads((work / 'build.json').read_text())['stage_a']
    assert builder.pipeline_signature(parsed) == expected
    cache = work.with_name(work.name + '-cache') / 'pipeline_signature.json'
    assert cache.read_text() == json.dumps(expected, indent=2, sort_keys=True) + '\n'
