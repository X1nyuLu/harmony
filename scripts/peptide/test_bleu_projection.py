import json
import math

import numpy as np
from rdkit import Chem

from scripts.peptide.bleu_projection import (
    Projector, canonical, grams, is_peptide, tokens, unique_valid,
)


def test_recognizer():
    for sequence in ('GG', 'PQ', 'CN', 'WWWW', 'ACDEF'):
        assert is_peptide(Chem.MolToSmiles(Chem.MolFromSequence(sequence)))
    for smiles in ('CCO', 'CC(=O)NCC', '*', 'NC(CC(=O)O)C(=O)O', 'CC('):
        assert not is_peptide(smiles)


def test_projection_and_exact_bleu(tmp_path):
    rows = [dict(sequence=s, smiles=canonical(Chem.MolToSmiles(Chem.MolFromSequence(s))))
            for s in ('GG', 'CF', 'PQ')]
    path = tmp_path/'library.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    projector = Projector(path)
    assert not projector.project(rows[1]['smiles'])['replaced']
    assert not projector.project(Chem.MolToSmiles(Chem.MolFromSequence('ACDEF')))['replaced']
    for query in ('NC(CS)C(=O)NC(CC1=CC=CC=C1', 'CCO'):
        result = projector.project(query)
        assert result['replaced'] and is_peptide(result['smiles'])
        hypothesis = tokens(canonical(query) or query)
        scores = []
        for row in rows:
            reference = tokens(row['smiles'])
            score = min(0., 1-len(reference)/len(hypothesis))
            for n in range(1, 5):
                h, r = grams(hypothesis, n), grams(reference, n)
                score += .25*math.log((sum((h & r).values())+1)/(sum(h.values())+1))
            scores.append(math.exp(score))
        assert result['smiles'] == rows[int(np.argmax(scores))]['smiles']
        assert np.isclose(result['bleu'], max(scores))
    assert projector.project('')['error'] == 'empty hypothesis'
    assert unique_valid(['CCO', 'OCC', '*']) == ['CCO']
