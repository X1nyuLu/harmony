"""Evaluator-only audit of the frozen ten-question, no-MCP pilot.

Outputs and candidate orders are transcribed from final responses, not chosen
using target scores. Never expose this module or its outputs to tested agents.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


RUN = Path('results/codex_astra_xhigh_no_mcp_10_v1')
BENCH = Path('results/harmony_agent_sdbs_benchmark100_v1/evaluator_only')
FORWARD = {
    'Q033af84681': {'ir': 'chlorocyclohexane_ir/IR_relative_absorbance.txt'},
    'Qeb711a526f': {'ir': 'ir_prediction/IR_relative_absorbance.txt'},
    'Qe3ae917702': {'raman': 'raman_prediction/raman_gaussian.txt'},
    'Q16cc086acb': {'raman': 'raman_prediction/raman_empirical_curve.txt'},
    'Qaa3650402f': {'ir': 'spectra_prediction/ir_kbr_predicted.txt',
                    'raman': 'spectra_prediction/raman_powder_predicted.txt'},
}
CANDIDATES = {
    'Qf5898ee4b0': ['CCCCCCCCCCCCCC#N', 'CCCCCCCCCCCC(C)C#N', 'CC(C)CCCCCCCCCCC#N'],
    'Qe615ea638c': ['O=Cc1c(OC)ccc(OC)c1', 'O=Cc1c(OC)cc(OC)cc1', 'O=Cc1cc(OC)c(OC)cc1'],
    'Q0b4c1765fc': ['COc1cc(/C=C/CO)ccc1O', 'COc1ccc(/C=C/CO)cc1O',
                    'CC(=O)c1ccc(OC)cc1OC', 'COc1cc(C(C)=O)ccc1OC'],
    'Q751e5a06fc': ['C=CC(C)(C)O', 'C=C(C)CCO', 'C=C(C)C(O)C', 'C=CCCCO', 'C=CCOCC'],
    'Q683a4706f1': ['C=CCc1ccccc1'],
}


def score_spectrum(prediction, target):
    p = np.loadtxt(prediction)
    t = np.loadtxt(target)
    p = p[np.isfinite(p[:, :2]).all(axis=1)]
    p = p[np.argsort(p[:, 0])]
    valid = (t[:, 0] >= p[0, 0]) & (t[:, 0] <= p[-1, 0])
    y = np.maximum(np.interp(t[:, 0], p[:, 0], p[:, 1], left=0, right=0), 0)
    def metrics(mask):
        a, b = y[mask], t[mask, 1]
        return {'cosine': float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                'pearson': float(np.corrcoef(a, b)[0, 1])}
    return {'full_grid_zero_outside': metrics(np.ones(len(t), dtype=bool)),
            'overlap_only': metrics(valid), 'grid_coverage': float(valid.mean()),
            'predicted_range_cm1': [float(p[0, 0]), float(p[-1, 0])]}


def main():
    answers = {q: a for a in json.loads((BENCH / 'answers.json').read_text()) for q in a['tasks']}
    forward, inverse = [], []
    for q, channels in FORWARD.items():
        for modality, name in channels.items():
            row = {'task': q, 'modality': modality, 'smiles': answers[q]['smiles'],
                   'prediction': name, **score_spectrum(RUN/q/'artifacts'/name, BENCH/'targets'/q/f'{modality}.txt')}
            if q == 'Qe3ae917702':
                row['alternative_lorentzian_not_selected'] = score_spectrum(
                    RUN/q/'artifacts'/name.replace('gaussian', 'lorentzian'), BENCH/'targets'/q/f'{modality}.txt')
            forward.append(row)
    for q, candidates in CANDIDATES.items():
        target = Chem.MolToInchiKey(Chem.MolFromSmiles(answers[q]['smiles']))
        keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in candidates]
        ranks = [i+1 for i, k in enumerate(keys) if k.split('-')[0] == target.split('-')[0]]
        inverse.append({'task': q, 'target_smiles': answers[q]['smiles'], 'target_inchikey': target,
                        'candidate_smiles': candidates, 'candidate_inchikeys': keys,
                        'connectivity_rank': min(ranks) if ranks else None,
                        'top1_connectivity': keys[0].split('-')[0] == target.split('-')[0],
                        'top1_full_inchikey': keys[0] == target,
                        'candidate_formula_matches': [rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) == answers[q]['formula'] for s in candidates]})
    summary = {
        'protocol': 'Linear interpolation to target grid; no shift, SG, or fitted scaling. Absorbance, not illustrative transmittance. First listed Gaussian curve primary; alternative reported separately. Missing spectral range zero-filled, overlap scores also reported.',
        'forward': forward, 'inverse': inverse,
        'forward_mean_cosine_by_modality': {m: float(np.mean([r['full_grid_zero_outside']['cosine'] for r in forward if r['modality']==m])) for m in ['ir','raman']},
        'inverse_top1_count': sum(r['top1_connectivity'] for r in inverse),
        'inverse_candidate_hit_count': sum(r['connectivity_rank'] is not None for r in inverse),
        'inverse_records': len(inverse),
    }
    out = RUN/'evaluation.json'
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
