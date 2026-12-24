"""Export the fixed real-peptide cohort as answer-free Raman-only questions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from harmony_mcp.build_inverse_benchmark import frozen_selection
from scripts.peptide.fixed_workflow import ROOT, dump, read_test
from scripts.peptide.bleu_projection import canonical


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed-dir', type=Path, default=ROOT/'results/peptide_fixed/no_formula_v1')
    parser.add_argument('--output', type=Path, default=ROOT/'results/peptide_agent_benchmark15_v1')
    parser.add_argument('--with-formula', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = json.loads((args.fixed_dir/'tasks.json').read_text())
    observed = np.load(args.fixed_dir/'observed.npz')
    tasks, answers = [], []
    formula_by_identity = {canonical(r['kekule_smiles']):r['formula'] for r in read_test()}
    for row in rows:
        i = row['index']
        identifier = 'Q'+hashlib.sha256(f'peptide-inverse-v1:{i}'.encode()).hexdigest()[:12]
        folder = args.output/'agent'/identifier
        folder.mkdir(parents=True)
        # Keep original grid positions: absent regions are not zero-intensity evidence.
        grid = np.linspace(400, 4000, 1024)
        mask = observed['mask'][i].astype(bool)
        np.savetxt(folder/'raman.txt', np.column_stack([grid[mask], observed['raman'][i][mask]]),
                   fmt='%.9g', header='wavenumber_cm-1 relative_Raman_intensity')
        question = (
            'Identify the most plausible peptide structure from the experimental Raman spectrum in '
            '`raman.txt`. The sample is a solid powder without an added matrix, measured with '
            '785 nm excitation. No molecular formula, residue composition or sequence length is provided. '
            'The file contains wavenumber in cm^-1 and relative intensity; omitted grid points are '
            'unmeasured, not zero intensity.\n\n'
            'Give your best candidate first, followed by up to nine alternatives if useful. '
            'For each, provide a SMILES string and, if identifiable, the N-to-C amino-acid sequence. '
            'Do not infer L/D stereochemistry from these data. Briefly explain the spectral evidence '
            'and uncertainty. Make a best-effort proposal even if the spectrum does not uniquely '
            'determine the sequence; do not describe a guess as experimentally established. '
            'Use only the supplied spectrum and your own reasoning or local numerical analysis. '
            'Do not access the internet, other benchmark records, reference answers or pretrained '
            'spectroscopy models.\n')
        if args.with_formula:
            formula = formula_by_identity[row['target']]
            question = question.replace('No molecular formula, residue composition or sequence length is provided. ',
                f'The molecular formula is {formula}. Residue composition and sequence length are not provided. ')
            question += 'Every proposed structure must match the supplied molecular formula.\n'
        (folder/'question.md').write_text(question)
        tasks.append(dict(task_id=identifier, task_type='structure_proposal', modalities=['raman'],
                          question=f'{identifier}/question.md', question_path=str((folder/'question.md').resolve()),
                          question_sha256=sha(folder/'question.md'), input_sha256={'raman':sha(folder/'raman.txt')}))
        answers.append(dict(task_id=identifier, fixed_index=i, target=row['target'], sequence=row['sequence'],
                            strict_cohort=row['sequence']!='GG'))
    dump(args.output/'agent/questions.json', tasks)
    dump(args.output/'evaluator_only/answers.json', answers)
    selection = frozen_selection(tasks, args.output, 624,
        'All 15 real peptide test records; Raman only; '+('formula supplied' if args.with_formula else 'no formula'))
    selection['identity_policy'] = 'non-isomeric molecular identity; report strict subset excluding GG'
    dump(args.output/'selection.json', selection)
    dump(args.output/'selection_smoke.json', {**selection, 'tasks':tasks[:1], 'unique_molecules':1})
    print(json.dumps({'questions':len(tasks), 'selection':str(args.output/'selection.json'), 'paid_calls':0}))


if __name__ == '__main__':
    main()
