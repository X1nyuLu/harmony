#!/usr/bin/env python3
"""Export audited real HarmoSpec records for separate IR/Raman inverse tasks.

Vib2Mol's current encoder cannot mask spectral bins. Export only complete
finite 1024-bin measurements; never fill missing measurements with zeros.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.build_pseudo_experimental import records, smiles_of, normalize, Writer, audit_experiment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('datasets/harmospec-v3'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prefix', default='harmospec_real')
    p.add_argument('--coverage', choices=('complete', 'all'), default='complete',
                   help='all preserves missing-bin masks; requires a mask-aware inverse model')
    args = p.parse_args()
    if args.output.exists():
        p.error('Choose a new output directory')
    _, audit = audit_experiment(args.source)
    args.output.mkdir(parents=True)
    writers = {(m,s): Writer(args.output, f'{args.prefix}_{m}', s)
               for m in ('ir','raman') for s in ('train','eval','test')}
    exclusions, counts = [], Counter()
    try:
        for split in ('train','val','test'):
            for index, record in records(args.source/f'{split}.lmdb'):
                modality = record['modality']
                raw = np.asarray(record['experimental_spectrum']).reshape(-1)
                mask = np.asarray(record['valid_mask'], dtype=bool).reshape(-1)
                if args.coverage == 'complete' and (raw.shape != (1024,) or mask.shape != (1024,) or not mask.all() or not np.isfinite(raw).all() or raw.max() <= 0):
                    exclusions.append(dict(split=split, index=index, experimental_id=record.get('experimental_id'),
                                           reason='incomplete, nonfinite or empty spectrum'))
                    continue
                smi = smiles_of(record)
                mol = Chem.MolFromSmiles(smi)
                out = dict(record)
                out.update(kekule_smiles=Chem.MolToSmiles(mol, kekuleSmiles=True), canonical_smiles=smi,
                           formula=rdMolDescriptors.CalcMolFormula(mol), source_record_index=index,
                           experimental_id=record.get('experimental_id'), source_split=split,
                           grid_cm1=[400,4000,1024], spectrum_source='real experimental',
                           requires_spectral_mask=not bool(mask.all()),
                           metadata={k:record.get(k) for k in ('sample_phase','preparation','matrix_high','matrix_low',
                               'matrix_boundary_cm1','metadata_availability','metadata_inferred')})
                out[modality] = raw.copy() if args.coverage == 'all' else normalize(raw)
                writers[modality,'eval' if split=='val' else split].add(out)
                counts[f'{split}/{modality}'] += 1
    finally:
        for w in writers.values():
            w.close()
    (args.output/'exclusions.json').write_text(json.dumps(exclusions,indent=2))
    manifest=dict(source=str(args.source.resolve()),audit=audit,counts=dict(counts),excluded_records=len(exclusions),
                  coverage=args.coverage, prefix=args.prefix,
                  policy='Original records preserved with Vib2Mol aliases; original molecule splits retained; separate modality tasks',
                  training_ready_for_current_loader=args.coverage == 'complete')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
