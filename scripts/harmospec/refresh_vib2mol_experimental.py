#!/usr/bin/env python3
"""Replace unambiguously matched spectra, preserving legacy Vib2Mol sampling.

No deletion, duplication, resplitting or source writes. Ambiguous/unmatched
observations retain their legacy spectrum. Missing masks are never imputed.
"""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import sys
import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.build_pseudo_experimental import records, Writer


def canonical(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f'Invalid SMILES {smi}')
    return Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('datasets/harmospec-v3'))
    p.add_argument('--legacy-root', type=Path, default=Path('../vib2mol-v1/datasets/vibench'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; refusing overwrite')
    lookup = defaultdict(list)
    for split in ('train','val','test'):
        for i,r in records(args.source/f'{split}.lmdb'):
            lookup[r['source'],r['modality'],canonical(r['canonical_smiles'])].append((split,i,r))
    args.output.mkdir(parents=True)
    for dataset in ('nist','sdbs'):
        name = dataset + '_harmospec_refresh'
        counts, audit, overlaps = Counter(), [], Counter()
        for split in ('train','eval','test'):
            writer = Writer(args.output,name,split)
            try:
                for i, old in records(args.legacy_root/dataset/f'{dataset}_{split}.lmdb'):
                    out = dict(old)
                    out['legacy_dataset'] = dataset
                    out['legacy_split'] = split
                    out['legacy_record_index'] = i
                    out['harmospec_refresh'] = {}
                    smi = canonical(old.get('norm_smiles') or old.get('smiles') or old['kekule_smiles'])
                    for modality in ('ir','raman'):
                        if modality not in old:
                            continue
                        candidates = lookup.get((dataset,modality,smi),[])
                        basis = 'unique_same_source_molecule_modality'
                        if dataset == 'sdbs' and old.get('filename'):
                            candidates = [x for x in candidates if str(x[2].get('source_record_id')) == str(old['filename'])]
                            basis = 'source_record_id_and_molecule_and_modality'
                        entry = dict(legacy_split=split,legacy_index=i,modality=modality,
                                     smiles=smi,candidate_count=len(candidates),match_basis=basis)
                        if len(candidates) != 1:
                            entry['status'] = 'unmatched_kept' if not candidates else 'ambiguous_kept'
                            entry['candidate_ids'] = [x[2]['experimental_id'] for x in candidates]
                        else:
                            source_split,index,new = candidates[0]
                            spectrum=np.asarray(new['experimental_spectrum']).reshape(-1)
                            mask=np.asarray(new['valid_mask'],dtype=bool).reshape(-1)
                            if spectrum.shape != (1024,) or mask.shape != (1024,) or not mask.any() or not np.isfinite(spectrum[mask]).all():
                                raise ValueError(f'Invalid cleaned record {source_split}:{index}')
                            out[modality] = spectrum.copy()
                            out[f'{modality}_valid_mask'] = mask.copy()
                            # Preserve complete scientific metadata and source provenance separately
                            # for each modality; do not pretend paired measurements share conditions.
                            out[f'{modality}_harmospec_record'] = dict(new)
                            entry.update(status='replaced',experimental_id=new['experimental_id'],
                                         harmospec_split=source_split,harmospec_index=index,
                                         full_coverage=bool(mask.all()),
                                         legacy_cosine=float(np.dot(np.asarray(old[modality]).reshape(-1)[mask],spectrum[mask]) /
                                             max(np.linalg.norm(np.asarray(old[modality]).reshape(-1)[mask])*np.linalg.norm(spectrum[mask]),1e-20)))
                            overlaps[f'{split}<-{source_split}']+=1
                            if not mask.all():
                                counts['replaced_partial_coverage']+=1
                        counts[f'{modality}/{entry["status"]}']+=1
                        out['harmospec_refresh'][modality]=entry
                        audit.append(entry)
                    assert writer.n == i
                    writer.add(out)
                    counts[f'{split}/records']+=1
            finally:
                writer.close()
        manifest=dict(dataset=name,legacy=str((args.legacy_root/dataset).resolve()),
            cleaned_source=str(args.source.resolve()),counts=dict(counts),split_crosswalk=dict(overlaps),
            preserves_legacy_record_indices=True,preserves_legacy_splits_and_sampling=True,
            caveats=['Unmatched and ambiguous spectra retained, NOT all spectra refreshed.',
                     'NIST molecule-level unique match does not establish identical experimental conditions.',
                     'Existing Vib2Mol ignores valid masks; partial-coverage replacements require mask-aware training.',
                     'Legacy test molecules may occur in HarmoNet training; do not use prior HarmoSpec leakage audit for this split.'])
        (args.output/name/'refresh_manifest.json').write_text(json.dumps(manifest,indent=2))
        (args.output/name/'refresh_audit.json').write_text(json.dumps(audit,indent=2))
        print(json.dumps(manifest,indent=2),flush=True)


if __name__ == '__main__':
    main()
