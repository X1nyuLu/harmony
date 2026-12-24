#!/usr/bin/env python3
"""Re-extract VB-Mols Gaussian archive tensors and render HarmoNet inputs.

Original VB-Mols spectra are never used as a fallback. Missing/ambiguous logs,
identity mismatches and parsing failures are explicitly reported.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.build_pseudo_experimental import records, Writer, identity, normalize, file_hash

HPC = Path('datasets/gaussian')


def extract(path, smiles):
    import torch
    from utils.g16_vibration import parse_g16_frequency_log, _last_archive
    from pred_spectrum import lorenz_broadening, get_raman_intensity
    text = path.read_text(errors='replace')
    if text.rfind('Normal termination of Gaussian') < 0 or text.rfind('Error termination') > text.rfind('Normal termination of Gaussian'):
        raise ValueError('Gaussian normal termination not confirmed')
    values = parse_g16_frequency_log(path, frequency_scale=.965)
    values['archive_header'] = _last_archive(text)[0]
    expected = Counter(a.GetAtomicNum() for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms())
    if expected != Counter(values['atomic_numbers'].tolist()):
        raise ValueError('Gaussian elemental composition disagrees with source SMILES')
    freq = torch.as_tensor(values['mode_frequency'])
    keep = torch.isfinite(freq) & (freq > 0)
    grid = torch.linspace(400,4000,1024)
    ir = lorenz_broadening(freq[keep],torch.as_tensor(values['mode_ir_intensity'])[keep],grid,sigma=20.)
    ri = get_raman_intensity(freq[keep],torch.as_tensor(values['mode_raman_activity'])[keep],init_wl=532.)
    raman = lorenz_broadening(freq[keep],ri,grid,sigma=12.)
    return values,dict(ir=normalize(ir.numpy()),raman=normalize(raman.numpy())),int((~keep).sum())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-root',type=Path,default=Path('../vib2mol-v1/datasets/vibench/mols'))
    p.add_argument('--hpc-root',type=Path,default=HPC)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit-molecules',type=int)
    p.add_argument('--max-records',type=int,help='Optional scan cap for diagnostic runs, including failures')
    p.add_argument('--save-tensors',action='store_true',help='Also save extracted Hessian/response tensors and modes as per-log NPZ')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--families',nargs='+',default=['qm9','zinc_v1'],choices=['qm9','zinc_v1','zinc_v2'],
                   help='VB-Mols source families; zinc_v2 is opt-in and has a very large label dictionary')
    args=p.parse_args()
    if args.output.exists():p.error('Output exists; choose a new directory')
    if args.limit_molecules is not None and args.limit_molecules < 1:p.error('limit must be positive')
    import torch
    torch.set_num_threads(args.threads)
    # Use source label dictionaries, not only filenames, to validate identities.
    index=defaultdict(list)
    for family in args.families:
        root=args.hpc_root/family
        print(f'Indexing Gaussian logs: {family}',flush=True)
        labels=json.loads((root/f'{family}_label.json').read_text())
        for name,smi in labels.items():
            index[Path(str(name)).stem].append((root/f'{family}_log'/f'{Path(str(name)).stem}.log',smi))
    args.output.mkdir(parents=True)
    if args.save_tensors:(args.output/'tensors').mkdir()
    counts=Counter()
    failures=[]
    try:
        for old_split,new_split in [('train','train'),('eval','val'),('test','test')]:
            writer=Writer(args.output,'.prepared',new_split)
            try:
                if (not args.limit_molecules or counts['extracted']<args.limit_molecules) and (not args.max_records or counts['scanned']<args.max_records):
                    for i,record in records(args.legacy_root/f'mols_{old_split}.lmdb'):
                        counts['scanned']+=1
                        try:
                            smi=record.get('smiles') or record['kekule_smiles']
                            name=Path(record['filename']).stem
                            candidates=[(path,label) for path,label in index.get(name,[]) if path.is_file() and identity(label)==identity(smi)]
                            if len(candidates)!=1:
                                raise ValueError(f'Expected one identity-verified log, found {len(candidates)}')
                            path,_=candidates[0]
                            values,theory,omitted=extract(path,smi)
                            sha=file_hash(path)
                            if args.save_tensors:
                                np.savez_compressed(args.output/'tensors'/f'{sha}.npz',**{k:v for k,v in values.items() if isinstance(v,np.ndarray)})
                            writer.add(dict(canonical_smiles=smi,**theory,omitted_modes=omitted,
                                g16_provenance=dict(log=str(path.resolve()),sha256=sha,legacy_split=old_split,legacy_index=i,
                                    filename=name,identity_check='label connectivity plus archive elemental composition',
                                    archive_header=values['archive_header'],
                                    reconstruction='Gaussian archive Hessian/DipoleDeriv/PolarDeriv; rigid-projected modes')))
                            counts['extracted']+=1
                        except Exception as exc:
                            counts['failed']+=1
                            failures.append(dict(split=old_split,index=i,filename=record.get('filename'),error=str(exc)))
                        if counts['scanned']%100==0:print(json.dumps(dict(counts)),flush=True)
                        if args.limit_molecules and counts['extracted']>=args.limit_molecules:break
                        if args.max_records and counts['scanned']>=args.max_records:break
            finally:
                writer.close()
            os.rename(args.output/'.prepared'/f'.prepared_{new_split}.lmdb',args.output/f'{new_split}.lmdb')
    finally:
        (args.output/'failures.json').write_text(json.dumps(failures,indent=2))
    manifest=dict(schema='vbmols-g16-harmonic-v1',counts=dict(counts),limit=args.limit_molecules,max_records=args.max_records,
        source=str(args.legacy_root.resolve()),hpc_root=str(args.hpc_root.resolve()),
        families=args.families,
        grid=[400,4000,1024],frequency_scale=.965,ir_sigma=20,raman_sigma=12,raman_wavelength_nm=532,
        saved_tensors=args.save_tensors,script_sha256=file_hash(__file__),
        warning='QC failures excluded explicitly; no fallback to legacy broadened spectra. Gaussian theory level must be considered for domain shift.')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
