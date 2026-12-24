#!/usr/bin/env python3
"""Preserve HarmoSpec splits/records while attaching frozen atomic embeddings.

Only load trusted local LMDB/pickle files. No targets enter the embedding model.
Uni-Mol2 1.1B is an explicit dimensionality-matched adaptation, not a verified
identification of the encoder used by the Spec2Spec authors.
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import lmdb
import numpy as np
from tqdm import tqdm


def records(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            for i in range(pickle.loads(txn.get(b'length'))):
                yield i, pickle.loads(txn.get(str(i).encode()))
    finally:
        env.close()


def smiles_of(record):
    smiles = record.get('canonical_smiles') or record.get('smiles')
    if not smiles:
        raise ValueError('Record has no SMILES')
    return smiles


def cache_path(cache, smiles):
    return cache / (hashlib.sha256(smiles.encode()).hexdigest() + '.npy')


def validate(value, smiles):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] != 1536 or not np.isfinite(value).all():
        raise ValueError(f'Expected finite [atoms,1536] embedding for {smiles}, got {value.shape}')
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-ds', default='harmospec-v3')
    parser.add_argument('--output-ds', default='harmospec-v3-spec2spec')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--embedding-pkl', type=Path, help='Trusted SMILES -> [atoms,1536] dictionary')
    group.add_argument('--generate-unimol2', action='store_true')
    parser.add_argument('--cache-dir', type=Path, default=Path('datasets/spec2spec_atomic_cache'))
    parser.add_argument('--encoder-provenance', help='Required for imported embeddings: encoder/weights/geometry details')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cache-only', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    source = Path('datasets') / args.source_ds
    output = Path('datasets') / args.output_ds
    if source.resolve() == output.resolve() or (output.exists() and not args.cache_only):
        raise ValueError('Output must be a new dataset directory; original data are never overwritten')
    if args.embedding_pkl and not args.encoder_provenance:
        parser.error('--embedding-pkl requires --encoder-provenance')
    splits = ('train', 'val', 'test')
    smiles = sorted({smiles_of(r) for split in splits for _, r in records(source / f'{split}.lmdb')})
    provenance = {
        'encoder': args.encoder_provenance if args.embedding_pkl else 'Uni-Mol2 1.1B; remove_hs=False; SMILES-generated conformers',
        'encoder_is_verified_upstream': False,
        'embedding_sha256': file_sha256(args.embedding_pkl) if args.embedding_pkl else None,
        'context_dim': 1536,
    }
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.cache_dir / 'provenance.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != provenance:
        raise ValueError('Embedding provenance differs from cache; choose a new --cache-dir')
    manifest_path.write_text(json.dumps(provenance, indent=2))
    pending = []
    for smi in smiles:
        path = cache_path(args.cache_dir, smi)
        if path.exists():
            validate(np.load(path, allow_pickle=False), smi)
        else:
            pending.append(smi)
    print(json.dumps({'unique_molecules': len(smiles), 'pending_embeddings': len(pending)}), flush=True)
    encoder = None
    if pending and args.generate_unimol2:
        from unimol_tools import UniMolRepr
        if args.device != 'cpu' and not args.device.startswith('cuda:'):
            parser.error('--device must be cpu or cuda:N')
        encoder = UniMolRepr(model_name='unimolv2', model_size='1.1B',
                             remove_hs=False, batch_size=args.batch_size,
                             use_cuda=args.device != 'cpu', use_ddp=False,
                             use_gpu=args.device.split(':')[-1] if args.device != 'cpu' else '0')
    imported = None
    if pending and args.embedding_pkl:
        with args.embedding_pkl.open('rb') as handle:
            imported = pickle.load(handle)
    for start in tqdm(range(0, len(pending), args.batch_size), desc='Atomic embeddings'):
        batch = pending[start:start + args.batch_size]
        before = time.perf_counter()
        values = ([imported[smi] for smi in batch] if imported is not None else
                  encoder.get_repr(batch, return_atomic_reprs=True)['atomic_reprs'])
        if len(values) != len(batch):
            raise RuntimeError('Encoder dropped records; refusing to misalign molecules')
        for smi, value in zip(batch, values):
            path = cache_path(args.cache_dir, smi)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.save(handle, validate(value, smi), allow_pickle=False)
            os.replace(temporary, path)
        with (args.cache_dir / 'generation_times.jsonl').open('a') as handle:
            handle.write(json.dumps({'smiles': batch, 'seconds': time.perf_counter() - before,
                                     'scope': 'offline batched embedding generation/import, not deployment latency'}) + '\n')
    if args.cache_only:
        return
    # Completed split files are installed only after every record has been written.
    output.mkdir(parents=True)
    counts = {}
    for split in splits:
        tmp = output / f'{split}.lmdb.incomplete'
        env = lmdb.open(str(tmp), subdir=False, map_size=1 << 40)
        count = 0
        try:
            for i, record in tqdm(records(source / f'{split}.lmdb'), desc=split):
                embedding = validate(np.load(cache_path(args.cache_dir, smiles_of(record)), allow_pickle=False), smiles_of(record))
                record['spec2spec_embedding'] = embedding
                record['spec2spec_num_atoms'] = np.array([len(embedding)], dtype=np.int64)
                with env.begin(write=True) as txn:
                    txn.put(str(i).encode(), pickle.dumps(record))
                count += 1
            with env.begin(write=True) as txn:
                txn.put(b'length', pickle.dumps(count))
            env.sync()
        finally:
            env.close()
        os.replace(tmp, output / f'{split}.lmdb')
        counts[split] = count
    for name in ('metadata_schema.json', 'metadata_vocab.json', 'metadata_train_stats.json',
                 'metadata_schema_audit.csv', 'split_summary.json'):
        if (source / name).exists():
            shutil.copy2(source / name, output / name)
    (output / 'spec2spec_manifest.json').write_text(json.dumps({
        **provenance, 'source_ds': args.source_ds, 'records': counts,
        'upstream_commit': 'af5c5bdf3de1217eb52ea4f99f5b506ace0682ab',
        'preserves_record_indices': True, 'cache_dir': str(args.cache_dir.resolve()),
    }, indent=2))
    print(f'Dataset ready: {output}')


if __name__ == '__main__':
    main()
