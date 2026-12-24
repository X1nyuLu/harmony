"""Train-only joint metadata sampling and reuse of paired harmonic caches."""
import hashlib
import json
import math
from collections import Counter
from rdkit import Chem, rdBase

FIELDS = ('sample_phase', 'preparation', 'matrix_high', 'matrix_low', 'matrix_boundary_cm1')


def inchi_identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid SMILES for InChI')
    # Routine undefined-stereo warnings would otherwise flood large exports.
    # Empty/failed conversions still raise and enter the failure report.
    with rdBase.BlockLogs():
        inchi = Chem.MolToInchi(mol)
    if not inchi:
        raise ValueError('Empty InChI')
    return Chem.InchiToInchiKey(inchi).split('-')[0]


def pattern_catalog(records, path, top_k=8, min_count=20):
    counts = {'ir': Counter(), 'raman': Counter()}
    for _, record in records(path):
        mod = record['modality']
        if mod not in counts:
            continue
        values = {k: record.get(k) for k in FIELDS}
        boundary = values['matrix_boundary_cm1']
        values['matrix_boundary_cm1'] = (float(boundary) if boundary is not None and math.isfinite(float(boundary)) else None)
        for key in FIELDS[:-1]:
            values[key] = str(values[key] or 'unknown').lower()
        if all(values[k] == 'unknown' for k in FIELDS[:-1]):
            continue
        counts[mod][json.dumps(values, sort_keys=True)] += 1
    catalog = {}
    for mod, counter in counts.items():
        selected = [(k, n) for k, n in sorted(counter.items(), key=lambda x: (-x[1], x[0])) if n >= min_count][:top_k]
        total = sum(n for _, n in selected)
        if not total:
            raise ValueError(f'No eligible training metadata patterns: {mod}')
        catalog[mod] = [dict(values=json.loads(k), count=n, probability=n / total) for k, n in selected]
    return catalog


def sample_conditions(catalog, identity, seed):
    result = {}
    for m, mod in enumerate(('ir', 'raman')):
        digest = hashlib.sha256(f'{seed}:{identity}:{mod}'.encode()).digest()
        u = int.from_bytes(digest[:8], 'big') / 2**64
        cumulative = 0.0
        selected = catalog[mod][-1]
        for item in catalog[mod]:
            cumulative += item['probability']
            if u < cumulative:
                selected = item
                break
        result[m] = selected['values'].copy()
    return result


def cached_records(records, root, prefix, split):
    from itertools import zip_longest
    paths = [root / f'{prefix}_dft_{m}' / f'{prefix}_dft_{m}_{split}.lmdb' for m in ('ir', 'raman')]
    for pair in zip_longest(*(records(p) for p in paths)):
        if any(x is None for x in pair):
            raise ValueError('IR/Raman cache length mismatch')
        (i, ir), (j, raman) = pair
        if i != j or ir['canonical_smiles'] != raman['canonical_smiles'] or ir['molecule_key'] != raman['molecule_key']:
            raise ValueError('IR/Raman cache identity mismatch')
        yield i, dict(canonical_smiles=ir['canonical_smiles'], ir=ir['ir'], raman=raman['raman'], cached_provenance=ir['provenance'])
