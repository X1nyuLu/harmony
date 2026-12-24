"""Project non-peptide SMILES onto an independently enumerated peptide library.

BLEU-4 uses generated tokens as hypothesis, library tokens as reference,
clipped n-grams, add-one smoothing and the standard brevity penalty.
No target is passed to the projection function. This is lexical projection,
not chemical-distance minimization. The library contains unmodified, free-
terminal linear peptides; stereochemistry is deliberately ignored.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
import hashlib
from pathlib import Path
import re

import numpy as np
from rdkit import Chem, RDLogger
from tqdm import tqdm

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
TOKEN = re.compile(r'\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Ca|%\d{2}|.')


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False, kekuleSmiles=True)


def tokens(smiles):
    return TOKEN.findall(smiles)


def grams(sequence, n):
    return Counter(tuple(sequence[i:i+n]) for i in range(len(sequence)-n+1))


@lru_cache(maxsize=1)
def amino_acids():
    return {canonical(Chem.MolToSmiles(Chem.MolFromSequence(a))) for a in ALPHABET}


def is_peptide(smiles):
    """Recognize standard linear peptides even outside the search length range."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return False
    matches = mol.GetSubstructMatches(Chem.MolFromSmarts('[N]-[C;X4]-[C](=[O])'))
    nitrogens = {m[0] for m in matches}
    carbonyls = {m[2] for m in matches}
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
             if ((b.GetBeginAtomIdx() in carbonyls and b.GetEndAtomIdx() in nitrogens)
                 or (b.GetEndAtomIdx() in carbonyls and b.GetBeginAtomIdx() in nitrogens))]
    if not bonds:
        return False
    edited = Chem.RWMol(mol)
    for a, b in bonds:
        edited.RemoveBond(a, b)
        carbon = a if a in carbonyls else b
        oxygen = edited.AddAtom(Chem.Atom('O'))
        edited.AddBond(carbon, oxygen, Chem.BondType.SINGLE)
    try:
        hydrolyzed = edited.GetMol()
        Chem.SanitizeMol(hydrolyzed)
        fragments = Chem.GetMolFrags(hydrolyzed, asMols=True)
        return len(fragments) == len(bonds)+1 and all(
            canonical(Chem.MolToSmiles(f)) in amino_acids() for f in fragments)
    except (ValueError, RuntimeError):
        return False


def build_library(path, min_length, max_length):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally overwriting a frozen library.
    with path.open('x') as stream:
        for length in range(min_length, max_length+1):
            for chars in tqdm(product(ALPHABET, repeat=length), total=20**length,
                              desc=f'Library {length}-mers'):
                seq = ''.join(chars)
                smiles = canonical(Chem.MolToSmiles(Chem.MolFromSequence(seq)))
                if smiles is None:
                    raise ValueError(f'Cannot construct {seq}')
                stream.write(json.dumps({'sequence': seq, 'smiles': smiles})+'\n')


class Projector:
    def __init__(self, path):
        self.rows = [json.loads(line) for line in path.open()]
        if not self.rows:
            raise ValueError('Empty peptide library')
        self.lookup = {row['smiles']: row['sequence'] for row in self.rows}
        self.lengths = np.array([len(tokens(row['smiles'])) for row in self.rows])
        postings = defaultdict(list)
        for i, row in enumerate(tqdm(self.rows, desc='Index BLEU n-grams')):
            tok = tokens(row['smiles'])
            for n in range(1, 5):
                for gram, count in grams(tok, n).items():
                    postings[n, gram].append((i, count))
        self.postings = {key: np.asarray(value, dtype=np.int32).T
                         for key, value in postings.items()}

    @lru_cache(maxsize=None)
    def project(self, original):
        normalized = canonical(original)
        if normalized and (normalized in self.lookup or is_peptide(normalized)):
            return dict(original=original, smiles=normalized, replaced=False,
                        sequence=self.lookup.get(normalized), bleu=None)
        hypothesis = tokens(normalized or original)
        if not hypothesis:
            return dict(original=original, smiles=None, replaced=False,
                        sequence=None, bleu=None, error='empty hypothesis')
        log_score = np.minimum(0., 1. - self.lengths / len(hypothesis))
        for n in range(1, 5):
            counts = grams(hypothesis, n)
            overlap = np.zeros(len(self.rows), dtype=float)
            for gram, count in counts.items():
                posting = self.postings.get((n, gram))
                if posting is not None:
                    indices, values = posting
                    overlap[indices] += np.minimum(count, values)
            log_score += .25*np.log((overlap+1)/(sum(counts.values())+1))
        best = int(np.argmax(log_score))  # deterministic library-order tie break
        return dict(original=original, smiles=self.rows[best]['smiles'], replaced=True,
                    sequence=self.rows[best]['sequence'], bleu=float(np.exp(log_score[best])),
                    reason='invalid_smiles' if normalized is None else 'nonstandard_or_nonpeptide')


def unique_valid(values):
    return list(dict.fromkeys(c for s in values if s and (c := canonical(s))))


def evaluate(input_path, library, output):
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(line) for line in input_path.open()]
    projector = Projector(library)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    metrics = Counter()
    with (output/'records.jsonl').open('w') as stream:
        for i, row in enumerate(tqdm(rows, desc='Project and evaluate')):
            # Targets are used only below for scoring, never for retrieval.
            greedy = projector.project(row['greedy'])
            beam = [projector.project(s) for s in row['raw_beam']]
            original = unique_valid(row['raw_beam'])
            projected = unique_valid([r['smiles'] for r in beam])
            target = canonical(row['target'])
            if target is None:
                raise ValueError(f'Invalid evaluation target at {i}')
            metrics['raw_greedy_top1'] += canonical(row['greedy']) == target
            metrics['projected_greedy_top1'] += greedy['smiles'] == target
            for k in (1, 3, 5, 10):
                metrics[f'raw_valid_deduplicated_top{k}'] += target in original[:k]
                metrics[f'projected_top{k}'] += target in projected[:k]
            for result in beam:
                counts['beam_outputs'] += 1
                counts['replaced'] += result['replaced']
                counts['raw_valid'] += canonical(result['original']) is not None
                counts['projected_valid'] += result['smiles'] is not None
                counts['projected_standard_peptide'] += bool(result['smiles']) and is_peptide(result['smiles'])
            stream.write(json.dumps(dict(index=i, target=target, greedy=greedy,
                                         beam=beam, projected_candidates=projected))+'\n')
    report = dict(records=len(rows), library_size=len(projector.rows),
                  library=str(library.resolve()), input=str(input_path.resolve()),
                  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  bleu='BLEU-4, add-one all orders, generated=hypothesis, library=reference',
                  identity='canonical non-isomeric Kekule SMILES', counts=dict(counts),
                  correct_counts=dict(metrics), accuracy={k:v/len(rows) for k,v in metrics.items()},
                  caveats=['Lexical BLEU projection, not chemical similarity.',
                           'Unmodified free-terminal linear standard peptides only.',
                           'Raw beam comparator filters invalids and deduplicates; not native slot metrics.',
                           'Full input cohort; no pretraining-overlap exclusion.'])
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--build-library', action='store_true')
    parser.add_argument('--min-length', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=4)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.error')
    if args.build_library:
        if not 2 <= args.min_length <= args.max_length <= 4:
            parser.error('Supported exhaustive library lengths: 2 through 4')
        build_library(args.library, args.min_length, args.max_length)
    if args.input:
        if args.output is None:
            parser.error('--input requires --output')
        evaluate(args.input, args.library, args.output)
    elif not args.build_library:
        parser.error('Provide --build-library or --input')


if __name__ == '__main__':
    main()
