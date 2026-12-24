#!/usr/bin/env python3
"""Copy new, verified HarmoSpec exports to Vib2Mol; never overwrite datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import os


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vib-repo', type=Path, default=Path('../vib2mol-v1'))
    args = p.parse_args()
    destination = args.vib_repo.resolve() / 'datasets/vibench'
    if not destination.is_dir():
        raise ValueError('Missing Vib2Mol dataset root')
    exports = [(Path('datasets/vib2mol_harmospec_v3_all'), 'harmospec_v3'),
               (Path('datasets/vib2mol_harmospec_v3_complete'), 'harmospec_v3_complete')]
    for root, prefix in exports:
        if not (root/'manifest.json').exists():
            raise ValueError(f'Incomplete export: {root}')
        for modality in ('ir','raman'):
            if (destination/f'{prefix}_{modality}').exists():
                raise FileExistsError(destination/f'{prefix}_{modality}')
    for root, prefix in exports:
        for modality in ('ir','raman'):
            name = f'{prefix}_{modality}'
            stage = Path(tempfile.mkdtemp(prefix=f'.{name}-install-', dir=destination))
            for source in sorted((root/name).glob('*.lmdb')):
                target = stage/source.name
                shutil.copy2(source, target)
                if digest(source) != digest(target):
                    raise RuntimeError(f'Copy checksum mismatch: {source}')
            for filename in ('manifest.json','exclusions.json'):
                shutil.copy2(root/filename, stage/filename)
            shutil.copy2(Path(__file__).with_name('README_vib2mol_clean_data.md'), stage/'README.md')
            os.rename(stage, destination/name)
            print(destination/name, flush=True)


if __name__ == '__main__':
    main()
