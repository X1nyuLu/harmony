"""Audit and export working-tree source without local artifacts or Git history."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
HARMOSPEC_FILES = {
    'metadata/metadata_schema.json', 'metadata/metadata_train_stats.json',
    'metadata/metadata_vocab.json', 'test/README.md', 'test/SHA256SUMS',
    'test/manifest.json', 'test/records.jsonl', 'test/spectra.npz',
}
EXCLUDED = {
    'archive', 'appendix', 'datasets', 'docs', 'results', 'checkpoints', 'runs',
    'logs', 'logs_md', 'sessions', 'md_runs', 'xtb-cache', 'dist', 'build',
    'harmony-manuscript', 'manuscript', '__pycache__', 'venv', 'metadata', 'harmony-hf',
}
EXCLUDED_PREFIXES = ('test/', 'publication/generated/', 'publication/main_figures/', 'scripts/harmospec/assets/cp2k_2024.2/',
                     'vib2mol_harmony/runs/', 'vib2mol_harmony/prepared/')
SECRET_PATTERNS = {
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'hub_token': re.compile(r'\bhf_[A-Za-z0-9]{30,}\b'),
    'github_token': re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
    'api_token': re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b'),
    'aws_access_key': re.compile(r'\bAKIA[A-Z0-9]{16}\b'),
}
REQUIRED = ('README.md', 'LICENSE', 'NOTICE', 'requirements.txt')


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def eligible(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:
        return False
    # Exact root-relative names only, including when artifacts were force-added.
    if name in HARMOSPEC_FILES:
        return True
    if any(p in EXCLUDED for p in path.parts) or name.startswith(EXCLUDED_PREFIXES):
        return False
    if any(p.startswith('.') and p not in {'.github', '.gitignore', '.gitattributes'}
           for p in path.parts):
        return False
    if path.suffix.lower() in {'.pth', '.safetensors', '.ckpt', '.bin', '.npz', '.jsonl', '.pkl', '.pickle',
                                '.parquet', '.zip', '.tar', '.gz', '.lmdb', '.hdf5', '.whl', '.pyc', '.ipynb'}:
        return False
    if path.suffix == '.pt' and name != 'models/equiformerV3_modules/Jd.pt':
        return False
    return True


def candidates(root):
    names = git(root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard')
    return sorted({name.decode() for name in names.split(b'\0') if name and eligible(name.decode())})


def audit(root):
    root = Path(root).resolve()
    names, findings = candidates(root), []
    for name in REQUIRED:
        if name not in names:
            findings.append(dict(path=name, severity='error', category='missing_required'))
    for name in names:
        path = root / name
        # Reject symlinked ancestors as well as files, including links within the tree.
        if any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents):
            findings.append(dict(path=name, severity='error', category='symlink'))
            continue
        if not path.is_file():
            findings.append(dict(path=name, severity='error', category='missing_worktree_file'))
            continue
        if path.name.lower() in {'credentials', 'auth.json', 'id_rsa', 'id_ed25519'} or path.suffix in {'.pem', '.key'}:
            findings.append(dict(path=name, severity='error', category='credential_filename'))
            continue
        content = path.read_bytes()
        try:
            source = content.decode('utf-8')
        except UnicodeDecodeError:
            continue
        for category, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(source):
                findings.append(dict(path=name, severity='error', category=category,
                                     line=source[:match.start()].count('\n') + 1))
        if any('/' + prefix + '/' in source for prefix in ('inspire', 'Users', 'home')):
            findings.append(dict(path=name, severity='warning', category='machine_specific_path'))
        if path.suffix == '.py':
            try:
                ast.parse(content, filename=name)
            except SyntaxError as exc:
                findings.append(dict(path=name, severity='error', category='python_syntax', line=exc.lineno))
    return names, findings


def export(root, output):
    root, output = Path(root).resolve(), Path(output).absolute()
    names, findings = audit(root)
    if any(f['severity'] == 'error' for f in findings):
        raise ValueError('Source audit failed; run audit --strict for redacted findings')
    if not str(output).endswith('.tar.gz'):
        raise ValueError('Output must end in .tar.gz')
    checksum = output.with_name(output.name + '.sha256')
    if output.exists() or checksum.exists():
        raise FileExistsError('Output or checksum already exists')
    # Read once so the manifest hashes exactly the archived bytes.
    contents = {name: (root / name).read_bytes() for name in names}
    manifest = dict(schema='harmony-source-v1', git_head=git(root, 'rev-parse', 'HEAD').decode().strip(),
                    working_tree_snapshot=True, git_history_included=False,
                    files={n: hashlib.sha256(b).hexdigest() for n, b in contents.items()},
                    audit_findings=findings)
    contents['SOURCE_MANIFEST.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as target, tarfile.open(fileobj=target, mode='w:gz') as archive:
        for name, content in contents.items():
            member = tarfile.TarInfo('harmony/' + name)
            member.size = len(content)
            member.mode = 0o755 if name.endswith('.sh') else 0o644
            archive.addfile(member, io.BytesIO(content))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    with checksum.open('x') as handle:
        handle.write(f'{digest}  {output.name}\n')
    return dict(output=str(output), files=len(names), sha256=digest,
                warnings=sum(f['severity'] == 'warning' for f in findings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'export'])
    parser.add_argument('--strict', action='store_true', help='Fail on errors, not portability warnings')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        if args.output is None:
            parser.error('export requires --output')
        print(json.dumps(export(ROOT, args.output), indent=2))
    else:
        names, findings = audit(ROOT)
        errors = sum(f['severity'] == 'error' for f in findings)
        print(json.dumps(dict(files=len(names), errors=errors, findings=findings), indent=2))
        if args.strict and errors:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
