import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

from scripts.maintenance.release import audit, export


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git('init', '-q')
        for name in ('README.md', 'LICENSE', 'NOTICE', 'requirements.txt'):
            (self.root / name).write_text('fixture\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.org', 'commit', '-qm', 'fixture')

    def git(self, *args):
        subprocess.run(['git', '-C', str(self.root), *args], check=True, capture_output=True)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def test_export_keeps_changes_and_code_but_not_artifacts(self):
        self.write('README.md', 'modified\n')
        self.write('models/equiformerV3_modules/Jd.pt', 'basis fixture')
        self.write('models/new.py', 'x = 1\n')
        for path in ('archive/old.py', 'model.safetensors', 'debug.pkl', 'training.npz', 'datasets/private.py', 'models/weights.pth',
                     'harmony-manuscript/secret.tex', '.env', 'results/response.txt'):
            self.write(path, 'not public')
        # Even accidentally tracked artifacts must not enter the release.
        self.git('add', '.')
        output = self.root / 'dist/source.tar.gz'
        export(self.root, output)
        with tarfile.open(output) as archive:
            names = archive.getnames()
            self.assertIn('harmony/models/equiformerV3_modules/Jd.pt', names)
            self.assertEqual(archive.extractfile('harmony/README.md').read(), b'modified\n')
            self.assertFalse(any('private' in n or n.endswith(('.pth', '.safetensors', '.pkl', '.npz')) or '/archive/' in n for n in names))
            manifest = json.load(archive.extractfile('harmony/SOURCE_MANIFEST.json'))
            import hashlib
            for name, digest in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.extractfile('harmony/' + name).read()).hexdigest(), digest)
        with self.assertRaises(FileExistsError):
            export(self.root, output)

    def test_secret_is_redacted_and_blocks_export(self):
        token = 'gh' + 'p_' + 'a' * 36
        self.write('config.py', 'token = ' + repr(token))
        _, findings = audit(self.root)
        self.assertTrue(any(f['category'] == 'github_token' for f in findings))
        self.assertNotIn(token, json.dumps(findings))
        with self.assertRaises(ValueError):
            export(self.root, self.root / 'dist/source.tar.gz')

    def test_symlinks_are_rejected(self):
        (self.root / 'outside.py').symlink_to('/etc/passwd')
        _, findings = audit(self.root)
        self.assertIn('symlink', [f['category'] for f in findings])

    def test_syntax_error_is_reported_without_source(self):
        self.write('broken.py', 'def broken(:\n')
        _, findings = audit(self.root)
        self.assertIn('python_syntax', [f['category'] for f in findings])


if __name__ == '__main__':
    unittest.main()
