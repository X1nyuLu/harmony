import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .build_inverse_benchmark import task_identifier
from . import codex_batch


class InverseBenchmarkTests(unittest.TestCase):
    def test_identifiers_are_unique_and_stable(self):
        self.assertEqual(task_identifier(624, 1), task_identifier(624, 1))
        self.assertEqual(len({task_identifier(624, i) for i in range(282)}), 282)

    @patch.dict("os.environ", {"HARMONY_AGENT_MODEL": "fixture-model"})
    def test_inverse_selection_does_not_read_legacy_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            question = root / 'question.md'
            question.write_text('Unknown sample; formula C2H6O, IR and Raman attached.')
            spectrum = root / 'ir.txt'
            spectrum.write_text('400 0\n500 1\n4000 0\n')
            selection = root / 'selection.json'
            selection.write_text(json.dumps({'tasks': [{
                'task_id': 'Qtest', 'question_path': str(question),
                'question_sha256': hashlib.sha256(question.read_bytes()).hexdigest(),
                'input_sha256': {'ir': hashlib.sha256(spectrum.read_bytes()).hexdigest()}}]}))
            argv = ['batch', '--selection', str(selection), '--benchmark', str(root / 'nonexistent'),
                    '--output', str(root / 'run'), '--workers', '1']
            with patch('sys.argv', argv), patch.object(codex_batch.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
                codex_batch.main()
                self.assertEqual(run.call_count, 1)
                self.assertIn(str(question), run.call_args.args[0])
                self.assertEqual(run.call_args.kwargs["env"]["HARMONY_AGENT_MODEL"], "fixture-model")
            stored = json.loads((root / "run/selection.json").read_text())
            self.assertEqual(stored["model"], "fixture-model")
            self.assertEqual(json.loads((root / 'run/status.json').read_text())['Qtest']['returncode'], 0)
            spectrum.write_text('changed')
            argv[argv.index('--output') + 1] = str(root / 'changed')
            with patch('sys.argv', argv), patch.object(codex_batch.subprocess, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'Input spectrum changed'):
                    codex_batch.main()
                run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
