import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .codex_batch import main, preserve_incomplete_attempt, update_status, write_json
from .codex_mapping_smoke import agent_model


def complete_tasks(output, identifiers):
    output = Path(output)
    for identifier in identifiers:
        update_status(output, identifier, {"status": "completed"})


class BatchResumeTests(unittest.TestCase):
    def test_model_can_be_deferred_until_run_initialization(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(agent_model(required=False))
            with self.assertRaisesRegex(ValueError, "HARMONY_AGENT_MODEL"):
                agent_model()

    def test_frozen_model_cannot_change_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            write_json(Path(folder) / "selection.json", {"model": "first-model"})
            argv = ["batch", "--resume", "--check-only", "--output", folder]
            with patch.dict("os.environ", {"HARMONY_AGENT_MODEL": "another-model"}), patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "HARMONY_AGENT_MODEL"):
                    main()

    def test_partial_attempt_is_preserved_before_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            task = output / "Qpartial"
            task.mkdir()
            (task / "events.jsonl").write_text("old events")
            log = output / "Qpartial.launcher.log"
            log.write_text("old log")
            saved = preserve_incomplete_attempt(output, "Qpartial")
            self.assertEqual((saved / "events.jsonl").read_text(), "old events")
            self.assertEqual(saved.with_suffix(".launcher.log").read_text(), "old log")
            self.assertFalse(task.exists())
            self.assertFalse(log.exists())
            self.assertIsNone(preserve_incomplete_attempt(output, "Qpartial"))

    def test_parallel_shards_merge_status_without_lost_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            identifiers = [f"Q{index:03d}" for index in range(20)]
            write_json(output / "status.json", {
                identifier: {"status": "pending"} for identifier in identifiers
            })
            processes = [
                multiprocessing.Process(
                    target=complete_tasks,
                    args=(str(output), identifiers[shard::2]),
                )
                for shard in range(2)
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=10)
                self.assertEqual(process.exitcode, 0)
            statuses = json.loads((output / "status.json").read_text())
            self.assertEqual(set(statuses), set(identifiers))
            self.assertTrue(all(row["status"] == "completed"
                                for row in statuses.values()))


if __name__ == "__main__":
    unittest.main()
