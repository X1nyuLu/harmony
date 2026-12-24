import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import provenance, worker


class ResidentTests(unittest.TestCase):
    def test_worker_namespace_distinguishes_shared_vps_pools(self):
        with patch("harmony_mcp.worker.socket.gethostname", return_value="shared-host"):
            with patch.dict(os.environ, {"HARMONY_WORKER_NAMESPACE": "vps1"}):
                first = worker.worker_identity()
            with patch.dict(os.environ, {"HARMONY_WORKER_NAMESPACE": "vps2"}):
                second = worker.worker_identity()
        self.assertNotEqual(first, second)

    def test_fingerprint_cache_and_invalidation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "weights"
            path.write_bytes(b"old")
            with patch.dict(os.environ, {"HARMONY_FINGERPRINT_CACHE": str(root / "cache")}), \
                 patch.object(provenance.time, "time_ns", return_value=10**30), \
                 patch.object(provenance, "_hash_file", wraps=provenance._hash_file) as hash_file:
                first = provenance.fingerprint(path)
                self.assertEqual(first, provenance.fingerprint(path))
                self.assertEqual(hash_file.call_count, 1)
                replacement = root / "replacement"
                replacement.write_bytes(b"new")
                replacement.replace(path)
                self.assertNotEqual(first, provenance.fingerprint(path))
                self.assertEqual(hash_file.call_count, 2)

    def test_execution_reuses_runtime_and_records_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = {}
            received = []

            def fake_run(directory, runtime):
                received.append(runtime)
                runtime["model"] = object()
                (directory / "verification").mkdir()
                (directory / "verification/report.json").write_text("{}")

            with patch("harmony_mcp.verification.run", side_effect=fake_run):
                for index in range(2):
                    directory = Path(temporary) / str(index)
                    directory.mkdir()
                    (directory / "state.json").write_text(json.dumps({"report_path": "verification/report.json"}))
                    (directory / "provenance.json").write_text('{"files": {}}')
                    worker.execute(directory, runtime)
                    state = json.loads((directory / "state.json").read_text())
                    self.assertEqual(state["status"], "completed")
                    self.assertEqual(state["model_resources_reused"], bool(index))
            self.assertIs(received[0], received[1])


if __name__ == "__main__":
    unittest.main()
