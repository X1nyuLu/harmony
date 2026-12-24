import hashlib
import tempfile
from pathlib import Path
import unittest

from .provenance import fingerprint


class ProvenanceTests(unittest.TestCase):
    def test_content_not_filename_determines_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pth"
            path.write_bytes(b"first")
            first = fingerprint(path)
            self.assertEqual(first["sha256"], hashlib.sha256(b"first").hexdigest())
            path.write_bytes(b"other")
            self.assertNotEqual(first["sha256"], fingerprint(path)["sha256"])
            self.assertEqual(first["bytes"], 5)


if __name__ == "__main__":
    unittest.main()
