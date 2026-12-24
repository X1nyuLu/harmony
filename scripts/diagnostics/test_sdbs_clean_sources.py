import pickle
import tempfile
import unittest
from pathlib import Path

import lmdb

from scripts.harmospec.prepare_sdbs_clean_sources import (
    connectivity, record_identity, records, write_split,
)


class CleanSourceTests(unittest.TestCase):
    def test_connectivity_groups_stereoisomers(self):
        self.assertEqual(
            connectivity("C[C@H](O)Cl"), connectivity("C[C@@H](O)Cl")
        )

    def test_filter_preserves_order_and_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.lmdb"
            output = Path(directory) / "clean.lmdb"
            environment = lmdb.open(str(source), subdir=False, map_size=1 << 20)
            original = [
                {"canonical_smiles": "CCO", "record_index": 0},
                {"canonical_smiles": "C[C@H](O)Cl", "record_index": 1},
                {"canonical_smiles": "CCN", "record_index": 2},
            ]
            with environment.begin(write=True) as transaction:
                transaction.put(b"length", pickle.dumps(len(original)))
                for index, row in enumerate(original):
                    transaction.put(str(index).encode(), pickle.dumps(row))
            environment.close()

            counts = write_split(source, output, {connectivity("C[C@@H](O)Cl")})
            self.assertEqual(counts["source_records"], 3)
            self.assertEqual(counts["excluded_records"], 1)
            self.assertEqual(counts["kept_records"], 2)
            self.assertEqual([row["record_index"] for _, row in records(output)], [0, 2])
            self.assertEqual([row["record_index"] for _, row in records(source)], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
