import unittest
from unittest.mock import patch

from .configuration import resolve_device


class DevicePolicyTests(unittest.TestCase):
    def test_gpu_only_overrides_agent_cpu_fallback(self):
        with patch.dict("os.environ", {"HARMONY_GPU_ONLY": "1"}, clear=True):
            self.assertEqual(resolve_device("cpu", "cuda:0"), "cuda:0")
            self.assertEqual(resolve_device("cuda:1", "cuda:0"), "cuda:1")

    def test_cpu_only_remains_supported(self):
        with patch.dict("os.environ", {"HARMONY_CPU_ONLY": "1"}, clear=True):
            self.assertEqual(resolve_device("cuda:0", "cuda:0"), "cpu")

    def test_conflicting_policies_fail(self):
        with patch.dict("os.environ", {"HARMONY_CPU_ONLY": "1", "HARMONY_GPU_ONLY": "1"}, clear=True):
            with self.assertRaises(ValueError):
                resolve_device("cpu", "cuda:0")


if __name__ == "__main__":
    unittest.main()
