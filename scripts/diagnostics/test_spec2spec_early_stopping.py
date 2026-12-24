"""CPU checks for Spec2Spec's validation-loss patience policy."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.early_stopping import LossEarlyStopping


class EarlyStoppingTests(unittest.TestCase):
    def test_patience_and_ties(self):
        stop = LossEarlyStopping(15)
        self.assertFalse(stop.update(1.0))
        for _ in range(14):
            self.assertFalse(stop.update(1.0))
        self.assertTrue(stop.update(1.0))

    def test_improvement_resets_counter(self):
        stop = LossEarlyStopping(2)
        for value in (1.0, 1.1, 0.9, 1.0):
            self.assertFalse(stop.update(value))
        self.assertTrue(stop.update(1.0))

    def test_resume(self):
        stop = LossEarlyStopping(15)
        stop.update(1.0)
        for _ in range(14):
            stop.update(2.0)
        resumed = LossEarlyStopping(15)
        resumed.load_state_dict(stop.state_dict())
        self.assertTrue(resumed.update(2.0))

    def test_nonfinite_stops(self):
        for value in (float('nan'), float('inf')):
            self.assertTrue(LossEarlyStopping(15).update(value))


if __name__ == '__main__':
    unittest.main()
