"""Small array-level tests; no model inference or dataset access."""
import unittest
import numpy as np
from scripts.evaluation.regional_ablation import REGIONS, bootstrap, regional_scores


class RegionalAblationTests(unittest.TestCase):
    def test_positive_mse_gain_and_no_local_scaling(self):
        x = np.linspace(400, 4000, 1024)
        t = np.linspace(0, 1, 1024)
        rows = list(regional_scores(t, {'full': t, 'without_graph': t+.1}, np.ones(1024, bool), x))
        for row in rows:
            self.assertAlmostEqual(row['without_graph_mse_gain'], .01)
            self.assertAlmostEqual(row['full_cosine'], 1)
        self.assertEqual(sum(r['valid_points'] for r in rows), 1024)
        self.assertEqual(len(rows), len(REGIONS))

    def test_low_signal_and_coverage(self):
        x = np.linspace(400, 4000, 1024)
        t = (x > 3000).astype(float)
        mask = x > 1100
        rows = list(regional_scores(t, {'full': t, 'without_graph': t+.1}, mask, x))
        self.assertEqual(rows[0]['status'], 'low_coverage')
        self.assertEqual(rows[2]['status'], 'low_signal')
        self.assertTrue(np.isnan(rows[2]['full_cosine']))
        self.assertTrue(np.isfinite(rows[2]['without_graph_mse_gain']))

    def test_bootstrap_seed_and_constant(self):
        self.assertEqual(bootstrap([2, 2, 2], 50, 624), (2, 2))
        self.assertEqual(bootstrap([1, 2, 3], 50, 624), bootstrap([1, 2, 3], 50, 624))

    def test_nonfinite_prediction_rejected(self):
        x = np.linspace(400, 4000, 1024)
        with self.assertRaises(ValueError):
            list(regional_scores(x, {'full': x*np.nan}, np.ones(1024, bool), x))


if __name__ == '__main__':
    unittest.main()
