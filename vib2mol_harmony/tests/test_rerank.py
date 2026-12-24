"""Focused tests for fixed-candidate spectral reranking."""

import unittest

import numpy as np

from vib2mol_harmony.rerank import (
    compare_forward_methods,
    ordered_positions,
    spectral_scores,
    summarize,
)


class RerankTests(unittest.TestCase):
    def test_channel_alignment_and_equal_weighting(self):
        observed = np.zeros((2, 1024), dtype=np.float32)
        observed[0, 0] = 1  # Raman is channel zero.
        observed[1, 1] = 1  # IR is channel one.
        predicted = {
            "raman": observed[0].copy(),
            "ir": observed[0].copy(),
        }
        both = spectral_scores(predicted, observed, [True, True])
        self.assertAlmostEqual(both["raman"], 1)
        self.assertAlmostEqual(both["ir"], 0)
        self.assertAlmostEqual(both["combined"], 0.5)
        ir_only = spectral_scores(predicted, observed, [False, True])
        self.assertEqual(ir_only, {"ir": 0, "combined": 0})

    def test_missing_scores_last_and_stable_ties(self):
        self.assertEqual(ordered_positions([None, 0.8, 0.8, 0.3]), [1, 2, 3, 0])
        self.assertEqual(ordered_positions([None, None]), [0, 1])

    def test_summary_does_not_treat_oracle_as_top_one(self):
        predictions = [
            {
                "identity": "A",
                "prediction_identities": ["WRONG", "A"],
                "predictions": ["C", "N"],
            },
            {
                "identity": "B",
                "prediction_identities": ["B", "WRONG"],
                "predictions": ["O", "C"],
            },
        ]
        rows, result = summarize(predictions, [[0.1, 0.9], [None, None]], [4, 5], 10)
        self.assertEqual(rows[0]["selected_original_rank"], 2)
        self.assertEqual(result["all_with_missing_score_fallback"]["base_top1"], 0.5)
        self.assertEqual(result["all_with_missing_score_fallback"]["reranked_top1"], 1)
        self.assertEqual(result["complete_candidate_coverage_only"]["records"], 1)
        self.assertEqual(result["all_with_missing_score_fallback"]["oracle_at_k"], 1)

    def test_forward_comparison_uses_only_common_complete_records(self):
        specgnn = [
            {
                "source_index": 1,
                "identity": "A",
                "complete_coverage": True,
                "base_correct": False,
                "reranked_correct": False,
            },
            {
                "source_index": 2,
                "identity": "B",
                "complete_coverage": True,
                "base_correct": True,
                "reranked_correct": True,
            },
        ]
        harmony = [
            {
                "source_index": 1,
                "identity": "A",
                "complete_coverage": True,
                "base_correct": False,
                "reranked_correct": True,
            },
            {
                "source_index": 2,
                "identity": "B",
                "complete_coverage": False,
                "base_correct": True,
                "reranked_correct": False,
            },
        ]
        result = compare_forward_methods(specgnn, harmony, 10)
        self.assertEqual(result["common_complete_records"], 1)
        self.assertEqual(result["harmony_minus_specgnn"], 1)


if __name__ == "__main__":
    unittest.main()
