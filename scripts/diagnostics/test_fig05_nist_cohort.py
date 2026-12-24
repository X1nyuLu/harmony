"""Full-cohort scoring regressions; no checkpoints, jobs or answer files needed."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from publication.plotting.fig05_inverse_enablement import score_predictions, summarize_predictions, progression_values


class NistCohortTest(unittest.TestCase):
    def pool(self):
        return [dict(index=0, source_index=0, filename='mix', target_smiles='CCO.O',
                     predictions=['CCO.O']),
                dict(index=1, source_index=1, filename='single', target_smiles='CCO',
                     predictions=['CCO'])]

    def test_missing_mixture_retained_and_not_replaced_by_generated_answer(self):
        detail = dict(index=0, filename='single', complete_coverage=True,
                      selected_original_rank=1, harmony_correct=True)
        with patch.object(Path, 'read_text', return_value=json.dumps(detail)):
            rows = score_predictions(self.pool(), 'harmony', Path('fixture'),
                                     allow_missing_multicomponent=True)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]['prediction'])
        self.assertFalse(rows[0]['reference_aware'])
        self.assertTrue(rows[1]['reference_aware'])
        summary = summarize_predictions(rows)
        self.assertEqual(summary['missing_outputs'], 1)
        self.assertEqual(summary['top1'], .5)

    def test_progression_rejects_mixed_denominators(self):
        dataset = dict(key='nist', metrics={'harmony': {'records': 1215, 'top1': 772/1215}})
        agent = dict(records=1215, correct={'fixed': 793, 'agent': 857})
        reported = [dict(dataset='nist', task='generation', records=1198,
                         pseudo_records=1215, before_percent=55.14, pseudo_percent=60.74)]
        with self.assertRaisesRegex(ValueError, '1,215'):
            progression_values(dataset, agent, reported)
        reported[0]['records'] = 1215
        self.assertAlmostEqual(progression_values(dataset, agent, reported)[-1], 100*857/1215)

    def test_missing_single_component_is_an_error(self):
        with patch.object(Path, 'read_text', return_value=''):
            with self.assertRaisesRegex(ValueError, 'cohort differs'):
                score_predictions(self.pool(), 'harmony', Path('fixture'),
                                  allow_missing_multicomponent=True)

    def test_default_still_requires_complete_reranking(self):
        detail = dict(index=0, filename='single', complete_coverage=True,
                      selected_original_rank=1, harmony_correct=True)
        with patch.object(Path, 'read_text', return_value=json.dumps(detail)):
            with self.assertRaisesRegex(ValueError, 'cohort differs'):
                score_predictions(self.pool(), 'harmony', Path('fixture'))


if __name__ == '__main__':
    unittest.main()
