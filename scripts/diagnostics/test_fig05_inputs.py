"""Read-only Figure 5 validation tests; no models or scientific jobs are run."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from publication.plotting.fig05_inverse_enablement import (
    check_matching_targets, load_pool, score_predictions,
    load_reported_pretraining, REPORTED_PRETRAINING,
    progression_values, STAGE_LABELS,
    validate_enlarged_pool, native_matching_summary, plot_reranking,
    RERANKING_METHODS,
    apply_reported_matching, validate_panel_consistency, plot_agent_comparison,
)


class Figure5InputsTest(unittest.TestCase):
    def record(self):
        return {"index": 1, "source_index": 4, "filename": "4", "formula": "C2H6O",
                "target_smiles": "CCO", "target_inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                "predictions": ["CCO"]}

    def test_empty_pool_remains_in_denominator(self):
        row = self.record()
        row["predictions"] = []
        scores = score_predictions([row], "baseline")
        self.assertEqual(len(scores), 1)
        self.assertFalse(scores[0]["reference_aware"])

    def test_reference_aware_unlabelled_ez(self):
        row = self.record()
        row.update(target_smiles="CC=CC", predictions=["C/C=C/C"])
        scores = score_predictions([row], "baseline")
        self.assertFalse(scores[0]["strict"])
        self.assertTrue(scores[0]["reference_aware"])

    def test_filtered_cursor_indices_join_by_filename(self):
        detail = dict(index=0, filename="4", complete_coverage=False,
                      selected_original_rank=1, harmony_correct=True)
        with patch.object(Path, "read_text", return_value=json.dumps(detail)):
            scores = score_predictions([self.record()], "harmony", Path("unused"))
        self.assertTrue(scores[0]["reference_aware"])

    def test_ambiguous_pool_requires_scores(self):
        row = self.record()
        row["predictions"].append("COC")
        detail = dict(index=1, filename="4", complete_coverage=False,
                      selected_original_rank=1, harmony_correct=True)
        with patch.object(Path, "read_text", return_value=json.dumps(detail)):
            with self.assertRaisesRegex(ValueError, "Incomplete/misaligned"):
                score_predictions([row], "harmony", Path("unused"))

    def test_duplicate_records_rejected(self):
        row = self.record()
        with patch.object(Path, "read_text", return_value=json.dumps(row)+"\n"+json.dumps(row)), \
                patch("publication.plotting.fig05_inverse_enablement.read_json",
                      return_value={"full_cohort": True}):
            with self.assertRaisesRegex(ValueError, "Incomplete/duplicate"):
                load_pool(Path("unused"), 2)

    def test_target_alignment_required(self):
        first = self.record()
        second = dict(first, formula="C3H8O")
        with self.assertRaisesRegex(ValueError, "identical reference"):
            check_matching_targets([first], [second])

    def test_reported_values_are_separate_and_ordered(self):
        reported, rows = load_reported_pretraining(REPORTED_PRETRAINING)
        self.assertEqual([(row["before_percent"], row["pseudo_percent"]) for row in rows],
                         [(83.54, 89.88), (55.14, 60.74), (95.74, 97.52), (68.44, 70.92)])
        self.assertIn("User-provided", reported["source"])
        self.assertEqual([(row["dataset"], row["task"], row["records"], row["pseudo_records"])
                          for row in rows], [
            ("nist", "retrieval", 1215, 1215), ("nist", "generation", 1215, 1215),
            ("sdbs", "retrieval", None, 282), ("sdbs", "generation", None, 282),
        ])

    def test_reported_invalid_percentage_rejected(self):
        reported, _ = load_reported_pretraining(REPORTED_PRETRAINING)
        reported["results"][0]["pseudo_percent"] = 120
        with patch("publication.plotting.fig05_inverse_enablement.read_json",
                   return_value=reported):
            with self.assertRaisesRegex(ValueError, "Invalid reported percentage"):
                load_reported_pretraining(Path("unused"))

    def test_panel_d_expanded_pool_reuses_panel_c_fixed_workflow(self):
        _, reported = load_reported_pretraining(REPORTED_PRETRAINING)
        sdbs = {"key": "sdbs", "metrics": {"harmony": {"top1": 209/282, "records": 282}}}
        agent = {"records": 282, "correct": {"fixed": 217, "agent": 235}}
        values = progression_values(sdbs, agent, reported)
        self.assertEqual(len(values), len(STAGE_LABELS))
        self.assertEqual(len(values), 5)
        self.assertEqual(values[:2], [68.44, 70.92])
        self.assertAlmostEqual(values[2], 100*209/282)
        self.assertAlmostEqual(values[3], 100*agent["correct"]["fixed"]/agent["records"])
        self.assertAlmostEqual(values[4], 100*235/282)
        self.assertIn("candidate pool", STAGE_LABELS[3])

    def test_progression_rejects_different_expanded_cohort(self):
        _, reported = load_reported_pretraining(REPORTED_PRETRAINING)
        sdbs = {"key": "sdbs", "metrics": {"harmony": {"top1": 209/282, "records": 282}}}
        agent = {"records": 264, "correct": {"fixed": 200, "agent": 215}}
        with self.assertRaisesRegex(ValueError, "cohorts differ"):
            progression_values(sdbs, agent, reported)

    def test_enlarged_pool_must_preserve_both_checkpoint_candidates(self):
        single = dict(self.record(), prediction_inchikeys=["ethanol"])
        extra = dict(self.record(), predictions=["COC"], prediction_inchikeys=["ether"])
        union = dict(self.record(), predictions=["CCO", "COC"],
                     prediction_inchikeys=["ethanol", "ether"])
        validate_enlarged_pool([single], [extra], [union])
        with self.assertRaisesRegex(ValueError, "complete deduplicated"):
            validate_enlarged_pool([single], [extra], [single])
        duplicated = dict(union, prediction_inchikeys=["ethanol", "ether", "ether"])
        with self.assertRaisesRegex(ValueError, "complete deduplicated"):
            validate_enlarged_pool([single], [extra], [duplicated])

    def test_native_matching_aggregate_is_not_claimed_as_rescored(self):
        result = native_matching_summary(198/282, 282)
        self.assertEqual(result["correct"], 198)
        self.assertFalse(result["reference_aware_available"])
        self.assertEqual(result["source_type"], "native aggregate")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            native_matching_summary(.7092, 282)

    def test_panel_b_reranking_keeps_dataset_and_method_styles_distinct(self):
        import matplotlib.pyplot as plt

        figure, ax = plt.subplots()
        self.addCleanup(plt.close, figure)
        datasets = []
        methods = ("matching", "specgnn", "harmony", "harmony_enlarged")
        for key, values in (("nist", [.6074, .62, .635, .655]),
                            ("sdbs", [.7092, .72, .741, .7695])):
            metrics = {method: {"top1": value} for method, value in zip(methods, values)}
            datasets.append(dict(key=key, label=key.upper(), metrics=metrics))
        plot_reranking(ax, datasets, {"value": 12, "legend": 12})
        self.assertEqual([label.get_text() for label in ax.get_xticklabels()],
                         ["baseline", "SpecGNN", "HARMONY", "Expanded\npool"])
        self.assertEqual([text.get_text() for text in ax.get_legend().get_texts()], ["NIST", "SDBS"])
        self.assertEqual(ax.get_ylabel(), "Top-1 recall (%)")
        self.assertEqual(len(ax.lines), 10)
        self.assertEqual(len(ax.texts), 8)
        for i, (dataset, marker, line_style) in enumerate(zip(datasets, ("o", "s"), ("-", "--"))):
            line, *points = ax.lines[i * 5:(i + 1) * 5]
            self.assertEqual((line.get_label(), line.get_marker(), line.get_linestyle()),
                             (dataset["label"], marker, line_style))
            self.assertEqual(list(line.get_xdata()), [0, 1, 2, 3])
            for j, method in enumerate(methods):
                expected = 100 * dataset["metrics"][method]["top1"]
                self.assertAlmostEqual(line.get_ydata()[j], expected)
                self.assertAlmostEqual(points[j].get_ydata()[0], expected)
                self.assertEqual(points[j].get_xdata()[0], j)
                self.assertEqual(points[j].get_marker(), marker)
                self.assertEqual(points[j].get_color(), RERANKING_METHODS[j][2])
                self.assertEqual(ax.texts[i * 4 + j].get_text(), f"{expected:.2f}")

    def test_reported_matching_shared_across_panels_preserves_local_audit(self):
        _, reported = load_reported_pretraining(REPORTED_PRETRAINING)
        datasets = [
            dict(key="nist", metrics={"matching": {"top1": 734/1198, "records": 1198}}),
            dict(key="sdbs", metrics={
                "matching": {"top1": 198/282, "records": 282},
                "harmony": {"top1": 209/282, "records": 282},
                "harmony_enlarged": {"top1": 217/282, "records": 282}}),
        ]
        apply_reported_matching(datasets, reported)
        self.assertAlmostEqual(datasets[0]["metrics"]["matching"]["top1"], .6074)
        self.assertEqual(datasets[0]["metrics"]["matching"]["records"], 1215)
        self.assertAlmostEqual(datasets[1]["metrics"]["matching"]["top1"], .7092)
        self.assertEqual(datasets[1]["metrics"]["matching_local_audit"]["top1"], 198/282)
        agent = {"records": 282, "correct": {"fixed": 217, "agent": 235}}
        validate_panel_consistency(datasets, agent, reported)
        datasets[1]["metrics"]["matching"]["top1"] = 198/282
        with self.assertRaisesRegex(ValueError, "Panels A/B disagree"):
            validate_panel_consistency(datasets, agent, reported)

        datasets[1]["metrics"]["matching"]["top1"] = .7092
        datasets[1]["metrics"]["harmony_enlarged"]["top1"] = 216/282
        with self.assertRaisesRegex(ValueError, "Panels B/C/D disagree"):
            validate_panel_consistency(datasets, agent, reported)

    def test_panel_c_grouped_bars_use_each_cohort_denominator(self):
        import matplotlib.pyplot as plt

        figure, ax = plt.subplots()
        self.addCleanup(plt.close, figure)
        # Distinct fixture counts expose changes in method or modality order.
        comparisons = [
            dict(label="NIST\nIR", records=1215, correct=dict(fixed=793, pure=745, agent=857)),
            dict(label="SDBS\nRaman", records=282, correct=dict(fixed=190, pure=155, agent=201)),
            dict(label="SDBS\nIR", records=282, correct=dict(fixed=196, pure=200, agent=217)),
            dict(label="SDBS\nIR + Raman", records=282, correct=dict(fixed=217, pure=212, agent=235)),
        ]
        plot_agent_comparison(ax, comparisons, {"value": 12, "legend": 12})
        self.assertEqual(len(ax.patches), 12)
        self.assertEqual(len(ax.texts), 12)
        for i, method in enumerate(("fixed", "pure", "agent")):
            for j, row in enumerate(comparisons):
                index = i * len(comparisons) + j
                expected = 100 * row["correct"][method] / row["records"]
                bar = ax.patches[index]
                self.assertAlmostEqual(bar.get_height(), expected)
                self.assertAlmostEqual(bar.get_width(), .23)
                self.assertAlmostEqual(bar.get_x() + bar.get_width() / 2, j + (i - 1) * .26)
                self.assertEqual(ax.texts[index].get_text(), f"{expected:.2f}")
                self.assertEqual(ax.texts[index].get_rotation(), 90)
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()],
                         [row["label"] for row in comparisons])
        self.assertEqual([text.get_text() for text in ax.get_legend().get_texts()],
                         ["Fixed workflow", "Codex alone", "Vib2Mol–HARMONY Agent"])
        self.assertEqual(ax.get_ylabel(), "Top-1 recall (%)")


if __name__ == "__main__":
    unittest.main()
