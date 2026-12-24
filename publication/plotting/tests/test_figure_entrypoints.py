"""Import safety, palette semantics and rendering contracts for main figures."""

import importlib
import unittest
from unittest.mock import patch

import lmdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from publication.plotting.style import METHOD_COLORS, BASELINE_COLOR


class FigureEntrypointTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_import_does_not_load_results_render_or_change_typography(self):
        before = {key: str(value) for key, value in matplotlib.rcParams.items()}
        with (
            patch.object(pd, "read_csv", side_effect=AssertionError("CSV read at import")),
            patch.object(np, "load", side_effect=AssertionError("NPZ read at import")),
            patch.object(lmdb, "open", side_effect=AssertionError("LMDB read at import")),
            patch.object(plt, "figure", side_effect=AssertionError("Figure at import")),
        ):
            for name in (
                "fig03_ablation", "fig04_direct_harmonic", "fig05_inverse_enablement",
                "supplement.fig03_ablation", "inverse_agent_data",
            ):
                module = importlib.import_module(f"publication.plotting.{name}")
                importlib.reload(module)
        after = {key: str(value) for key, value in matplotlib.rcParams.items()}
        self.assertEqual(before, after)

    def test_method_colors_follow_fig2(self):
        from publication.plotting import fig03_ablation as f3
        from publication.plotting import fig04_direct_harmonic as f4
        from publication.plotting import fig05_inverse_enablement as f5

        self.assertEqual(f3.HARMONET_COLOR, METHOD_COLORS["HARMONY"])
        self.assertEqual(f3.GRAPH_COLOR, METHOD_COLORS["SpecGNN"])
        self.assertEqual(f4.COLORS["Grad"], f4.RAMAN_COLOR)
        self.assertEqual(dict((key, color) for key, _, color in f3.CASE_METHODS)
                         ["graph_no_metadata"], f3.REGIONAL_COLORS["metadata"])
        self.assertEqual(f4.COLORS["Direct"], METHOD_COLORS["DetaNet"])
        colors = {key: color for key, _, color, _ in f5.RERANKING_METHODS}
        self.assertEqual(colors["specgnn"], METHOD_COLORS["SpecGNN"])
        self.assertEqual(colors["harmony"], METHOD_COLORS["HARMONY"])
        self.assertEqual(colors["harmony"], colors["harmony_enlarged"])

    def test_regional_losses_preserve_sign(self):
        from publication.plotting.fig03_ablation import plot_regional_losses

        rows = []
        for name in ("graph", "harmonic", "metadata"):
            for index, region in enumerate(("400-1000", "1000-1500", "1500-1800",
                                            "1800-2500", "2500-4000")):
                gain = -.002 if index == 0 else .02
                rows.append(dict(metric="cosine", information=name, region=region,
                                 mean_gain=gain, ci95_low=gain-.001, ci95_high=gain+.001))
        _, ax = plt.subplots()
        fonts = {"tick": 18, "legend": 18}
        plot_regional_losses(ax, pd.DataFrame(rows), fonts)
        self.assertEqual(len(ax.patches), 15)
        self.assertAlmostEqual(ax.patches[0].get_width(), -.002)
        self.assertAlmostEqual(ax.patches[1].get_width(), .02)
        self.assertEqual(ax.get_xlabel(), "Cosine loss")
        self.assertEqual(ax.get_yticklabels()[0].get_text(), "400\n \n1000")
        separators = [a for a in ax.artists if a.get_gid() == "regional-range-separator"]
        self.assertEqual(len(separators), 5)
        self.assertAlmostEqual(separators[0].offsetbox.height, fonts["tick"] * .35)
        self.assertEqual(ax.get_yticklabels()[0].get_fontsize(), fonts["tick"])
        self.assertTrue(all(text.get_fontsize() == fonts["legend"]
                            for text in ax.get_legend().get_texts()))

    def test_trajectory_ends_at_final_model(self):
        from publication.plotting.fig03_ablation import plot_ir_trajectory

        keys = ["specgnn", "graph_only_matched", "theory", "matrix",
                "graph_no_theory", "all_heavy"]
        means = np.array([.826, .830, .836, .895, .888, .911])
        summary = pd.DataFrame(dict(cosine_mean=means, bootstrap_ci_low=means-.003,
                                    bootstrap_ci_high=means+.003), index=keys)
        _, ax = plt.subplots()
        plot_ir_trajectory(ax, summary, {"value": 10, "annotation": 12})
        annotations = {t.get_text() for t in ax.texts}
        self.assertIn("All inputs", annotations)
        self.assertIn("0.911", annotations)

    def test_trajectory_requires_complete_sg_run(self):
        from publication.plotting.fig03_ablation import load_trajectory_summary

        with (
            patch.dict("os.environ", {"FIG3_A_SG_RESULTS": "/tmp/fake-sg-run"}),
            patch("pathlib.Path.read_text", return_value='{"status":"running","smoke_only":true}'),
        ):
            with self.assertRaisesRegex(ValueError, "Complete SG"):
                load_trajectory_summary(pd.DataFrame(), pd.DataFrame())

    def test_historical_raw_trajectory_is_explicit(self):
        from publication.plotting.fig03_ablation import load_trajectory_summary

        original = pd.DataFrame({"cosine_mean": [.9]}, index=["model"])
        with patch.dict("os.environ", {"FIG3_A_SG_RESULTS": "raw"}):
            self.assertIs(load_trajectory_summary(original, pd.DataFrame()), original)


if __name__ == "__main__":
    unittest.main()
