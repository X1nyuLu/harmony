"""Regression checks for fixed-size publication panels and typography."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

from publication.plotting import style
from publication.plotting.style import (
    PANEL_CELL_SIZE, PANEL_HEIGHT_IN, PANEL_WIDTH_IN,
    add_panel_label, apply_main_figure_style, create_panel_grid,
    panel_grid_size, save_main_figure,
)


class MainFontTests(unittest.TestCase):
    def test_missing_arial_is_an_error(self):
        self.assertEqual(style.MAIN_FONT, "Arial")
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(mpl.font_manager, "findfont", side_effect=ValueError) as lookup:
            with self.assertRaisesRegex(FileNotFoundError, "require Arial"):
                apply_main_figure_style(Path(directory))
            lookup.assert_called_once_with("Arial", fallback_to_default=False)

    def test_substitute_font_is_rejected(self):
        substitute = mpl.font_manager.findfont("DejaVu Sans", fallback_to_default=False)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(mpl.font_manager, "findfont", return_value=substitute):
            with self.assertRaisesRegex(ValueError, "Expected Arial"):
                apply_main_figure_style(Path(directory))


class MainFigureStyleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mpl.rc_context())
        self.addCleanup(plt.close, "all")
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Use installed Arial when present. Exercise the same geometry and
        # export checks with Matplotlib's own font on hosts without Arial.
        try:
            mpl.font_manager.findfont("Arial", fallback_to_default=False)
        except ValueError:
            self.enterContext(patch.object(style, "MAIN_FONT", "DejaVu Sans"))
        self.font_family = style.MAIN_FONT
        self.fonts = apply_main_figure_style(root)

    def test_integer_canvas_scaling_and_fixed_axes(self):
        for rows, columns in [(1, 1), (2, 2), (2, 3), (3, 2)]:
            with self.subTest(rows=rows, columns=columns):
                figure, grid = create_panel_grid(rows, columns)
                width, height = figure.get_size_inches()
                self.assertAlmostEqual(width, columns * PANEL_CELL_SIZE[0])
                self.assertAlmostEqual(height, rows * PANEL_CELL_SIZE[1])
                for row in range(rows):
                    for column in range(columns):
                        ax = figure.add_subplot(grid[row, column])
                        bounds = ax.get_position()
                        self.assertAlmostEqual(bounds.width * width, PANEL_WIDTH_IN)
                        self.assertAlmostEqual(bounds.height * height, PANEL_HEIGHT_IN)
                        text = ax.text(.5, .5, "Same font")
                        self.assertEqual(text.get_fontsize(), self.fonts["body"])
                        self.assertEqual(text.get_fontproperties().get_name(), self.font_family)
                plt.close(figure)

    def test_invalid_grid_counts(self):
        for rows, columns in [(0, 2), (2, 0), (-1, 1)]:
            with self.assertRaises(ValueError):
                panel_grid_size(rows, columns)

    def test_custom_rows_and_spanning_panel(self):
        figure, grid = create_panel_grid(2, 2, row_heights=[3.7, 4.9], row_gap=.65)
        axes = [figure.add_subplot(grid[0, :]), figure.add_subplot(grid[1, 0]),
                figure.add_subplot(grid[1, 1])]
        for ax, label in zip(axes, "ABC"):
            add_panel_label(ax, label, inside=True)
        self.assertAlmostEqual(axes[0].get_position().height * figure.get_figheight(), 3.7)
        self.assertAlmostEqual(axes[1].get_position().height * figure.get_figheight(), 4.9)
        with tempfile.TemporaryDirectory() as directory:
            save_main_figure(figure, Path(directory) / "custom.png", panel_labels="ABC")

    def test_three_rows_with_unnumbered_structures(self):
        figure, grid = create_panel_grid(3, 2, row_heights=[3.7, 1.4, 5.2], row_gap=.45)
        axes = [figure.add_subplot(grid[0, :]), figure.add_subplot(grid[2, 0]),
                figure.add_subplot(grid[2, 1])]
        for ax, label in zip(axes, "ABC"):
            add_panel_label(ax, label, inside=True)
        for column in range(2):
            structure = figure.add_subplot(grid[1, column])
            structure.imshow([[0, 1], [1, 0]])
            structure.set_axis_off()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "three_rows.png"
            save_main_figure(figure, path, panel_labels="ABC")
            audit = json.loads(path.with_name("three_rows_style.json").read_text())
            self.assertEqual(audit["panel_labels"], list("ABC"))
            self.assertEqual(len(audit["actual_axes_inches"]), 5)

    def make_main_figure(self):
        figure, grid = create_panel_grid(2, 2)
        axes = []
        for index, letter in enumerate("ABCD"):
            ax = figure.add_subplot(grid[index // 2, index % 2])
            ax.plot([0, 1], [0, 1])
            add_panel_label(ax, letter, inside=True)
            axes.append(ax)
        return figure, axes

    def test_uncropped_png_and_style_audit(self):
        figure, axes = self.make_main_figure()
        axes[0].set_ylabel("Frequency (cm$^{-1}$)")
        axes[3].twinx().set_ylabel("Similarity")
        self.assertEqual(mpl.rcParams["axes.labelpad"], 2.0)
        self.assertTrue(axes[0].yaxis._autolabelpos)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "main.png"
            save_main_figure(figure, path, outer_pad_inches=None)
            with Image.open(path) as png:
                expected = tuple(round(value * 300) for value in panel_grid_size(2, 2))
                self.assertEqual(png.size, expected)
            audit = json.loads(path.with_name("main_style.json").read_text())
            self.assertEqual(audit["panel_labels"], list("ABCD"))
            self.assertEqual(audit["font"], self.font_family)
            self.assertEqual(audit["axes_inches"], [PANEL_WIDTH_IN, PANEL_HEIGHT_IN])

    def test_trimmed_export_preserves_layout_and_all_labels(self):
        figure, axes = self.make_main_figure()
        axes[0].set_ylabel("Frequency (cm$^{-1}$)")
        axes[3].twinx().set_ylabel("Similarity")
        axes[2].set_xticks([0, 1], ["Workflow A", "Workflow B"], rotation=35)
        extra = axes[1].text(.5, 1.02, "Outside axes", transform=axes[1].transAxes)
        extra.set_in_layout(False)
        before = [ax.get_position().bounds for ax in figure.axes]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trimmed.png"
            save_main_figure(figure, path)
            audit = json.loads(path.with_name("trimmed_style.json").read_text())
            self.assertLess(audit["export_inches"][0], figure.get_figwidth())
            self.assertLess(audit["export_inches"][1], figure.get_figheight())
            self.assertEqual(before, [ax.get_position().bounds for ax in figure.axes])
            with Image.open(path) as png:
                for actual, inches in zip(png.size, audit["export_inches"]):
                    self.assertLessEqual(abs(actual-inches*300), 1)
            crop = mpl.transforms.Bbox.from_bounds(*audit["export_bbox_inches"])
            for label in [extra, *axes[2].get_xticklabels()]:
                box = label.get_window_extent(figure.canvas.get_renderer()).transformed(
                    figure.dpi_scale_trans.inverted())
                self.assertTrue(crop.contains(box.x0, box.y0))
                self.assertTrue(crop.contains(box.x1, box.y1))

    def test_native_pdf_export(self):
        figure, _ = self.make_main_figure()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "main.png"
            pdf = Path(directory) / "manuscript/main.pdf"
            save_main_figure(figure, path, pdf_path=pdf)
            self.assertTrue(path.is_file())
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))
            audit = json.loads(path.with_name("main_style.json").read_text())
            self.assertEqual(audit["pdf_path"], str(pdf))

    def test_titles_are_rejected(self):
        figure, axes = self.make_main_figure()
        axes[0].set_title("Redundant title")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "subplot titles"):
                save_main_figure(figure, Path(directory) / "main.png")

    def test_overlapping_annotations_are_rejected(self):
        figure, axes = self.make_main_figure()
        axes[0].text(.5, .5, "First annotation", transform=axes[0].transAxes)
        axes[0].text(.5, .5, "Second annotation", transform=axes[0].transAxes)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Overlapping panel annotations"):
                save_main_figure(figure, Path(directory) / "main.png")


if __name__ == "__main__":
    unittest.main()
