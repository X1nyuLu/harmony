"""Shared manuscript figure style.

Keep publication-facing styling here so later figures use the same typography,
colors, line weights, and output resolution.
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt


MAIN_PALETTE = {
    "blue": "#527A9C",
    "green": "#548C80",
    "red": "#BD5367",
    "orange": "#C58A49",
    "gray": "#6F7B87",
}
IR_COLOR = MAIN_PALETTE["blue"]
RAMAN_COLOR = MAIN_PALETTE["orange"]
HARMONET_COLOR = MAIN_PALETTE["red"]
GRAPH_COLOR = MAIN_PALETTE["green"]
BASELINE_COLOR = MAIN_PALETTE["gray"]
PSEUDO_COLOR = IR_COLOR
AGENT_COLOR = RAMAN_COLOR
EXPERIMENT_COLOR = "#D0D0D0"
LATENCY_COLOR = "#BCC5CE"
NO_GRAPH_COLOR = BASELINE_COLOR
GRID_COLOR = "#DDDDDD"
TEXT_COLOR = "#262626"
MUTED_COLOR = BASELINE_COLOR

# Main-text width measured from the compiled manuscript; all main figures use it.
MANUSCRIPT_WIDTH_IN = 5.15
MAIN_FONT = "Arial"
PANEL_WIDTH_IN = 5.3
PANEL_HEIGHT_IN = 4.4
FIGURE_MARGINS_IN = {"left": 1.4, "right": 1.1, "bottom": 1.5, "top": .4}
COLUMN_GAP_IN = FIGURE_MARGINS_IN["left"] + FIGURE_MARGINS_IN["right"]
ROW_GAP_IN = FIGURE_MARGINS_IN["bottom"] + FIGURE_MARGINS_IN["top"]
EXPORT_PADDING_IN = .06  # Minimal safety border around all rendered content.
PANEL_CELL_SIZE = (PANEL_WIDTH_IN + COLUMN_GAP_IN,
                   PANEL_HEIGHT_IN + ROW_GAP_IN)


def panel_grid_size(nrows: int, ncols: int) -> tuple[float, float]:
    """Compute canvas size from fixed panel dimensions, gaps and margins."""
    if nrows < 1 or ncols < 1:
        raise ValueError("A panel grid needs positive row and column counts")
    return ncols * PANEL_CELL_SIZE[0], nrows * PANEL_CELL_SIZE[1]


def create_panel_grid(nrows: int, ncols: int, *, row_heights=None, row_gap=None):
    """Use standard columns, with optional content-driven row heights/gaps."""
    width, height = panel_grid_size(nrows, ncols)
    heights = [PANEL_HEIGHT_IN] * nrows if row_heights is None else list(row_heights)
    gap = ROW_GAP_IN if row_gap is None else row_gap
    if len(heights) != nrows or any(value <= 0 for value in heights) or gap < 0:
        raise ValueError("Row heights must be positive and row gap nonnegative")
    height = sum(heights) + gap * (nrows - 1) + FIGURE_MARGINS_IN["bottom"] + FIGURE_MARGINS_IN["top"]
    figure = plt.figure(figsize=(width, height))
    grid = figure.add_gridspec(
        nrows, ncols,
        left=FIGURE_MARGINS_IN["left"] / width,
        right=1 - FIGURE_MARGINS_IN["right"] / width,
        bottom=FIGURE_MARGINS_IN["bottom"] / height,
        top=1 - FIGURE_MARGINS_IN["top"] / height,
        wspace=COLUMN_GAP_IN / PANEL_WIDTH_IN,
        hspace=gap / (sum(heights) / nrows), height_ratios=heights,
    )
    return figure, grid


def save_main_figure(figure, path: Path, *, panel_labels="ABCD", pdf_path: Path | None = None,
                     outer_pad_inches: float | None = EXPORT_PADDING_IN) -> None:
    """Validate the working canvas, then trim exterior whitespace only.

    Keep artist sizes and panel spacing unchanged. Use one explicit bounding
    box for PNG/PDF so different renderers cannot choose different crops.
    Pass ``outer_pad_inches=None`` to retain the original full canvas.
    """
    if outer_pad_inches is not None and outer_pad_inches < 0:
        raise ValueError("Export padding must be nonnegative")
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    labels = []
    outside = []
    overlaps = []
    axes_sizes = []
    visible_text_boxes = []
    undrawn_tick_labels = set()
    for ax in figure.axes:
        bounds = ax.get_position()
        width, height = figure.get_size_inches()
        axes_sizes.append([bounds.width * width, bounds.height * height])
        if any(ax.get_title(loc=loc) for loc in ("left", "center", "right")):
            raise ValueError("Main panels use corner letters, not subplot titles")
        # Matplotlib keeps extra locator ticks outside the displayed range;
        # Axis.draw does not render those labels, even if get_visible() is true.
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            low, high = sorted(limits)
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not low <= tick.get_loc() <= high:
                    undrawn_tick_labels.update((id(tick.label1), id(tick.label2)))
        for text in ax.texts:
            if text.get_text() in panel_labels and len(text.get_text()) == 1:
                if not ax.get_window_extent(renderer).contains(
                        *text.get_window_extent(renderer).get_points()[0]) or not (
                        ax.get_window_extent(renderer).contains(
                            *text.get_window_extent(renderer).get_points()[1])):
                    raise ValueError(f"Panel {text.get_text()} is not inside its axes")
                labels.append(text.get_text())
        annotations = [text for text in ax.texts if text.get_visible() and text.get_text()]
        legend = ax.get_legend()
        if legend is not None:
            annotations.extend(legend.get_texts())
        for index, first in enumerate(annotations):
            first_box = first.get_window_extent(renderer)
            for second in annotations[index + 1:]:
                second_box = second.get_window_extent(renderer)
                if (min(first_box.x1, second_box.x1) - max(first_box.x0, second_box.x0) > 1
                        and min(first_box.y1, second_box.y1) - max(first_box.y0, second_box.y0) > 1):
                    overlaps.append((first.get_text(), second.get_text()))
    for text in figure.findobj(match=mpl.text.Text):
        if not text.get_visible() or not text.get_text() or id(text) in undrawn_tick_labels:
            continue
        if text.get_fontproperties().get_name() != MAIN_FONT:
            raise ValueError(f"Non-{MAIN_FONT} text: {text.get_text()}")
        box = text.get_window_extent(renderer)
        visible_text_boxes.append(box.transformed(figure.dpi_scale_trans.inverted()))
        if (box.x0 < -1 or box.y0 < -1 or box.x1 > figure.bbox.x1 + 1
                or box.y1 > figure.bbox.y1 + 1):
            outside.append(text.get_text())
    if sorted(labels) != list(panel_labels):
        raise ValueError(f"Expected one internal {panel_labels} label each, found {labels}")
    if outside:
        raise ValueError(f"Text outside the fixed canvas: {outside}")
    if overlaps:
        raise ValueError(f"Overlapping panel annotations or legend text: {overlaps}")
    export_bbox = None
    export_size = figure.get_size_inches().tolist()
    if outer_pad_inches is not None:
        # Include text marked in_layout=False as well as ordinary tight artists;
        # cropping must never hide valid labels or a secondary-axis title.
        export_bbox = mpl.transforms.Bbox.union([
            figure.get_tightbbox(renderer), *visible_text_boxes,
        ]).padded(outer_pad_inches)
        export_size = [export_bbox.width, export_bbox.height]
    with mpl.rc_context({"savefig.bbox": None}):
        figure.savefig(path, dpi=300, bbox_inches=export_bbox)
    if pdf_path is not None:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        # Export the live artists, not the PNG; embed TrueType text in the PDF.
        with mpl.rc_context({"savefig.bbox": None, "pdf.fonttype": 42, "pdf.use14corefonts": False}):
            figure.savefig(pdf_path, format="pdf", dpi=300, bbox_inches=export_bbox)
    path.with_name(path.stem + "_style.json").write_text(json.dumps({
        "canvas_inches": figure.get_size_inches().tolist(),
        "export_inches": export_size,
        "export_bbox_inches": list(export_bbox.bounds) if export_bbox is not None else None,
        "outer_padding_inches": outer_pad_inches,
        "effective_print_font_sizes_pt": {
            key: value * figure.get_figwidth() / export_size[0]
            for key, value in PRINT_FONT_SIZES.items()
        },
        "panel_cell_inches": PANEL_CELL_SIZE,
        "axes_inches": [PANEL_WIDTH_IN, PANEL_HEIGHT_IN],
        "actual_axes_inches": axes_sizes,
        "font": MAIN_FONT, "print_font_sizes_pt": PRINT_FONT_SIZES,
        "palette": MAIN_PALETTE, "model_colors": METHOD_COLORS, "panel_labels": labels,
        "panel_label_placement": "inside upper left",
        "subplot_titles": False, "dpi": 300,
        "pdf_path": str(pdf_path) if pdf_path is not None else None,
    }, indent=2) + "\n")


PRINT_FONT_SIZES = {
    "body": 7.0,
    "axis": 7.5,
    "tick": 6.2,
    "legend": 6.2,
    "annotation": 6.2,
    "value": 5.8,
    "panel": 10.0,
}
METHOD_COLORS = {
    "HARMONY": HARMONET_COLOR,
    "HarmoNet": HARMONET_COLOR,
    "SpecGNN": GRAPH_COLOR,
    "Chemprop-IR": GRAPH_COLOR,
    "Gaussian16": IR_COLOR,
    "DetaNet": IR_COLOR,
    "MACE4IR": RAMAN_COLOR,
    "DetaNet-MD": RAMAN_COLOR,
}


def add_panel_label(ax, letter: str, *, inside: bool = False) -> None:
    """Place a standalone corner label inside or above the plotting area."""

    x, y = (.02, .98) if inside else (-.10, 1.04)
    ax.text(x, y, letter, transform=ax.transAxes, ha="left",
            va="top" if inside else "bottom",
            fontsize=mpl.rcParams["figure.titlesize"] if inside else 17,
            fontweight="bold",
            color=TEXT_COLOR, clip_on=False, zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", pad=.4) if inside else None)


def apply_manuscript_style(repo_root: Path, *, figure_width: float | None = None,
                           display_width: float = MANUSCRIPT_WIDTH_IN) -> dict:
    """Apply the shared Matplotlib style used by formal manuscript figures."""

    font_path = repo_root / "appendix" / "Arial.ttf"
    if font_path.is_file():
        mpl.font_manager.fontManager.addfont(font_path)
        font_family = MAIN_FONT
    elif figure_width is not None:
        # A system installation is sufficient. Never substitute a different face.
        try:
            selected = mpl.font_manager.findfont(MAIN_FONT, fallback_to_default=False)
        except ValueError as exc:
            raise FileNotFoundError(
                f"Main figures require {MAIN_FONT}. Install it or provide {font_path}"
            ) from exc
        font_family = mpl.font_manager.FontProperties(fname=selected).get_name()
        if font_family != MAIN_FONT:
            raise ValueError(f"Expected {MAIN_FONT}, found {font_family}")
    else:
        font_family = "DejaVu Sans"

    scale = figure_width / display_width if figure_width is not None else 1
    sizes = {key: value * scale for key, value in PRINT_FONT_SIZES.items()}

    mpl.rcParams.update(
        {
            "font.family": font_family,
            "font.size": 11.5,
            "axes.labelsize": 12.5,
            "axes.titlesize": 13.0,
            "axes.linewidth": 1.0,
            "axes.edgecolor": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 10.3,
            "ytick.labelsize": 10.3,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "legend.fontsize": 9.8,
            "text.color": TEXT_COLOR,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    if figure_width is not None:
        mpl.rcParams.update({
            # Fixed canvas size must survive export; do not crop per figure.
            "savefig.bbox": None,
            "axes.prop_cycle": mpl.cycler(color=list(MAIN_PALETTE.values())),
            "font.family": "sans-serif",
            "font.sans-serif": [font_family],
            "font.size": sizes["body"],
            "axes.labelsize": sizes["axis"],
            "axes.labelpad": 2.0,
            "axes.titlesize": sizes["body"],
            "xtick.labelsize": sizes["tick"],
            "ytick.labelsize": sizes["tick"],
            "legend.fontsize": sizes["legend"],
            "figure.titlesize": sizes["panel"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_family,
            "mathtext.it": f"{font_family}:italic",
            "mathtext.bf": f"{font_family}:bold",
            "mathtext.sf": font_family,
            "mathtext.tt": font_family,
            "mathtext.cal": font_family,
        })
    return sizes


def apply_main_figure_style(repo_root: Path) -> dict:
    """Fixed typography for any n x m canvas; the reference is two columns."""
    return apply_manuscript_style(repo_root, figure_width=panel_grid_size(2, 2)[0])
