"""SI: historical QMe14S-SP DetaNet/EqV3 property MAE comparison.

Read the existing experiment summary without rerunning inference. Each
property is normalized to its DetaNet value to avoid mixing units. These
historical aggregates require original test-output/protocol verification;
in particular, the DetaNet force value differs from the grad/direct table.
"""

from pathlib import Path
import csv
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication.plotting.style import apply_manuscript_style


# Configuration -------------------------------------------------------
SOURCE = ROOT / "docs/results.md"
OUTPUT = ROOT / "publication/generated/supplement"
STEM = "supp_qme14s_property_comparison"
COLORS = {"DetaNet": "#5D6D7E", "EqV3": "#E67E22"}
FIGSIZE = (8.0, 4.8)
DPI = 300


# Loading and validation ---------------------------------------------
def load_inputs():
    text = SOURCE.read_text()
    section = text.split("## QMe14S-SP (all properties)", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [value.strip().replace("**", "") for value in line.strip("|").split("|")]
        if len(cells) != 3:
            continue
        try:
            detanet, eqv3 = map(float, cells[1:])
        except ValueError:
            continue
        prop, unit = [value.strip() for value in cells[0].split("/", 1)]
        if not np.isfinite([detanet, eqv3]).all() or min(detanet, eqv3) <= 0:
            raise ValueError(f"Invalid historical MAE: {prop}")
        rows.append({"property": prop, "unit": unit, "detanet_mae": detanet,
                     "eqv3_mae": eqv3, "eqv3_over_detanet": eqv3/detanet})
    if len(rows) != 4 or len({row["property"] for row in rows}) != 4:
        raise ValueError("Expected four unique historical QMe14S-SP properties")
    return rows


# Panel and final layout ---------------------------------------------
def create_figure(rows):
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    x = np.arange(len(rows))
    for label, offset in [("DetaNet", -.18), ("EqV3", .18)]:
        values = np.ones(len(rows)) if label == "DetaNet" else np.array([r["eqv3_over_detanet"] for r in rows])
        ax.bar(x+offset, values, width=.36, color=COLORS[label], label=label)
        for xx, value in zip(x+offset, values):
            ax.annotate(f"{value:.3f}", (xx, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=10, color=COLORS[label])
    ax.set(xticks=x, xticklabels=[r["property"].capitalize() for r in rows], ylim=(0, 1.3),
           ylabel="MAE / DetaNet MAE (lower is better)",
           title="QMe14S-SP property prediction")
    ax.grid(axis="y", alpha=.2, linestyle="--")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.supxlabel("Historical aggregates; original test protocols require verification", fontsize=9)
    return fig


def main():
    rows = load_inputs()
    apply_manuscript_style(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{STEM}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "dataset": "qme14s-sp",
        "status": "Historical comparison preview, not independently revalidated test results",
        "normalization": "Each property divided by its historical DetaNet MAE",
        "caveats": ["Checkpoint, test split and original reporting units must be verified before publication.",
                    "DetaNet force MAE is 0.03618 in this table versus 0.035621 in the separate gradient table; do not interchange.",
                    "This is not the QMe14S-opt production tensor benchmark.",
                    "No inference, test recomputation, or missing-value imputation."],
    }
    (OUTPUT / f"{STEM}_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    fig = create_figure(rows)
    path = OUTPUT / f"{STEM}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
