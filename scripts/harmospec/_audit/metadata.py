#!/usr/bin/env python3
"""Summarize and visualize HarmoSpec schema distributions across splits."""

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


FIELDS = (
    "source", "modality", "sample_phase", "preparation", "matrix_high",
    "matrix_low", "measurement_mode", "instrument_architecture",
    "coupled_technique", "apodization_type", "signal_origin", "collection",
)
SPLITS = ("train", "val", "test")


def clean_category(value):
    if value is None:
        return "unknown"
    if isinstance(value, float) and np.isnan(value):
        return "unknown"
    value = str(value).strip()
    return value if value else "unknown"


def collect(dataset):
    counts = defaultdict(Counter)
    sizes = {}
    for split in SPLITS:
        path = dataset / f"{split}.lmdb"
        env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                        readahead=False, max_readers=1)
        try:
            with env.begin() as txn:
                size = pickle.loads(txn.get(b"length"))
                sizes[split] = size
                for index in tqdm(range(size), desc=f"Metadata {split}"):
                    record = pickle.loads(txn.get(str(index).encode("ascii")))
                    for field in FIELDS:
                        counts[(split, field)][clean_category(record.get(field))] += 1
        finally:
            env.close()
    return counts, sizes


def distribution_frame(counts, sizes):
    rows = []
    for field in FIELDS:
        categories = sorted(set().union(
            *(counts[(split, field)] for split in SPLITS)))
        for split in SPLITS:
            for category in categories:
                count = counts[(split, field)][category]
                rows.append({
                    "field": field, "category": category, "split": split,
                    "count": count, "fraction": count / sizes[split],
                })
    return pd.DataFrame(rows)


def category_audit(frame):
    rows = []
    for field in FIELDS:
        subsets = {
            split: set(frame[(frame.field == field) & (frame.split == split) &
                             (frame["count"] > 0)].category)
            for split in SPLITS
        }
        all_categories = set.union(*subsets.values())
        for category in sorted(all_categories):
            present = [split for split in SPLITS if category in subsets[split]]
            rows.append({
                "field": field, "category": category,
                "present_in": "|".join(present),
                "train_seen": category in subsets["train"],
                "val_seen": category in subsets["val"],
                "test_seen": category in subsets["test"],
                "exclusive": len(present) == 1,
                "unseen_in_train": category not in subsets["train"],
            })
    return pd.DataFrame(rows)


def plot(frame, destination):
    fig, axes = plt.subplots(4, 3, figsize=(18, 17))
    colors = plt.get_cmap("tab20").colors
    for axis, field in zip(axes.flat, FIELDS):
        subset = frame[frame.field == field]
        categories = list(dict.fromkeys(subset.category))
        bottom = np.zeros(3)
        for index, category in enumerate(categories):
            values = np.array([
                subset[(subset.split == split) &
                       (subset.category == category)].fraction.iloc[0]
                for split in SPLITS
            ])
            axis.bar(SPLITS, values, bottom=bottom, width=0.72,
                     color=colors[index % len(colors)], label=category)
            bottom += values
        axis.set_title(field.replace("_canonical", "").replace("_", " ").title())
        axis.set_ylim(0, 1)
        axis.set_ylabel("Fraction")
        axis.grid(axis="y", alpha=0.18)
        axis.legend(fontsize=7, frameon=False, ncol=2, loc="upper center",
                    bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("HarmoSpec metadata-v2 distribution across scaffold splits",
                 fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.4)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=Path("datasets/harmospec-v2"))
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path(
            "results/plots/harmospec_audit/harmospec_v2_schema_distribution.png"
        ),
    )
    args = parser.parse_args(argv)
    counts, sizes = collect(args.dataset)
    distribution = distribution_frame(counts, sizes)
    audit = category_audit(distribution)
    distribution.to_csv(args.dataset / "metadata_split_distribution.csv", index=False)
    audit.to_csv(args.dataset / "metadata_split_audit.csv", index=False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    plot(distribution, args.figure)

    unseen = audit[audit.unseen_in_train]
    exclusive = audit[audit.exclusive]
    print(json.dumps({"split_sizes": sizes,
                      "categories": len(audit),
                      "exclusive_categories": len(exclusive),
                      "unseen_in_train": len(unseen)}, indent=2))
    if len(exclusive):
        print("\nExclusive categories:")
        print(exclusive[["field", "category", "present_in"]].to_string(index=False))
    if len(unseen):
        print("\nValidation/test categories unseen in train:")
        print(unseen[["field", "category", "present_in"]].to_string(index=False))


if __name__ == "__main__":
    main()
