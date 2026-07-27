#!/usr/bin/env python
"""Plot cosine similarity of sample and month vectors to the baseline month."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wastewater-matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-metrics",
        default="results/metrics/cosine_shift_by_sample.csv",
    )
    parser.add_argument(
        "--month-metrics",
        default="results/metrics/cosine_shift_by_month.csv",
    )
    parser.add_argument(
        "--output",
        default="results/figures/semantic_shift_over_time.png",
    )
    parser.add_argument("--experiment-id", default="dry_run")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path, experiment_id: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["experiment_id"] == experiment_id
        ]
    if not rows:
        raise ValueError(f"No rows found for experiment_id={experiment_id!r}: {path}")
    return rows


def main() -> None:
    args = parse_args()
    sample_path = Path(args.sample_metrics)
    month_path = Path(args.month_metrics)
    output_path = Path(args.output)

    for path in (sample_path, month_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output_path}")

    sample_rows = read_rows(sample_path, args.experiment_id)
    month_rows = read_rows(month_path, args.experiment_id)
    baseline_months = {
        row["baseline_month"] for row in sample_rows + month_rows
    }
    if len(baseline_months) != 1:
        raise ValueError(f"Inconsistent baseline months: {sorted(baseline_months)}")
    baseline_month = next(iter(baseline_months))

    sample_rows.sort(
        key=lambda row: (int(row["month_index"]), int(row["replicate_id"]))
    )
    month_rows.sort(key=lambda row: int(row["month_index"]))

    sample_x = np.asarray([int(row["month_index"]) for row in sample_rows])
    sample_y = np.asarray(
        [
            1.0 - float(row["cosine_distance_from_baseline_month"])
            for row in sample_rows
        ]
    )
    month_x = np.asarray([int(row["month_index"]) for row in month_rows])
    month_y = np.asarray(
        [1.0 - float(row["cosine_distance_from_baseline"]) for row in month_rows]
    )
    month_labels = [row["month"] for row in month_rows]

    if not np.isfinite(sample_y).all() or not np.isfinite(month_y).all():
        raise ValueError("Cosine similarities contain non-finite values")

    figure, axis = plt.subplots(figsize=(8.0, 5.4))
    axis.scatter(
        sample_x,
        sample_y,
        s=72,
        color="#4C78A8",
        alpha=0.78,
        edgecolor="white",
        linewidth=0.7,
        label="Sample similarity",
        zorder=3,
    )
    axis.plot(
        month_x,
        month_y,
        marker="o",
        markersize=7,
        linewidth=2.2,
        color="#E45756",
        label="Monthly centroid similarity",
        zorder=4,
    )
    axis.axhline(
        1.0,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        label=f"Reference baseline ({baseline_month} centroid)",
        zorder=1,
    )

    all_y = np.concatenate((sample_y, month_y, np.asarray([1.0])))
    spread = max(float(all_y.max() - all_y.min()), 1e-5)
    lower = float(all_y.min() - 0.12 * spread)
    upper = min(1.00001, float(all_y.max() + 0.08 * spread))
    axis.set_ylim(lower, upper)
    axis.set_xticks(month_x, month_labels)
    axis.set_xlabel("Simulation month")
    axis.set_ylabel(f"Cosine similarity to {baseline_month} centroid")
    axis.set_title("DNABERT-2 semantic similarity to reference baseline")
    axis.grid(axis="y", color="#dddddd", linewidth=0.8)
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)

    print(
        f"Reference baseline: {baseline_month} monthly centroid; "
        f"sample similarity range={sample_y.min():.9f}-{sample_y.max():.9f}"
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
