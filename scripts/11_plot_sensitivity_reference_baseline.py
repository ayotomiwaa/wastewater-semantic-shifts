#!/usr/bin/env python
"""Plot sensitivity-control monthly cosine similarity to the reference baseline."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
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
        default="results/metrics/sensitivity_controls/cosine_shift_by_sample.csv",
        help="Sample-level cosine metrics CSV for the sensitivity controls.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures/sensitivity_controls",
        help="Directory for the plot PNG and summary CSV.",
    )
    parser.add_argument("--experiment-id", default="sensitivity_controls")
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
    sample_metrics_path = Path(args.sample_metrics)
    output_dir = Path(args.output_dir)
    plot_path = output_dir / "reference_baseline_cosine_similarity.png"
    summary_path = output_dir / "reference_baseline_cosine_similarity_summary.csv"

    if not sample_metrics_path.exists():
        raise FileNotFoundError(f"Required input not found: {sample_metrics_path}")
    existing = [path for path in (plot_path, summary_path) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Outputs already exist; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    rows = read_rows(sample_metrics_path, args.experiment_id)
    baseline_months = {row["baseline_month"] for row in rows}
    if len(baseline_months) != 1:
        raise ValueError(f"Inconsistent baseline months: {sorted(baseline_months)}")
    baseline_month = next(iter(baseline_months))

    similarities_by_month: dict[int, list[float]] = defaultdict(list)
    month_labels: dict[int, str] = {}
    summary_rows: list[dict[str, object]] = []

    for row in rows:
        month_index = int(row["month_index"])
        similarity = 1.0 - float(row["cosine_distance_from_baseline_month"])
        similarities_by_month[month_index].append(similarity)
        month_labels[month_index] = row["month"]

    ordered_months = sorted(similarities_by_month)
    mean_similarities = []
    std_similarities = []

    for month_index in ordered_months:
        values = np.asarray(similarities_by_month[month_index], dtype=np.float64)
        mean_value = float(values.mean())
        std_value = float(values.std())
        mean_similarities.append(mean_value)
        std_similarities.append(std_value)
        summary_rows.append(
            {
                "experiment_id": args.experiment_id,
                "month_index": month_index,
                "month": month_labels[month_index],
                "baseline_month": baseline_month,
                "n_samples": len(values),
                "mean_cosine_similarity": format(mean_value, ".12g"),
                "std_cosine_similarity": format(std_value, ".12g"),
                "min_cosine_similarity": format(float(values.min()), ".12g"),
                "max_cosine_similarity": format(float(values.max()), ".12g"),
            }
        )

    x_positions = np.arange(len(ordered_months))
    mean_array = np.asarray(mean_similarities, dtype=np.float64)
    std_array = np.asarray(std_similarities, dtype=np.float64)
    lower_bound = np.maximum(mean_array - std_array, 0.0)
    upper_bound = np.minimum(mean_array + std_array, 1.0)

    figure, axis = plt.subplots(1, 1, figsize=(10, 6))
    axis.plot(
        x_positions,
        mean_array,
        "o-",
        linewidth=2.5,
        markersize=8,
        color="darkgreen",
        label="Average",
    )
    axis.fill_between(
        x_positions,
        lower_bound,
        upper_bound,
        alpha=0.2,
        color="darkgreen",
    )
    axis.set_title(
        f"Average Cosine Similarity to Reference Baseline ({baseline_month}) - Monthly",
        fontsize=14,
    )
    axis.set_ylabel("Cosine Similarity", fontsize=12)
    axis.set_xlabel("Time Period", fontsize=12)
    axis.grid(True, alpha=0.3)
    axis.set_ylim(0.4, 1.05)
    axis.legend()
    axis.set_xticks(x_positions)
    axis.set_xticklabels([f"{month_index:02d}" for month_index in ordered_months], rotation=45, ha="right")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote {plot_path}")
    print(f"Wrote {summary_path}")
    for row in summary_rows:
        print(
            f"{row['month_index']:02d} {row['month']}: "
            f"mean={row['mean_cosine_similarity']} std={row['std_cosine_similarity']}"
        )


if __name__ == "__main__":
    main()
