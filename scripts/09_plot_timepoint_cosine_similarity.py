#!/usr/bin/env python
"""Plot timepoint cosine similarity to M1 for one or more models."""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wastewater-matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_MODELS = (
    "dnabert2",
    "modernbert_dna",
    "mistral_dna",
    "kmer_spectrum",
)

DISPLAY_NAMES = {
    "dnabert2": "DNABERT-2",
    "modernbert_dna": "ModernBERT-DNA",
    "mistral_dna": "Mistral-DNA",
    "kmer_spectrum": "k-mer spectrum",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--metrics-dir", default="outputs/metrics")
    parser.add_argument(
        "--output",
        default="outputs/figures/cosine_similarity_to_M1.png",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    )


def load_metrics(path: Path, model_name: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No metric rows found: {path}")
    required = {
        "model_name",
        "timepoint",
        "baseline_timepoint",
        "cosine_similarity_to_baseline",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if {row["model_name"] for row in rows} != {model_name}:
        raise ValueError(f"Model-name mismatch in {path}")
    rows.sort(key=lambda row: natural_key(row["timepoint"]))
    return rows


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output_path}")

    metrics_by_model: dict[str, list[dict[str, str]]] = {}
    for model_name in args.models:
        path = metrics_dir / f"{model_name}_cosine_distances.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required metric table not found: {path}")
        metrics_by_model[model_name] = load_metrics(path, model_name)

    reference_timepoints = [
        row["timepoint"] for row in metrics_by_model[args.models[0]]
    ]
    baseline_values: set[str] = set()
    all_similarities: list[float] = []

    figure, axis = plt.subplots(figsize=(8.5, 5.6))
    for model_name in args.models:
        rows = metrics_by_model[model_name]
        timepoints = [row["timepoint"] for row in rows]
        if timepoints != reference_timepoints:
            raise ValueError(f"Timepoint mismatch for {model_name}")
        baseline_values.update(row["baseline_timepoint"] for row in rows)
        similarities = np.asarray(
            [float(row["cosine_similarity_to_baseline"]) for row in rows],
            dtype=np.float64,
        )
        if not np.isfinite(similarities).all():
            raise ValueError(f"Non-finite similarities for {model_name}")
        all_similarities.extend(similarities.tolist())
        axis.plot(
            range(len(timepoints)),
            similarities,
            marker="o",
            markersize=5.5,
            linewidth=2.0,
            label=DISPLAY_NAMES.get(model_name, model_name),
        )

    if len(baseline_values) != 1:
        raise ValueError(f"Inconsistent baselines: {sorted(baseline_values)}")
    baseline = next(iter(baseline_values))
    minimum = min(all_similarities)
    spread = max(1.0 - minimum, 1e-6)
    axis.set_ylim(minimum - 0.10 * spread, 1.0 + 0.04 * spread)
    axis.set_xticks(range(len(reference_timepoints)), reference_timepoints)
    axis.set_xlabel("Timepoint")
    axis.set_ylabel(f"Cosine similarity to {baseline}")
    axis.set_title("Timepoint similarity to M1 baseline")
    axis.grid(axis="y", color="#dddddd", linewidth=0.8)
    axis.legend(frameon=False)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
