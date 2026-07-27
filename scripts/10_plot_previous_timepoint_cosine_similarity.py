#!/usr/bin/env python
"""Plot each timepoint's cosine similarity to its preceding timepoint."""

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
        default="outputs/figures/cosine_similarity_to_previous_timepoint.png",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path, model_name: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found: {path}")
    required = {
        "model_name",
        "timepoint",
        "previous_timepoint",
        "cosine_similarity_to_previous",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if {row["model_name"] for row in rows} != {model_name}:
        raise ValueError(f"Model-name mismatch in {path}")
    return rows


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output_path}")

    rows_by_model: dict[str, list[dict[str, str]]] = {}
    for model_name in args.models:
        path = Path(args.metrics_dir) / f"{model_name}_cosine_distances.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required metric table not found: {path}")
        rows_by_model[model_name] = read_rows(path, model_name)

    reference_rows = rows_by_model[args.models[0]][1:]
    labels = [
        f"{row['previous_timepoint']}→{row['timepoint']}"
        for row in reference_rows
    ]
    all_values: list[float] = []
    figure, axis = plt.subplots(figsize=(8.5, 5.6))

    for model_name in args.models:
        rows = rows_by_model[model_name][1:]
        model_labels = [
            f"{row['previous_timepoint']}→{row['timepoint']}" for row in rows
        ]
        if model_labels != labels:
            raise ValueError(f"Previous-timepoint comparison mismatch for {model_name}")
        similarities = np.asarray(
            [float(row["cosine_similarity_to_previous"]) for row in rows],
            dtype=np.float64,
        )
        if not np.isfinite(similarities).all():
            raise ValueError(f"Non-finite similarities for {model_name}")
        all_values.extend(similarities.tolist())
        axis.plot(
            range(len(labels)),
            similarities,
            marker="o",
            markersize=5.5,
            linewidth=2.0,
            label=DISPLAY_NAMES.get(model_name, model_name),
        )

    minimum = min(all_values)
    spread = max(1.0 - minimum, 1e-6)
    axis.set_ylim(minimum - 0.10 * spread, 1.0 + 0.04 * spread)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_xlabel("Consecutive timepoint comparison")
    axis.set_ylabel("Cosine similarity to previous timepoint")
    axis.set_title("Similarity between consecutive wastewater timepoints")
    axis.grid(axis="y", color="#dddddd", linewidth=0.8)
    axis.legend(frameon=False)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
