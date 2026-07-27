#!/usr/bin/env python
"""Compute and plot cosine similarities for a selected timepoint path.

This reuses pooled timepoint embeddings; it does not touch read-level embeddings.
For the default path, previous-timepoint comparisons are interpreted as:
M1->M5, M5->M6, M6->M7, M7->M8.
"""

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

DEFAULT_TIMEPOINTS = ("M1", "M5", "M6", "M7", "M8")

DISPLAY_NAMES = {
    "dnabert2": "DNABERT-2",
    "modernbert_dna": "ModernBERT-DNA",
    "mistral_dna": "Mistral-DNA",
    "kmer_spectrum": "k-mer spectrum",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--timepoints", nargs="+", default=list(DEFAULT_TIMEPOINTS))
    parser.add_argument("--pooled-dir", default="outputs/pooled")
    parser.add_argument("--metrics-dir", default="outputs/metrics")
    parser.add_argument("--figures-dir", default="outputs/figures")
    parser.add_argument("--baseline", default="M1")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero vector")
    value = float(np.dot(left, right) / denominator)
    if not np.isfinite(value):
        raise ValueError("Cosine similarity is non-finite")
    return value


def format_float(value: float) -> str:
    return format(value, ".12g")


def load_pooled_vectors(path: Path) -> dict[str, tuple[int, np.ndarray]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing header: {path}")
        required = {"timepoint", "n_reads"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        embedding_columns = [
            name for name in reader.fieldnames if name.startswith("embedding_")
        ]
        if not embedding_columns:
            raise ValueError(f"No embedding columns found in {path}")

        vectors: dict[str, tuple[int, np.ndarray]] = {}
        for row in reader:
            timepoint = row["timepoint"]
            if timepoint in vectors:
                raise ValueError(f"Duplicate timepoint {timepoint} in {path}")
            vector = np.asarray(
                [float(row[column]) for column in embedding_columns],
                dtype=np.float64,
            )
            if not np.isfinite(vector).all():
                raise ValueError(f"Non-finite pooled vector for {timepoint} in {path}")
            vectors[timepoint] = (int(row["n_reads"]), vector)
    if not vectors:
        raise ValueError(f"No rows found: {path}")
    return vectors


def write_csv(path: Path, rows: list[dict[str, object]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def plot_lines(
    path: Path,
    labels: list[str],
    values_by_model: dict[str, list[float]],
    ylabel: str,
    title: str,
    dpi: int,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {path}")

    all_values = [
        value for values in values_by_model.values() for value in values
    ]
    figure, axis = plt.subplots(figsize=(8.5, 5.6))
    for model_name, values in values_by_model.items():
        axis.plot(
            range(len(labels)),
            values,
            marker="o",
            markersize=5.5,
            linewidth=2.0,
            label=DISPLAY_NAMES.get(model_name, model_name),
        )

    minimum = min(all_values)
    spread = max(1.0 - minimum, 1e-6)
    axis.set_ylim(minimum - 0.10 * spread, 1.0 + 0.04 * spread)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_xlabel("Timepoint" if all("→" not in label for label in labels) else "Comparison")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(axis="y", color="#dddddd", linewidth=0.8)
    axis.legend(frameon=False)
    figure.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    timepoints = list(args.timepoints)
    if len(timepoints) < 2:
        raise ValueError("At least two timepoints are required")
    if args.baseline not in timepoints:
        raise ValueError(f"Baseline {args.baseline!r} is not in selected timepoints")

    subset_name = "_".join(timepoints)
    baseline_rows: list[dict[str, object]] = []
    previous_rows: list[dict[str, object]] = []
    baseline_values_by_model: dict[str, list[float]] = {}
    previous_values_by_model: dict[str, list[float]] = {}

    model_vectors: dict[str, dict[str, tuple[int, np.ndarray]]] = {}
    for model_name in args.models:
        pooled_path = Path(args.pooled_dir) / model_name / "timepoint_embeddings.csv"
        if not pooled_path.is_file():
            raise FileNotFoundError(f"Required pooled table not found: {pooled_path}")
        vectors = load_pooled_vectors(pooled_path)
        missing = [timepoint for timepoint in timepoints if timepoint not in vectors]
        if missing:
            raise ValueError(f"{model_name} is missing selected timepoints: {missing}")
        model_vectors[model_name] = vectors

    reference_counts = [
        model_vectors[args.models[0]][timepoint][0] for timepoint in timepoints
    ]
    for model_name in args.models:
        counts = [model_vectors[model_name][timepoint][0] for timepoint in timepoints]
        if counts != reference_counts:
            raise ValueError(f"Read-count mismatch for {model_name}")

    for timepoint_index, timepoint in enumerate(timepoints):
        baseline_row: dict[str, object] = {
            "timepoint": timepoint,
            "n_reads": reference_counts[timepoint_index],
            "baseline_timepoint": args.baseline,
        }
        for model_name in args.models:
            vectors = model_vectors[model_name]
            vector = vectors[timepoint][1]
            baseline_vector = vectors[args.baseline][1]
            similarity = (
                1.0
                if timepoint == args.baseline
                else cosine_similarity(vector, baseline_vector)
            )
            baseline_values_by_model.setdefault(model_name, []).append(similarity)
            baseline_row[f"{model_name}_cosine_similarity"] = format_float(similarity)
            baseline_row[f"{model_name}_cosine_distance"] = format_float(1.0 - similarity)
        baseline_rows.append(baseline_row)

        if timepoint_index == 0:
            continue
        previous_timepoint = timepoints[timepoint_index - 1]
        previous_row: dict[str, object] = {
            "comparison": f"{previous_timepoint}->{timepoint}",
            "previous_timepoint": previous_timepoint,
            "timepoint": timepoint,
            "n_reads": reference_counts[timepoint_index],
        }
        for model_name in args.models:
            vectors = model_vectors[model_name]
            similarity = cosine_similarity(
                vectors[timepoint][1],
                vectors[previous_timepoint][1],
            )
            previous_values_by_model.setdefault(model_name, []).append(similarity)
            previous_row[f"{model_name}_cosine_similarity"] = format_float(similarity)
            previous_row[f"{model_name}_cosine_distance"] = format_float(1.0 - similarity)
        previous_rows.append(previous_row)

    metrics_dir = Path(args.metrics_dir)
    figures_dir = Path(args.figures_dir)
    baseline_table = (
        metrics_dir / f"cosine_similarity_to_{args.baseline}_subset_{subset_name}_summary.csv"
    )
    previous_table = metrics_dir / f"cosine_similarity_previous_{subset_name}_summary.csv"
    baseline_plot = figures_dir / f"cosine_similarity_to_{args.baseline}_subset_{subset_name}.png"
    previous_plot = figures_dir / f"cosine_similarity_previous_{subset_name}.png"

    write_csv(baseline_table, baseline_rows, args.overwrite)
    write_csv(previous_table, previous_rows, args.overwrite)
    plot_lines(
        baseline_plot,
        timepoints,
        baseline_values_by_model,
        f"Cosine similarity to {args.baseline}",
        f"Subset timepoint similarity to {args.baseline} baseline",
        args.dpi,
        args.overwrite,
    )
    plot_lines(
        previous_plot,
        [row["comparison"] for row in previous_rows],
        previous_values_by_model,
        "Cosine similarity to previous selected timepoint",
        "Similarity along selected timepoint path",
        args.dpi,
        args.overwrite,
    )

    print(f"Wrote {baseline_table}")
    print(f"Wrote {previous_table}")
    print(f"Wrote {baseline_plot}")
    print(f"Wrote {previous_plot}")


if __name__ == "__main__":
    main()
