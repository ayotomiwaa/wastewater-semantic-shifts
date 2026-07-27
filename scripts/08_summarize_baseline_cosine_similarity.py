#!/usr/bin/env python
"""Combine model-specific M1 cosine similarities into one wide table."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


DEFAULT_MODELS = (
    "dnabert2",
    "modernbert_dna",
    "mistral_dna",
    "kmer_spectrum",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--metrics-dir", default="outputs/metrics")
    parser.add_argument(
        "--output",
        default="outputs/metrics/cosine_similarity_to_M1_summary.csv",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path, model_name: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found: {path}")
    if {row["model_name"] for row in rows} != {model_name}:
        raise ValueError(f"Model-name mismatch in {path}")
    return rows


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output_path}")

    model_rows: dict[str, list[dict[str, str]]] = {}
    for model_name in args.models:
        path = metrics_dir / f"{model_name}_cosine_distances.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required metric table not found: {path}")
        model_rows[model_name] = read_rows(path, model_name)

    first_rows = model_rows[args.models[0]]
    timepoints = [row["timepoint"] for row in first_rows]
    counts = [int(row["n_reads"]) for row in first_rows]
    baselines = {row["baseline_timepoint"] for row in first_rows}
    if len(baselines) != 1:
        raise ValueError("The reference model contains inconsistent baselines")
    baseline = next(iter(baselines))

    for model_name, rows in model_rows.items():
        if [row["timepoint"] for row in rows] != timepoints:
            raise ValueError(f"Timepoint mismatch for {model_name}")
        if [int(row["n_reads"]) for row in rows] != counts:
            raise ValueError(f"Read-count mismatch for {model_name}")
        if {row["baseline_timepoint"] for row in rows} != {baseline}:
            raise ValueError(f"Baseline mismatch for {model_name}")

    output_rows: list[dict[str, object]] = []
    for position, timepoint in enumerate(timepoints):
        row: dict[str, object] = {
            "timepoint": timepoint,
            "n_reads": counts[position],
            "baseline_timepoint": baseline,
        }
        for model_name in args.models:
            row[f"{model_name}_cosine_similarity"] = model_rows[model_name][
                position
            ]["cosine_similarity_to_baseline"]
        output_rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(output_path)
    print(f"Wrote {output_path} with {len(output_rows)} timepoints")


if __name__ == "__main__":
    main()
