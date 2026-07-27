#!/usr/bin/env python
"""Compute cosine metrics to M1 and to the preceding pooled timepoint."""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--input",
        default=None,
        help="Defaults to outputs/pooled/{model_name}/timepoint_embeddings.csv.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Defaults to outputs/metrics/{model_name}_cosine_distances.csv.",
    )
    parser.add_argument("--baseline", default="M1")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    )


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        raise ValueError("Cosine similarity is undefined for a zero vector")
    similarity = float(np.dot(left, right) / denominator)
    return float(np.clip(similarity, -1.0, 1.0))


def load_vectors(path: Path) -> tuple[list[dict[str, str]], np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No pooled vectors found: {path}")

    fieldnames = list(rows[0])
    embedding_columns = [
        column for column in fieldnames if column.startswith("embedding_")
    ]
    if not embedding_columns:
        raise ValueError(f"No embedding columns found: {path}")
    required = {"timepoint", "n_reads"}
    missing = required - set(fieldnames)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")

    timepoints = [row["timepoint"] for row in rows]
    if len(set(timepoints)) != len(timepoints):
        raise ValueError(f"Duplicate timepoints in {path}")
    vectors = np.asarray(
        [
            [float(row[column]) for column in embedding_columns]
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.isfinite(vectors).all():
        raise ValueError(f"Pooled vectors contain non-finite values: {path}")
    return rows, vectors


def compute(args: argparse.Namespace) -> None:
    input_path = Path(
        args.input
        or f"outputs/pooled/{args.model_name}/timepoint_embeddings.csv"
    )
    output_path = Path(
        args.output
        or f"outputs/metrics/{args.model_name}_cosine_distances.csv"
    )
    if not input_path.is_file():
        raise FileNotFoundError(f"Required input not found: {input_path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output_path}")

    rows, vectors = load_vectors(input_path)
    order = sorted(range(len(rows)), key=lambda index: natural_key(rows[index]["timepoint"]))
    rows = [rows[index] for index in order]
    vectors = vectors[order]
    positions = {row["timepoint"]: index for index, row in enumerate(rows)}
    if args.baseline not in positions:
        raise ValueError(f"Baseline {args.baseline!r} is absent from {input_path}")
    baseline_vector = vectors[positions[args.baseline]]

    output_rows: list[dict[str, object]] = []
    for position, (row, vector) in enumerate(zip(rows, vectors, strict=True)):
        similarity = (
            1.0
            if row["timepoint"] == args.baseline
            else cosine_similarity(vector, baseline_vector)
        )
        previous_timepoint = rows[position - 1]["timepoint"] if position else ""
        previous_similarity: float | None = (
            cosine_similarity(vector, vectors[position - 1])
            if position
            else None
        )
        output_rows.append(
            {
                "model_name": args.model_name,
                "timepoint": row["timepoint"],
                "n_reads": int(row["n_reads"]),
                "baseline_timepoint": args.baseline,
                "cosine_similarity_to_baseline": format(similarity, ".12g"),
                "cosine_distance_to_baseline": format(1.0 - similarity, ".12g"),
                "previous_timepoint": previous_timepoint,
                "cosine_similarity_to_previous": (
                    format(previous_similarity, ".12g")
                    if previous_similarity is not None
                    else ""
                ),
                "cosine_distance_to_previous": (
                    format(1.0 - previous_similarity, ".12g")
                    if previous_similarity is not None
                    else ""
                ),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    temporary.replace(output_path)
    print(
        f"Wrote {output_path}: {len(output_rows)} timepoints compared with "
        f"{args.baseline}"
    )


def main() -> None:
    compute(parse_args())


if __name__ == "__main__":
    main()
