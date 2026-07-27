#!/usr/bin/env python
"""Compute cosine semantic-shift metrics from pooled embedding vectors."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-vectors",
        default="results/pooled_vectors/sample_vectors.npz",
    )
    parser.add_argument(
        "--month-vectors",
        default="results/pooled_vectors/month_vectors.npz",
    )
    parser.add_argument(
        "--sample-metadata",
        default="metadata/sample_metadata.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/metrics",
    )
    parser.add_argument(
        "--experiment-id",
        default="dry_run",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_write_csv(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, object]],
) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("Cosine distance is undefined for a zero vector")
    similarity = float(np.dot(left, right) / (left_norm * right_norm))
    return 1.0 - float(np.clip(similarity, -1.0, 1.0))


def compute(args: argparse.Namespace) -> None:
    sample_vector_path = Path(args.sample_vectors)
    month_vector_path = Path(args.month_vectors)
    sample_metadata_path = Path(args.sample_metadata)
    output_dir = Path(args.output_dir)
    output_paths = {
        "sample": output_dir / "cosine_shift_by_sample.csv",
        "month": output_dir / "cosine_shift_by_month.csv",
        "summary": output_dir / "cosine_shift_summary.json",
    }

    for path in (sample_vector_path, month_vector_path, sample_metadata_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Outputs already exist; use --overwrite: {names}")

    metadata_rows = [
        row
        for row in read_csv(sample_metadata_path)
        if row["experiment_id"] == args.experiment_id
    ]
    metadata_by_sample = {row["sample_id"]: row for row in metadata_rows}
    if len(metadata_by_sample) != len(metadata_rows):
        raise ValueError(f"Duplicate sample IDs in {sample_metadata_path}")

    with np.load(sample_vector_path, allow_pickle=False) as bundle:
        sample_vectors = bundle["embeddings"].astype(np.float64)
        sample_ids = bundle["sample_ids"].astype(str)
        sample_months = bundle["months"].astype(str)
        sample_month_indices = bundle["month_indices"].astype(np.int32)
        replicate_ids = bundle["replicate_ids"].astype(np.int32)

    with np.load(month_vector_path, allow_pickle=False) as bundle:
        month_vectors = bundle["embeddings"].astype(np.float64)
        months = bundle["months"].astype(str)
        month_indices = bundle["month_indices"].astype(np.int32)

    if sample_vectors.ndim != 2 or month_vectors.ndim != 2:
        raise ValueError("Sample and month embeddings must be 2D arrays")
    if sample_vectors.shape[1] != month_vectors.shape[1]:
        raise ValueError("Sample and month embedding dimensions differ")
    if not np.isfinite(sample_vectors).all() or not np.isfinite(month_vectors).all():
        raise ValueError("Pooled vectors contain non-finite values")
    if len(sample_ids) != sample_vectors.shape[0]:
        raise ValueError("Sample ID count does not match sample vectors")
    if len(months) != month_vectors.shape[0]:
        raise ValueError("Month label count does not match month vectors")
    if set(sample_ids) != set(metadata_by_sample):
        raise ValueError("Pooled sample IDs do not exactly match selected sample metadata")

    month_order = np.argsort(month_indices, kind="stable")
    months = months[month_order]
    month_indices = month_indices[month_order]
    month_vectors = month_vectors[month_order]
    if len(set(months)) != len(months):
        raise ValueError("Month vector labels are not unique")
    month_to_position = {month: index for index, month in enumerate(months)}
    baseline_month = str(months[0])
    baseline_vector = month_vectors[0]

    month_rows: list[dict[str, object]] = []
    for position, (month, month_index, vector) in enumerate(
        zip(months, month_indices, month_vectors, strict=True)
    ):
        previous_month = str(months[position - 1]) if position > 0 else ""
        previous_distance: object = (
            format(cosine_distance(vector, month_vectors[position - 1]), ".12g")
            if position > 0
            else ""
        )
        month_rows.append(
            {
                "experiment_id": args.experiment_id,
                "month": month,
                "month_index": int(month_index),
                "baseline_month": baseline_month,
                "cosine_distance_from_baseline": format(
                    cosine_distance(vector, baseline_vector), ".12g"
                ),
                "previous_month": previous_month,
                "cosine_distance_from_previous_month": previous_distance,
            }
        )

    sample_rows: list[dict[str, object]] = []
    sample_order = np.lexsort((replicate_ids, sample_month_indices))
    for sample_position in sample_order:
        sample_id = str(sample_ids[sample_position])
        month = str(sample_months[sample_position])
        if month not in month_to_position:
            raise ValueError(f"Sample {sample_id} references missing month vector {month}")
        month_position = month_to_position[month]
        vector = sample_vectors[sample_position]
        previous_month = str(months[month_position - 1]) if month_position > 0 else ""
        previous_distance: object = (
            format(
                cosine_distance(vector, month_vectors[month_position - 1]),
                ".12g",
            )
            if month_position > 0
            else ""
        )
        metadata = metadata_by_sample[sample_id]
        sample_rows.append(
            {
                "experiment_id": args.experiment_id,
                "sample_id": sample_id,
                "month": month,
                "month_index": int(sample_month_indices[sample_position]),
                "replicate_id": int(replicate_ids[sample_position]),
                "dominant_voc": metadata["dominant_voc"],
                "n_reads": int(metadata["n_reads"]),
                "baseline_month": baseline_month,
                "cosine_distance_from_baseline_month": format(
                    cosine_distance(vector, baseline_vector), ".12g"
                ),
                "previous_month": previous_month,
                "cosine_distance_from_previous_month": previous_distance,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(output_paths["sample"], list(sample_rows[0]), sample_rows)
    atomic_write_csv(output_paths["month"], list(month_rows[0]), month_rows)

    summary = {
        "experiment_id": args.experiment_id,
        "metric": "cosine distance (1 - cosine similarity)",
        "sample_baseline": (
            "Each sample vector is compared with the first month centroid."
        ),
        "sample_previous": (
            "Each sample vector is compared with the preceding month centroid."
        ),
        "month_baseline": (
            "Each month centroid is compared with the first month centroid."
        ),
        "month_previous": (
            "Each month centroid is compared with the preceding month centroid."
        ),
        "baseline_month": baseline_month,
        "samples": len(sample_rows),
        "months": len(month_rows),
        "embedding_dimension": int(sample_vectors.shape[1]),
        "outputs": {
            name: str(path.resolve()) for name, path in output_paths.items()
        },
    }
    temporary_summary = output_paths["summary"].with_name(
        f".{output_paths['summary'].name}.{os.getpid()}.tmp"
    )
    temporary_summary.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    temporary_summary.replace(output_paths["summary"])

    print(
        f"Computed cosine shift metrics for {len(sample_rows)} samples "
        f"and {len(month_rows)} months"
    )
    for path in output_paths.values():
        print(f"Wrote {path}")


def main() -> None:
    compute(parse_args())


if __name__ == "__main__":
    main()
