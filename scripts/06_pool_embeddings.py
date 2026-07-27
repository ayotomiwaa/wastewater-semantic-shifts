#!/usr/bin/env python
"""Pool per-read DNABERT-2 embeddings into sample and month vectors."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-dir",
        default="results/embeddings/dnabert2/dry_run",
        help="Directory containing per-chunk .npz bundles and .json sidecars.",
    )
    parser.add_argument(
        "--read-metadata",
        default="metadata/read_metadata.csv",
        help="CSV mapping every read_id to a sample_id.",
    )
    parser.add_argument(
        "--sample-metadata",
        default="metadata/sample_metadata.csv",
        help="CSV describing samples and their month assignments.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/pooled_vectors",
        help="Directory for pooled CSV, NPZ, and summary outputs.",
    )
    parser.add_argument(
        "--experiment-id",
        default="dry_run",
        help="Experiment ID to select from sample metadata.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_columns(
    rows: list[dict[str, str]],
    required: Iterable[str],
    path: Path,
) -> None:
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    missing = set(required) - set(rows[0])
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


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


def vector_columns(dimension: int) -> list[str]:
    width = max(3, len(str(dimension - 1)))
    return [f"embedding_{index:0{width}d}" for index in range(dimension)]


def vector_row(
    metadata: dict[str, object],
    vector: np.ndarray,
    columns: list[str],
) -> dict[str, object]:
    row = dict(metadata)
    row.update(
        {
            column: format(float(value), ".9g")
            for column, value in zip(columns, vector, strict=True)
        }
    )
    return row


def validate_sidecars(
    embedding_paths: list[Path],
    embedding_dimension: int,
) -> dict[str, object]:
    keys = (
        "script_revision",
        "model",
        "attention_backend",
        "pooling",
        "embedding_dimension",
    )
    reference: dict[str, object] | None = None

    for embedding_path in embedding_paths:
        sidecar_path = embedding_path.with_suffix(".json")
        if not sidecar_path.exists():
            raise FileNotFoundError(f"Missing embedding sidecar: {sidecar_path}")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        selected = {key: sidecar.get(key) for key in keys}
        if reference is None:
            reference = selected
        elif selected != reference:
            raise ValueError(f"Inconsistent embedding sidecar: {sidecar_path}")
        if int(sidecar["embedding_dimension"]) != embedding_dimension:
            raise ValueError(f"Sidecar dimension mismatch: {sidecar_path}")

    if reference is None:
        raise ValueError("No embedding sidecars were validated")
    return reference


def pool(args: argparse.Namespace) -> None:
    embedding_dir = Path(args.embedding_dir)
    read_metadata_path = Path(args.read_metadata)
    sample_metadata_path = Path(args.sample_metadata)
    output_dir = Path(args.output_dir)

    for path in (embedding_dir, read_metadata_path, sample_metadata_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    output_paths = {
        "sample_csv": output_dir / "sample_vectors.csv",
        "sample_npz": output_dir / "sample_vectors.npz",
        "month_csv": output_dir / "month_vectors.csv",
        "month_npz": output_dir / "month_vectors.npz",
        "summary": output_dir / "pooling_summary.json",
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Outputs already exist; use --overwrite: {names}")

    sample_rows = read_csv(sample_metadata_path)
    require_columns(
        sample_rows,
        ("experiment_id", "sample_id", "month", "month_index", "replicate_id", "n_reads"),
        sample_metadata_path,
    )
    sample_rows = [
        row for row in sample_rows if row["experiment_id"] == args.experiment_id
    ]
    if not sample_rows:
        raise ValueError(f"No samples found for experiment_id={args.experiment_id!r}")

    sample_by_id: dict[str, dict[str, str]] = {}
    for row in sample_rows:
        sample_id = row["sample_id"]
        if sample_id in sample_by_id:
            raise ValueError(f"Duplicate sample_id in {sample_metadata_path}: {sample_id}")
        sample_by_id[sample_id] = row

    read_rows = read_csv(read_metadata_path)
    require_columns(read_rows, ("read_id", "sample_id"), read_metadata_path)
    read_to_sample: dict[str, str] = {}
    for row in read_rows:
        sample_id = row["sample_id"]
        if sample_id not in sample_by_id:
            continue
        read_id = row["read_id"]
        if read_id in read_to_sample:
            raise ValueError(f"Duplicate read_id in {read_metadata_path}: {read_id}")
        read_to_sample[read_id] = sample_id
    if not read_to_sample:
        raise ValueError("No read metadata matched the selected samples")

    embedding_paths = sorted(embedding_dir.glob("*.npz"))
    if not embedding_paths:
        raise FileNotFoundError(f"No .npz bundles found in {embedding_dir}")

    sample_sums: dict[str, np.ndarray] = {}
    sample_counts: dict[str, int] = defaultdict(int)
    seen_read_ids: set[str] = set()
    embedding_dimension: int | None = None

    for path in embedding_paths:
        with np.load(path, allow_pickle=False) as bundle:
            embeddings = bundle["embeddings"]
            read_ids = bundle["read_ids"].astype(str)
            if embeddings.ndim != 2:
                raise ValueError(f"Embeddings must be a 2D array: {path}")
            if embeddings.shape[0] != len(read_ids):
                raise ValueError(f"Embedding/read-ID row mismatch: {path}")
            if not np.isfinite(embeddings).all():
                raise ValueError(f"Embedding bundle contains non-finite values: {path}")

            if embedding_dimension is None:
                embedding_dimension = int(embeddings.shape[1])
            elif embeddings.shape[1] != embedding_dimension:
                raise ValueError(f"Inconsistent embedding dimension: {path}")

            for read_id, embedding in zip(read_ids, embeddings, strict=True):
                if read_id in seen_read_ids:
                    raise ValueError(f"Duplicate embedded read_id: {read_id}")
                try:
                    sample_id = read_to_sample[read_id]
                except KeyError as exc:
                    raise ValueError(
                        f"Embedded read_id is absent from selected metadata: {read_id}"
                    ) from exc
                seen_read_ids.add(read_id)
                if sample_id not in sample_sums:
                    sample_sums[sample_id] = np.zeros(
                        embedding_dimension, dtype=np.float64
                    )
                sample_sums[sample_id] += embedding
                sample_counts[sample_id] += 1
        print(f"Validated and accumulated {path}")

    missing_read_ids = set(read_to_sample) - seen_read_ids
    if missing_read_ids:
        example = sorted(missing_read_ids)[:3]
        raise ValueError(
            f"{len(missing_read_ids)} metadata reads lack embeddings; examples: {example}"
        )
    if embedding_dimension is None:
        raise ValueError("No embeddings were loaded")

    sidecar_metadata = validate_sidecars(embedding_paths, embedding_dimension)
    ordered_samples = sorted(
        sample_rows,
        key=lambda row: (int(row["month_index"]), int(row["replicate_id"])),
    )
    sample_vectors: list[np.ndarray] = []
    for row in ordered_samples:
        sample_id = row["sample_id"]
        observed = sample_counts.get(sample_id, 0)
        expected = int(row["n_reads"])
        if observed != expected:
            raise ValueError(
                f"Read count mismatch for {sample_id}: expected {expected}, observed {observed}"
            )
        sample_vectors.append(sample_sums[sample_id] / observed)
    sample_matrix = np.vstack(sample_vectors).astype(np.float32)

    samples_by_month: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(ordered_samples):
        samples_by_month[row["month"]].append(index)

    percentage_columns = [
        column for column in ordered_samples[0] if column.endswith("_percent")
    ]
    sample_level_only_columns = {
        "sample_id",
        "replicate_id",
        "n_reads",
        "simulation_seed",
    }
    constant_month_columns = [
        column
        for column in ordered_samples[0]
        if column not in percentage_columns
        and column not in sample_level_only_columns
        and column not in {"experiment_id", "month", "month_index", "dominant_voc"}
    ]
    month_metadata_rows: list[dict[str, object]] = []
    month_vectors: list[np.ndarray] = []
    for month, indices in sorted(
        samples_by_month.items(),
        key=lambda item: int(ordered_samples[item[1][0]]["month_index"]),
    ):
        month_samples = [ordered_samples[index] for index in indices]
        common_columns = ["experiment_id", "month", "month_index", "dominant_voc"]
        common_columns.extend(constant_month_columns)
        common_columns.extend(percentage_columns)
        for column in common_columns:
            values = {row[column] for row in month_samples}
            if len(values) != 1:
                raise ValueError(f"Samples in {month} disagree on {column}: {values}")

        month_metadata = {
            column: month_samples[0][column] for column in common_columns
        }
        month_metadata["n_samples"] = len(indices)
        month_metadata["n_reads"] = sum(sample_counts[row["sample_id"]] for row in month_samples)
        month_metadata_rows.append(month_metadata)
        month_vectors.append(sample_matrix[indices].mean(axis=0, dtype=np.float64))
    month_matrix = np.vstack(month_vectors).astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_columns = vector_columns(embedding_dimension)

    sample_metadata_columns = list(ordered_samples[0])
    sample_csv_rows = [
        vector_row(row, vector, embedding_columns)
        for row, vector in zip(ordered_samples, sample_matrix, strict=True)
    ]
    atomic_write_csv(
        output_paths["sample_csv"],
        sample_metadata_columns + embedding_columns,
        sample_csv_rows,
    )
    atomic_savez(
        output_paths["sample_npz"],
        embeddings=sample_matrix,
        sample_ids=np.asarray([row["sample_id"] for row in ordered_samples]),
        months=np.asarray([row["month"] for row in ordered_samples]),
        month_indices=np.asarray(
            [int(row["month_index"]) for row in ordered_samples], dtype=np.int32
        ),
        replicate_ids=np.asarray(
            [int(row["replicate_id"]) for row in ordered_samples], dtype=np.int32
        ),
    )

    month_metadata_columns = list(month_metadata_rows[0])
    month_csv_rows = [
        vector_row(row, vector, embedding_columns)
        for row, vector in zip(month_metadata_rows, month_matrix, strict=True)
    ]
    atomic_write_csv(
        output_paths["month_csv"],
        month_metadata_columns + embedding_columns,
        month_csv_rows,
    )
    atomic_savez(
        output_paths["month_npz"],
        embeddings=month_matrix,
        months=np.asarray([row["month"] for row in month_metadata_rows]),
        month_indices=np.asarray(
            [int(row["month_index"]) for row in month_metadata_rows], dtype=np.int32
        ),
    )

    summary = {
        "experiment_id": args.experiment_id,
        "embedding_dir": str(embedding_dir.resolve()),
        "read_metadata": str(read_metadata_path.resolve()),
        "sample_metadata": str(sample_metadata_path.resolve()),
        "embedding_bundles": len(embedding_paths),
        "embedded_reads": len(seen_read_ids),
        "samples": len(ordered_samples),
        "months": len(month_metadata_rows),
        "embedding_dimension": embedding_dimension,
        "sample_pooling": "arithmetic mean of per-read embeddings",
        "month_pooling": "arithmetic mean of sample vectors",
        "embedding_provenance": sidecar_metadata,
        "outputs": {name: str(path.resolve()) for name, path in output_paths.items()},
    }
    temporary_summary = output_paths["summary"].with_name(
        f".{output_paths['summary'].name}.{os.getpid()}.tmp"
    )
    temporary_summary.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    temporary_summary.replace(output_paths["summary"])

    print(
        f"Pooled {len(seen_read_ids)} reads into "
        f"{len(ordered_samples)} sample vectors and {len(month_metadata_rows)} month vectors"
    )
    for path in output_paths.values():
        print(f"Wrote {path}")


def main() -> None:
    pool(parse_args())


if __name__ == "__main__":
    main()
