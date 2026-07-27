#!/usr/bin/env python
"""Mean-pool merged read embeddings into one vector per timepoint."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--embedding-dir",
        default=None,
        help="Defaults to outputs/embeddings/{model_name}.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to outputs/pooled/{model_name}.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    )


def read_metadata(path: Path, n_embeddings: int) -> dict[str, list[int]]:
    indices_by_timepoint: dict[str, list[int]] = defaultdict(list)
    seen_read_ids: set[str] = set()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"embedding_index", "read_id", "timepoint"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing metadata columns in {path}: {sorted(missing)}")

        for expected_index, row in enumerate(reader):
            embedding_index = int(row["embedding_index"])
            if embedding_index != expected_index:
                raise ValueError(
                    f"Non-contiguous embedding_index in {path}: "
                    f"expected {expected_index}, observed {embedding_index}"
                )
            read_id = row["read_id"]
            if read_id in seen_read_ids:
                raise ValueError(f"Duplicate read_id in {path}: {read_id}")
            seen_read_ids.add(read_id)
            indices_by_timepoint[row["timepoint"]].append(embedding_index)

    if len(seen_read_ids) != n_embeddings:
        raise ValueError(
            f"Embedding/metadata row mismatch: {n_embeddings} embeddings and "
            f"{len(seen_read_ids)} metadata rows"
        )
    if not indices_by_timepoint:
        raise ValueError(f"No timepoints found in {path}")
    return dict(indices_by_timepoint)


def embedding_columns(dimension: int) -> list[str]:
    width = max(3, len(str(dimension - 1)))
    return [f"embedding_{index:0{width}d}" for index in range(dimension)]


def pool(args: argparse.Namespace) -> None:
    embedding_dir = Path(
        args.embedding_dir or f"outputs/embeddings/{args.model_name}"
    )
    output_dir = Path(args.output_dir or f"outputs/pooled/{args.model_name}")
    embeddings_path = embedding_dir / "read_embeddings.npy"
    metadata_path = embedding_dir / "read_metadata.csv"
    embedding_manifest_path = embedding_dir / "embedding_manifest.json"
    output_path = output_dir / "timepoint_embeddings.csv"
    pooling_manifest_path = output_dir / "pooling_manifest.json"

    for path in (embeddings_path, metadata_path, embedding_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    existing = [
        path for path in (output_path, pooling_manifest_path) if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError("Pooled outputs exist; use --overwrite to replace them")

    source_manifest = json.loads(
        embedding_manifest_path.read_text(encoding="utf-8")
    )
    if source_manifest.get("model_name") != args.model_name:
        raise ValueError(
            f"Model mismatch: requested {args.model_name!r}, manifest contains "
            f"{source_manifest.get('model_name')!r}"
        )

    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix: {embeddings_path}")
    n_reads, dimension = embeddings.shape
    if n_reads != int(source_manifest["n_reads"]):
        raise ValueError("Embedding row count disagrees with embedding manifest")
    if dimension != int(source_manifest["embedding_dimension"]):
        raise ValueError("Embedding dimension disagrees with embedding manifest")

    indices_by_timepoint = read_metadata(metadata_path, n_reads)
    timepoints = sorted(indices_by_timepoint, key=natural_key)
    pooled_vectors: list[np.ndarray] = []
    counts: list[int] = []
    for timepoint in timepoints:
        indices = np.asarray(indices_by_timepoint[timepoint], dtype=np.int64)
        vector = embeddings[indices].mean(axis=0, dtype=np.float64)
        if not np.isfinite(vector).all():
            raise ValueError(f"Non-finite pooled vector for {timepoint}")
        pooled_vectors.append(vector.astype(np.float32))
        counts.append(len(indices))
        print(f"Pooled {len(indices)} reads for {timepoint}", flush=True)

    pooled_matrix = np.vstack(pooled_vectors)
    columns = embedding_columns(dimension)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.tmp"
    )
    with temporary_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timepoint", "n_reads", *columns])
        for timepoint, count, vector in zip(
            timepoints, counts, pooled_matrix, strict=True
        ):
            writer.writerow(
                [
                    timepoint,
                    count,
                    *(format(float(value), ".9g") for value in vector),
                ]
            )
    temporary_output.replace(output_path)

    pooling_manifest = {
        "model_name": args.model_name,
        "pooling": "arithmetic mean of all read-level embeddings per timepoint",
        "n_timepoints": len(timepoints),
        "timepoints": timepoints,
        "reads_per_timepoint": dict(zip(timepoints, counts, strict=True)),
        "embedding_dimension": dimension,
        "source_embeddings": str(embeddings_path.resolve()),
        "source_metadata": str(metadata_path.resolve()),
        "output": str(output_path.resolve()),
    }
    temporary_manifest = pooling_manifest_path.with_name(
        f".{pooling_manifest_path.name}.{os.getpid()}.tmp"
    )
    temporary_manifest.write_text(
        json.dumps(pooling_manifest, indent=2) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(pooling_manifest_path)
    print(f"Wrote {output_path} with shape {pooled_matrix.shape}")
    print(f"Wrote {pooling_manifest_path}")


def main() -> None:
    pool(parse_args())


if __name__ == "__main__":
    main()
