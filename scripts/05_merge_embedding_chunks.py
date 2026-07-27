#!/usr/bin/env python
"""Merge validated embedding chunks into the required read-level outputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--chunk-manifest",
        default="outputs/embedding_chunks/manifest.csv",
    )
    parser.add_argument(
        "--chunk-dir",
        default=None,
        help="Defaults to outputs/embedding_chunk_results/{model_name}.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to outputs/embeddings/{model_name}.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Chunk manifest is empty: {path}")
    return sorted(rows, key=lambda row: int(row["chunk_index"]))


def merge(args: argparse.Namespace) -> None:
    import numpy as np

    manifest_path = Path(args.chunk_manifest)
    chunk_dir = Path(
        args.chunk_dir
        or f"outputs/embedding_chunk_results/{args.model_name}"
    )
    output_dir = Path(
        args.output_dir or f"outputs/embeddings/{args.model_name}"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Chunk manifest not found: {manifest_path}")
    manifest_rows = read_manifest(manifest_path)
    chunk_paths = [
        chunk_dir / f"{row['chunk_id']}.npz" for row in manifest_rows
    ]
    missing = [path for path in chunk_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} embedding chunks are missing; first: {missing[0]}"
        )

    embeddings_path = output_dir / "read_embeddings.npy"
    metadata_path = output_dir / "read_metadata.csv"
    summary_path = output_dir / "embedding_manifest.json"
    existing = [
        path
        for path in (embeddings_path, metadata_path, summary_path)
        if path.exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Merged outputs exist; use --overwrite to replace them"
        )

    total_reads = sum(int(row["n_reads"]) for row in manifest_rows)
    first_sidecar = json.loads(
        chunk_paths[0].with_suffix(".json").read_text(encoding="utf-8")
    )
    dimension = int(first_sidecar["embedding_dimension"])
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_embeddings = embeddings_path.with_name(
        f".{embeddings_path.name}.{os.getpid()}.tmp"
    )
    temporary_metadata = metadata_path.with_name(
        f".{metadata_path.name}.{os.getpid()}.tmp"
    )
    matrix = np.lib.format.open_memmap(
        temporary_embeddings,
        mode="w+",
        dtype=np.float32,
        shape=(total_reads, dimension),
    )
    seen_ids: set[str] = set()
    offset = 0

    try:
        with temporary_metadata.open(
            "w", encoding="utf-8", newline=""
        ) as metadata_handle:
            writer = csv.DictWriter(
                metadata_handle,
                fieldnames=[
                    "embedding_index",
                    "read_id",
                    "timepoint",
                    "pair",
                    "sequence_length",
                ],
            )
            writer.writeheader()
            for manifest_row, chunk_path in zip(
                manifest_rows, chunk_paths, strict=True
            ):
                sidecar_path = chunk_path.with_suffix(".json")
                if not sidecar_path.is_file():
                    raise FileNotFoundError(
                        f"Missing chunk sidecar: {sidecar_path}"
                    )
                sidecar = json.loads(
                    sidecar_path.read_text(encoding="utf-8")
                )
                comparable_keys = (
                    "script_revision",
                    "model_name",
                    "model_path",
                    "embedding_dimension",
                    "input_transform",
                    "token_pooling",
                )
                for key in comparable_keys:
                    if sidecar.get(key) != first_sidecar.get(key):
                        raise ValueError(
                            f"Inconsistent {key} in {sidecar_path}"
                        )

                with np.load(chunk_path, allow_pickle=False) as bundle:
                    embeddings = bundle["embeddings"]
                    read_ids = bundle["read_ids"].astype(str)
                    timepoints = bundle["timepoints"].astype(str)
                    pairs = bundle["pairs"].astype(str)
                    lengths = bundle["sequence_lengths"].astype(np.int32)
                    expected = int(manifest_row["n_reads"])
                    if embeddings.shape != (expected, dimension):
                        raise ValueError(
                            f"Unexpected shape in {chunk_path}: "
                            f"{embeddings.shape}"
                        )
                    if not np.isfinite(embeddings).all():
                        raise ValueError(
                            f"Non-finite values in {chunk_path}"
                        )
                    arrays = (read_ids, timepoints, pairs, lengths)
                    if any(len(array) != expected for array in arrays):
                        raise ValueError(
                            f"Metadata length mismatch in {chunk_path}"
                        )
                    if read_ids[0] != manifest_row["first_read_id"]:
                        raise ValueError(
                            f"First read ID mismatch in {chunk_path}"
                        )
                    if read_ids[-1] != manifest_row["last_read_id"]:
                        raise ValueError(
                            f"Last read ID mismatch in {chunk_path}"
                        )

                    matrix[offset : offset + expected] = embeddings
                    for local_index in range(expected):
                        read_id = str(read_ids[local_index])
                        if read_id in seen_ids:
                            raise ValueError(
                                f"Duplicate embedded read ID: {read_id}"
                            )
                        seen_ids.add(read_id)
                        writer.writerow(
                            {
                                "embedding_index": offset + local_index,
                                "read_id": read_id,
                                "timepoint": str(timepoints[local_index]),
                                "pair": str(pairs[local_index]),
                                "sequence_length": int(lengths[local_index]),
                            }
                        )
                    offset += expected
                print(f"Merged {chunk_path}", flush=True)

        matrix.flush()
        del matrix
        matrix = None
        if offset != total_reads or len(seen_ids) != total_reads:
            raise RuntimeError("Merged read count does not match manifest")
        temporary_embeddings.replace(embeddings_path)
        temporary_metadata.replace(metadata_path)
    except Exception:
        if matrix is not None:
            del matrix
        temporary_embeddings.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
        raise

    summary = {
        "model_name": args.model_name,
        "model_path": first_sidecar.get("model_path"),
        "script_revision": first_sidecar["script_revision"],
        "n_reads": total_reads,
        "embedding_dimension": dimension,
        "dtype": "float32",
        "chunk_count": len(chunk_paths),
        "read_embeddings": str(embeddings_path.resolve()),
        "read_metadata": str(metadata_path.resolve()),
        "input_transform": first_sidecar["input_transform"],
        "token_pooling": first_sidecar.get("token_pooling"),
    }
    temporary_summary = summary_path.with_name(
        f".{summary_path.name}.{os.getpid()}.tmp"
    )
    temporary_summary.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    temporary_summary.replace(summary_path)
    print(f"Wrote {embeddings_path} with shape ({total_reads}, {dimension})")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {summary_path}")


def main() -> None:
    merge(parse_args())


if __name__ == "__main__":
    main()
