#!/usr/bin/env python
"""Split the canonical read table into compressed, model-neutral chunks."""

from __future__ import annotations

import argparse
import csv
import gzip
import os
from pathlib import Path

from model_inputs import iter_read_records


CHUNK_COLUMNS = ["read_id", "timepoint", "pair", "sequence"]
MANIFEST_COLUMNS = [
    "chunk_id",
    "chunk_index",
    "chunk_file",
    "n_reads",
    "first_read_id",
    "last_read_id",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reads",
        default="outputs/tables/all_reads.csv",
        help="Canonical combined read table.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/embedding_chunks",
        help="Directory for compressed chunk CSV files.",
    )
    parser.add_argument(
        "--manifest",
        default="outputs/embedding_chunks/manifest.csv",
        help="Output chunk manifest.",
    )
    parser.add_argument("--reads-per-chunk", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def create_chunks(args: argparse.Namespace) -> None:
    reads_path = Path(args.reads)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest)
    if not reads_path.is_file():
        raise FileNotFoundError(f"Read table not found: {reads_path}")
    if args.reads_per_chunk <= 0:
        raise ValueError("--reads-per-chunk must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_chunks = sorted(output_dir.glob("reads_chunk_*.csv.gz"))
    if (existing_chunks or manifest_path.exists()) and not args.overwrite:
        raise FileExistsError(
            "Embedding chunks already exist; use --overwrite to replace them"
        )
    if args.overwrite:
        for path in existing_chunks:
            path.unlink()

    manifest_rows: list[dict[str, object]] = []
    chunk_handle = None
    chunk_writer = None
    chunk_path: Path | None = None
    chunk_temp_path: Path | None = None
    chunk_index = 0
    chunk_count = 0
    total_reads = 0
    first_read_id = ""
    last_read_id = ""

    def close_chunk() -> None:
        nonlocal chunk_handle, chunk_writer, chunk_path, chunk_temp_path
        if chunk_handle is None or chunk_path is None or chunk_temp_path is None:
            return
        chunk_handle.close()
        chunk_temp_path.replace(chunk_path)
        manifest_rows.append(
            {
                "chunk_id": f"reads_chunk_{chunk_index:04d}",
                "chunk_index": chunk_index,
                "chunk_file": chunk_path.as_posix(),
                "n_reads": chunk_count,
                "first_read_id": first_read_id,
                "last_read_id": last_read_id,
            }
        )
        chunk_handle = None
        chunk_writer = None
        chunk_path = None
        chunk_temp_path = None

    try:
        for record in iter_read_records(reads_path):
            if chunk_handle is None or chunk_count >= args.reads_per_chunk:
                close_chunk()
                chunk_index += 1
                chunk_count = 0
                first_read_id = record.read_id
                chunk_path = output_dir / f"reads_chunk_{chunk_index:04d}.csv.gz"
                chunk_temp_path = temporary_path(chunk_path)
                chunk_handle = gzip.open(
                    chunk_temp_path, "wt", encoding="utf-8", newline=""
                )
                chunk_writer = csv.DictWriter(
                    chunk_handle, fieldnames=CHUNK_COLUMNS
                )
                chunk_writer.writeheader()

            if chunk_writer is None:
                raise RuntimeError("Chunk writer was not initialized")
            chunk_writer.writerow(
                {
                    "read_id": record.read_id,
                    "timepoint": record.timepoint,
                    "pair": record.pair,
                    "sequence": record.sequence,
                }
            )
            chunk_count += 1
            total_reads += 1
            last_read_id = record.read_id
        close_chunk()
    except Exception:
        if chunk_handle is not None:
            chunk_handle.close()
        if chunk_temp_path is not None:
            chunk_temp_path.unlink(missing_ok=True)
        raise

    if not manifest_rows:
        raise ValueError(f"No reads found in {reads_path}")

    manifest_temp = temporary_path(manifest_path)
    with manifest_temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)
    manifest_temp.replace(manifest_path)
    print(
        f"Wrote {len(manifest_rows)} chunks containing {total_reads} reads "
        f"to {output_dir}"
    )
    print(f"Wrote {manifest_path}")


def main() -> None:
    create_chunks(parse_args())


if __name__ == "__main__":
    main()
