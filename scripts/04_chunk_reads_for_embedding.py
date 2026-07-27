#!/usr/bin/env python
"""Split simulated read FASTA into Arctic-ready embedding chunks."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from sim_utils import fasta_read_id, fasta_records, load_config, project_root, read_csv, wrap_fasta, write_csv


def load_read_metadata_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    rows = read_csv(path)
    read_ids = {row["read_id"] for row in rows}
    if len(read_ids) != len(rows):
        raise ValueError(f"Read metadata has duplicate read_id values: {path}")
    return read_ids


def chunk_reads(
    reads_path: Path,
    output_dir: Path,
    manifest_path: Path,
    reads_per_chunk: int,
    chunk_prefix: str,
    metadata_read_ids: set[str] | None = None,
) -> tuple[int, int]:
    if reads_per_chunk <= 0:
        raise ValueError("reads_per_chunk must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_chunk in output_dir.glob(f"{chunk_prefix}_*.fasta.gz"):
        old_chunk.unlink()

    manifest_rows: list[dict[str, object]] = []

    chunk_index = 0
    chunk_count = 0
    total_reads = 0
    first_read_id = ""
    last_read_id = ""
    chunk_handle = None
    chunk_path: Path | None = None

    try:
        for header, sequence in fasta_records(reads_path):
            read_id = fasta_read_id(header)
            if metadata_read_ids is not None and read_id not in metadata_read_ids:
                raise ValueError(f"Read {read_id} is missing from read metadata")

            if chunk_handle is None or chunk_count >= reads_per_chunk:
                if chunk_handle is not None:
                    chunk_handle.close()
                    manifest_rows.append(
                        {
                            "chunk_id": f"{chunk_prefix}_{chunk_index:04d}",
                            "chunk_index": chunk_index,
                            "chunk_file": chunk_path.relative_to(project_root()).as_posix(),
                            "n_reads": chunk_count,
                            "first_read_id": first_read_id,
                            "last_read_id": last_read_id,
                        }
                    )

                chunk_index += 1
                chunk_count = 0
                first_read_id = read_id
                chunk_path = output_dir / f"{chunk_prefix}_{chunk_index:04d}.fasta.gz"
                chunk_handle = gzip.open(chunk_path, "wt", encoding="utf-8")

            chunk_handle.write(f">{header}\n")
            chunk_handle.write(wrap_fasta(sequence) + "\n")
            chunk_count += 1
            total_reads += 1
            last_read_id = read_id

        if chunk_handle is not None:
            chunk_handle.close()
            manifest_rows.append(
                {
                    "chunk_id": f"{chunk_prefix}_{chunk_index:04d}",
                    "chunk_index": chunk_index,
                    "chunk_file": chunk_path.relative_to(project_root()).as_posix(),
                    "n_reads": chunk_count,
                    "first_read_id": first_read_id,
                    "last_read_id": last_read_id,
                }
            )
    finally:
        if chunk_handle is not None and not chunk_handle.closed:
            chunk_handle.close()

    if metadata_read_ids is not None and total_reads != len(metadata_read_ids):
        raise ValueError(
            f"Read count mismatch: FASTA has {total_reads} reads, metadata has {len(metadata_read_ids)} rows"
        )

    write_csv(
        manifest_path,
        ["chunk_id", "chunk_index", "chunk_file", "n_reads", "first_read_id", "last_read_id"],
        manifest_rows,
    )
    return len(manifest_rows), total_reads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/dry_run_simulation.json",
        help="Path to simulation config JSON.",
    )
    parser.add_argument(
        "--reads",
        default=None,
        help="Input simulated reads FASTA/FASTA.GZ. Defaults to data/simulated_reads/{experiment_id}_reads.fasta.gz.",
    )
    parser.add_argument(
        "--read-metadata",
        default="metadata/read_metadata.csv",
        help="Read metadata CSV used to verify read IDs and counts.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for read chunks. Defaults to data/read_chunks/{experiment_id}.",
    )
    parser.add_argument(
        "--manifest",
        default="metadata/read_chunk_manifest.csv",
        help="Output chunk manifest CSV.",
    )
    parser.add_argument(
        "--reads-per-chunk",
        type=int,
        default=None,
        help="Reads per chunk. Defaults to config embedding_chunks.reads_per_chunk.",
    )
    args = parser.parse_args()

    root = project_root()
    config = load_config(root / args.config)
    experiment_id = config["experiment_id"]
    chunk_config = config.get("embedding_chunks", {})

    reads_path = root / (args.reads or f"data/simulated_reads/{experiment_id}_reads.fasta.gz")
    output_dir = root / (args.output_dir or f"data/read_chunks/{experiment_id}")
    manifest_path = root / args.manifest
    reads_per_chunk = args.reads_per_chunk or int(chunk_config.get("reads_per_chunk", 1000))
    chunk_prefix = chunk_config.get("chunk_prefix", f"{experiment_id}_chunk")
    metadata_path = root / args.read_metadata if args.read_metadata else None

    if not reads_path.exists():
        raise FileNotFoundError(f"Input reads not found: {reads_path}")
    if metadata_path is not None and not metadata_path.exists():
        raise FileNotFoundError(f"Read metadata not found: {metadata_path}")

    metadata_read_ids = load_read_metadata_ids(metadata_path)
    chunk_total, read_total = chunk_reads(
        reads_path=reads_path,
        output_dir=output_dir,
        manifest_path=manifest_path,
        reads_per_chunk=reads_per_chunk,
        chunk_prefix=chunk_prefix,
        metadata_read_ids=metadata_read_ids,
    )

    print(f"Wrote {chunk_total} chunks to {output_dir}")
    print(f"Wrote {manifest_path} ({chunk_total} rows, {read_total} reads)")


if __name__ == "__main__":
    main()
