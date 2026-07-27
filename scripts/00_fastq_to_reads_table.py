#!/usr/bin/env python
"""Convert paired FASTQ files into per-file and combined read tables."""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import re
from contextlib import ExitStack
from pathlib import Path
from typing import Iterator, TextIO


FIELDNAMES = ["read_id", "timepoint", "pair", "sequence", "quality"]
FASTQ_NAME_PATTERN = re.compile(
    r"^(?P<timepoint>M\d+)_(?P<pair>R[12])\.(?:fastq|fq)(?:\.gz)?$",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reads-dir",
        default="simulated_reads/reads",
        help="Directory containing files named like M1_R1.fastq.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/tables",
        help="Directory for all_reads.csv and per_fastq CSV files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output tables.",
    )
    return parser.parse_args()


def open_fastq(path: Path) -> TextIO:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def fastq_records(path: Path) -> Iterator[tuple[str, str, str]]:
    with open_fastq(path) as handle:
        record_number = 0
        while True:
            header = handle.readline()
            if not header:
                break

            sequence = handle.readline()
            separator = handle.readline()
            quality = handle.readline()
            record_number += 1

            if not sequence or not separator or not quality:
                raise ValueError(
                    f"Incomplete FASTQ record {record_number} in {path}"
                )

            header = header.rstrip("\r\n")
            sequence = sequence.rstrip("\r\n")
            separator = separator.rstrip("\r\n")
            quality = quality.rstrip("\r\n")

            if not header.startswith("@"):
                raise ValueError(
                    f"Record {record_number} in {path} has an invalid header"
                )
            if not separator.startswith("+"):
                raise ValueError(
                    f"Record {record_number} in {path} has an invalid separator"
                )
            if not sequence:
                raise ValueError(
                    f"Record {record_number} in {path} has an empty sequence"
                )
            if len(sequence) != len(quality):
                raise ValueError(
                    f"Sequence/quality length mismatch in record {record_number} "
                    f"of {path}: {len(sequence)} != {len(quality)}"
                )

            read_id = header[1:].split(maxsplit=1)[0]
            if not read_id:
                raise ValueError(
                    f"Record {record_number} in {path} has an empty read ID"
                )
            yield read_id, sequence.upper(), quality


def fastq_sort_key(path: Path) -> tuple[int, int, str]:
    match = FASTQ_NAME_PATTERN.match(path.name)
    if match is None:
        return (10**9, 10**9, path.name)
    timepoint_index = int(match.group("timepoint")[1:])
    pair_index = int(match.group("pair")[1:])
    return timepoint_index, pair_index, path.name


def discover_fastq_files(reads_dir: Path) -> list[Path]:
    candidates = [
        path
        for path in reads_dir.iterdir()
        if path.is_file() and FASTQ_NAME_PATTERN.match(path.name)
    ]
    return sorted(candidates, key=fastq_sort_key)


def temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def convert(reads_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if not reads_dir.is_dir():
        raise NotADirectoryError(f"FASTQ directory not found: {reads_dir}")

    fastq_paths = discover_fastq_files(reads_dir)
    if not fastq_paths:
        raise FileNotFoundError(f"No M<number>_R1/R2 FASTQ files found in {reads_dir}")

    per_fastq_dir = output_dir / "per_fastq"
    combined_path = output_dir / "all_reads.csv"
    per_fastq_paths: dict[Path, Path] = {}
    for fastq_path in fastq_paths:
        match = FASTQ_NAME_PATTERN.match(fastq_path.name)
        if match is None:
            raise RuntimeError(f"Unexpected FASTQ filename: {fastq_path}")
        table_name = (
            f"{match.group('timepoint').upper()}_"
            f"{match.group('pair').upper()}.csv"
        )
        per_fastq_paths[fastq_path] = per_fastq_dir / table_name
    output_paths = [combined_path, *per_fastq_paths.values()]
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        examples = ", ".join(str(path) for path in existing[:3])
        raise FileExistsError(
            f"Output tables already exist; use --overwrite: {examples}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    per_fastq_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths = [temporary_path(path) for path in output_paths]
    seen_read_ids: set[str] = set()
    total_reads = 0
    counts: dict[str, int] = {}

    try:
        with ExitStack() as stack:
            combined_handle = stack.enter_context(
                temporary_path(combined_path).open(
                    "w", encoding="utf-8", newline=""
                )
            )
            combined_writer = csv.DictWriter(
                combined_handle, fieldnames=FIELDNAMES
            )
            combined_writer.writeheader()

            for fastq_path in fastq_paths:
                match = FASTQ_NAME_PATTERN.match(fastq_path.name)
                if match is None:
                    raise RuntimeError(f"Unexpected FASTQ filename: {fastq_path}")
                timepoint = match.group("timepoint").upper()
                pair = match.group("pair").upper()
                output_path = per_fastq_paths[fastq_path]
                output_handle = stack.enter_context(
                    temporary_path(output_path).open(
                        "w", encoding="utf-8", newline=""
                    )
                )
                output_writer = csv.DictWriter(
                    output_handle, fieldnames=FIELDNAMES
                )
                output_writer.writeheader()

                file_count = 0
                expected_pair_suffix = f"/{pair[1:]}"
                for raw_read_id, sequence, quality in fastq_records(fastq_path):
                    if not raw_read_id.endswith(expected_pair_suffix):
                        raise ValueError(
                            f"Read {raw_read_id} in {fastq_path} does not match "
                            f"the filename pair {pair}"
                        )
                    read_id = f"{timepoint}:{raw_read_id}"
                    if read_id in seen_read_ids:
                        raise ValueError(
                            f"Duplicate read_id across FASTQ files: {read_id}"
                        )
                    seen_read_ids.add(read_id)
                    row = {
                        "read_id": read_id,
                        "timepoint": timepoint,
                        "pair": pair,
                        "sequence": sequence,
                        "quality": quality,
                    }
                    output_writer.writerow(row)
                    combined_writer.writerow(row)
                    file_count += 1
                    total_reads += 1

                counts[fastq_path.name] = file_count

        for final_path in output_paths:
            temporary_path(final_path).replace(final_path)
    except Exception:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
        raise

    for fastq_path in fastq_paths:
        print(f"{fastq_path.name}: {counts[fastq_path.name]} reads")
    print(f"Wrote {len(per_fastq_paths)} per-FASTQ tables to {per_fastq_dir}")
    print(f"Wrote {combined_path} with {total_reads} reads")


def main() -> None:
    args = parse_args()
    convert(
        reads_dir=Path(args.reads_dir),
        output_dir=Path(args.output_dir),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
