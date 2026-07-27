"""Shared model-input adapters for wastewater short-read embeddings."""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence


READ_COLUMNS = ("read_id", "timepoint", "pair", "sequence", "quality")
DNA_ALPHABET = frozenset("ACGTN")


@dataclass(frozen=True)
class ReadRecord:
    read_id: str
    timepoint: str
    pair: str
    sequence: str
    quality: str


def load_model_config(path: str | Path) -> dict[str, dict[str, object]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict) or not config:
        raise ValueError(f"Model config must be a non-empty object: {path}")
    return config


def iter_read_records(path: str | Path) -> Iterator[ReadRecord]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(READ_COLUMNS):
            raise ValueError(
                f"Expected columns {list(READ_COLUMNS)} in {input_path}; "
                f"found {reader.fieldnames}"
            )
        for row_number, row in enumerate(reader, start=2):
            sequence = row["sequence"].upper()
            invalid = sorted(set(sequence) - DNA_ALPHABET)
            if invalid:
                raise ValueError(
                    f"Unsupported bases at row {row_number}: {invalid}"
                )
            if not sequence:
                raise ValueError(f"Empty sequence at row {row_number}")
            if len(sequence) != len(row["quality"]):
                raise ValueError(
                    f"Sequence/quality mismatch at row {row_number}: "
                    f"{len(sequence)} != {len(row['quality'])}"
                )
            if row["pair"] not in {"R1", "R2"}:
                raise ValueError(
                    f"Unsupported pair at row {row_number}: {row['pair']!r}"
                )
            if not row["read_id"].startswith(f"{row['timepoint']}:"):
                raise ValueError(
                    f"read_id/timepoint mismatch at row {row_number}: "
                    f"{row['read_id']!r}"
                )
            yield ReadRecord(
                read_id=row["read_id"],
                timepoint=row["timepoint"],
                pair=row["pair"],
                sequence=sequence,
                quality=row["quality"],
            )


def sequence_to_kmers(sequence: str, kmer_size: int) -> str:
    if kmer_size <= 0:
        raise ValueError("kmer_size must be positive")
    if len(sequence) < kmer_size:
        raise ValueError(
            f"Sequence length {len(sequence)} is shorter than k={kmer_size}"
        )
    return " ".join(
        sequence[index : index + kmer_size]
        for index in range(len(sequence) - kmer_size + 1)
    )


def prepare_sequence(
    sequence: str,
    model_config: dict[str, object],
) -> str:
    transform = model_config["input_transform"]
    if transform == "raw_sequence":
        return sequence
    if transform == "overlapping_kmers":
        return sequence_to_kmers(sequence, int(model_config["kmer_size"]))
    raise ValueError(
        f"Model transform {transform!r} does not produce tokenizer text"
    )


def iter_model_batches(
    reads_path: str | Path,
    model_config: dict[str, object],
    batch_size: int,
) -> Iterator[tuple[list[ReadRecord], list[str]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    records: list[ReadRecord] = []
    model_inputs: list[str] = []
    for record in iter_read_records(reads_path):
        records.append(record)
        model_inputs.append(prepare_sequence(record.sequence, model_config))
        if len(records) == batch_size:
            yield records, model_inputs
            records = []
            model_inputs = []
    if records:
        yield records, model_inputs


def kmer_vocabulary(kmer_size: int) -> tuple[str, ...]:
    if kmer_size <= 0:
        raise ValueError("kmer_size must be positive")
    return tuple(
        "".join(bases)
        for bases in itertools.product("ACGT", repeat=kmer_size)
    )


def normalized_kmer_frequencies(
    sequence: str,
    vocabulary: Sequence[str],
) -> list[float]:
    if not vocabulary:
        raise ValueError("vocabulary must not be empty")
    kmer_size = len(vocabulary[0])
    if any(len(kmer) != kmer_size for kmer in vocabulary):
        raise ValueError("All vocabulary entries must have the same length")

    index = {kmer: position for position, kmer in enumerate(vocabulary)}
    counts = [0.0] * len(vocabulary)
    valid_windows = 0
    for start in range(len(sequence) - kmer_size + 1):
        kmer = sequence[start : start + kmer_size]
        position = index.get(kmer)
        if position is None:
            continue
        counts[position] += 1.0
        valid_windows += 1
    if valid_windows == 0:
        raise ValueError("Sequence contains no canonical k-mer windows")
    return [count / valid_windows for count in counts]
