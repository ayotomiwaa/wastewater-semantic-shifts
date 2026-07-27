"""Shared helpers for the wastewater semantic-shift dry-run simulation."""

from __future__ import annotations

import csv
import gzip
import json
import random
from pathlib import Path
from typing import Any, Iterable


DNA_BASES = ("A", "C", "G", "T")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {
        "experiment_id",
        "random_seed",
        "synthetic_reference",
        "read_simulation",
        "variants",
        "months",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    genome_length = int(config["synthetic_reference"]["genome_length"])
    if genome_length <= 0:
        raise ValueError("synthetic_reference.genome_length must be positive")

    variant_ids = [variant["variant_id"] for variant in config["variants"]]
    if len(variant_ids) != len(set(variant_ids)):
        raise ValueError("variant_id values must be unique")

    panel_ids = [panel["panel_id"] for panel in config.get("panels", [])]
    if len(panel_ids) != len(set(panel_ids)):
        raise ValueError("panel_id values must be unique")

    for variant in config["variants"]:
        seen_positions: set[int] = set()
        for mutation in variant.get("explicit_mutations", []):
            if isinstance(mutation, int):
                position = mutation
                alt_base = None
            else:
                position = int(mutation["position"])
                alt_base = mutation.get("alt")
            if position < 0 or position >= genome_length:
                raise ValueError(
                    f"{variant['variant_id']} mutation position is out of bounds: {position}"
                )
            if position in seen_positions:
                raise ValueError(
                    f"{variant['variant_id']} has a duplicate mutation position: {position}"
                )
            seen_positions.add(position)
            if alt_base is not None and alt_base not in DNA_BASES:
                raise ValueError(
                    f"{variant['variant_id']} has invalid alt base {alt_base!r} at {position}"
                )

    variant_set = set(variant_ids)
    panel_set = set(panel_ids)
    for month in config["months"]:
        mixture = month["mixture"]
        unknown = sorted(set(mixture).difference(variant_set))
        missing_variants = sorted(variant_set.difference(mixture))
        total = sum(float(value) for value in mixture.values())
        if unknown:
            raise ValueError(f"{month['month']} has unknown variants: {unknown}")
        if missing_variants:
            raise ValueError(f"{month['month']} is missing variants: {missing_variants}")
        if abs(total - 100.0) > 1e-9:
            raise ValueError(f"{month['month']} mixture sums to {total}, expected 100")
        panel_id = month.get("panel_id")
        if panel_id is not None and panel_id not in panel_set:
            raise ValueError(f"{month['month']} references unknown panel_id {panel_id!r}")


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def write_csv(path: str | Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def open_text_maybe_gzip(path: str | Path, mode: str = "rt"):
    input_path = Path(path)
    if input_path.suffix == ".gz":
        return gzip.open(input_path, mode, encoding="utf-8")
    return input_path.open(mode, encoding="utf-8")


def fasta_records(path: str | Path):
    header: str | None = None
    sequence_parts: list[str] = []
    with open_text_maybe_gzip(path, "rt") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence_parts)
                header = line[1:]
                sequence_parts = []
            else:
                sequence_parts.append(line)
        if header is not None:
            yield header, "".join(sequence_parts)


def fasta_read_id(header: str) -> str:
    return header.split(maxsplit=1)[0]


def random_dna(length: int, rng: random.Random, alphabet: str = "ACGT") -> str:
    bases = tuple(alphabet)
    return "".join(rng.choice(bases) for _ in range(length))


def mutate_sequence(sequence: str, mutation_fraction: float, rng: random.Random) -> str:
    if mutation_fraction <= 0:
        return sequence

    bases = list(sequence)
    mutation_count = max(1, round(len(bases) * mutation_fraction))
    mutation_count = min(mutation_count, len(bases))
    for position in rng.sample(range(len(bases)), mutation_count):
        current = bases[position]
        choices = [base for base in DNA_BASES if base != current]
        bases[position] = rng.choice(choices)
    return "".join(bases)


def wrap_fasta(sequence: str, width: int = 80) -> str:
    return "\n".join(sequence[index : index + width] for index in range(0, len(sequence), width))


def weighted_choice(weights: dict[str, float], rng: random.Random) -> str:
    total = sum(weights.values())
    threshold = rng.uniform(0, total)
    cumulative = 0.0
    for label, weight in weights.items():
        cumulative += weight
        if threshold <= cumulative:
            return label
    return next(reversed(weights))
