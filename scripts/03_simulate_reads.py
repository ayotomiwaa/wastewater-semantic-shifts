#!/usr/bin/env python
"""Simulate synthetic variant FASTA files and wastewater reads for the dry run."""

from __future__ import annotations

import argparse
import gzip
import random
from pathlib import Path

from sim_utils import (
    DNA_BASES,
    ensure_dirs,
    load_config,
    project_root,
    random_dna,
    read_csv,
    weighted_choice,
    wrap_fasta,
    write_csv,
)


def deterministic_alt_base(reference_base: str, variant_id: str, position: int, seed: int) -> str:
    choices = [base for base in DNA_BASES if base != reference_base]
    offset = (seed + position + sum(ord(char) for char in variant_id)) % len(choices)
    return choices[offset]


def mutate_sequence_with_fraction(
    sequence: str,
    mutation_fraction: float,
    rng: random.Random,
) -> tuple[str, list[int]]:
    if mutation_fraction <= 0:
        return sequence, []

    bases = list(sequence)
    mutation_count = max(1, round(len(bases) * mutation_fraction))
    mutation_count = min(mutation_count, len(bases))
    positions = sorted(rng.sample(range(len(bases)), mutation_count))
    for position in positions:
        current = bases[position]
        choices = [base for base in DNA_BASES if base != current]
        bases[position] = rng.choice(choices)
    return "".join(bases), positions


def mutate_sequence_with_explicit_sites(
    sequence: str,
    variant_id: str,
    explicit_mutations: list[object],
    seed: int,
) -> tuple[str, list[int]]:
    bases = list(sequence)
    positions: list[int] = []
    for mutation in explicit_mutations:
        if isinstance(mutation, int):
            position = mutation
            alt_base = None
        else:
            position = int(mutation["position"])
            alt_base = mutation.get("alt")
        reference_base = sequence[position]
        if alt_base is None or alt_base == reference_base:
            alt_base = deterministic_alt_base(reference_base, variant_id, position, seed)
        bases[position] = alt_base
        positions.append(position)
    return "".join(bases), sorted(positions)


def build_variant_sequences(config: dict) -> tuple[dict[str, str], dict[str, list[int]], dict[str, str]]:
    reference_cfg = config["synthetic_reference"]
    base_seed = int(config["random_seed"])
    genome_length = int(reference_cfg["genome_length"])
    alphabet = reference_cfg.get("alphabet", "ACGT")

    reference_rng = random.Random(base_seed)
    reference = random_dna(genome_length, reference_rng, alphabet=alphabet)
    sequences = {"reference": reference}
    mutation_positions: dict[str, list[int]] = {"reference": []}
    mutation_sources: dict[str, str] = {"reference": "reference"}

    for index, variant in enumerate(config["variants"], start=1):
        variant_id = variant["variant_id"]
        if variant_id == "reference":
            sequences[variant_id] = reference
            mutation_positions[variant_id] = []
            mutation_sources[variant_id] = "reference"
            continue
        explicit_mutations = variant.get("explicit_mutations", [])
        if explicit_mutations:
            mutated, positions = mutate_sequence_with_explicit_sites(
                reference,
                variant_id,
                explicit_mutations,
                base_seed + index * 7919,
            )
            mutation_sources[variant_id] = "explicit_mutations"
        else:
            rng = random.Random(base_seed + index * 7919)
            mutated, positions = mutate_sequence_with_fraction(
                reference,
                float(variant["mutation_fraction"]),
                rng,
            )
            mutation_sources[variant_id] = "mutation_fraction"
        sequences[variant_id] = mutated
        mutation_positions[variant_id] = positions
    return sequences, mutation_positions, mutation_sources


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def intervals_to_start_ranges(
    intervals: list[tuple[int, int]],
    genome_length: int,
    read_length: int,
) -> list[tuple[int, int]]:
    max_start = genome_length - read_length
    if max_start < 0:
        raise ValueError("read_length cannot exceed the genome length")

    start_ranges: list[tuple[int, int]] = []
    for interval_start, interval_end in intervals:
        if interval_end <= interval_start:
            continue
        lower = max(0, interval_start - read_length + 1)
        upper = min(max_start, interval_end - 1)
        if lower <= upper:
            start_ranges.append((lower, upper))
    return merge_intervals(sorted(start_ranges))


def build_sampling_panels(
    config: dict,
    mutation_positions: dict[str, list[int]],
) -> dict[str, dict[str, object]]:
    panels: dict[str, dict[str, object]] = {}
    genome_length = int(config["synthetic_reference"]["genome_length"])
    read_length = int(config["read_simulation"]["read_length"])

    for panel in config.get("panels", []):
        panel_id = panel["panel_id"]
        panel_kind = panel.get("kind", "intervals")
        display_name = panel.get("display_name", panel_id)
        source_variants = panel.get("source_variants", [])

        if panel_kind == "intervals":
            intervals = [
                (int(interval_start), int(interval_end))
                for interval_start, interval_end in panel["intervals"]
            ]
        elif panel_kind == "mutation_sites":
            source_variants = source_variants or [
                variant["variant_id"]
                for variant in config["variants"]
                if variant["variant_id"] != "reference"
            ]
            window_radius = int(panel.get("window_radius", 0))
            site_interval = panel.get("site_interval")
            if site_interval is not None:
                site_start = int(site_interval[0])
                site_end = int(site_interval[1])
            else:
                site_start = 0
                site_end = genome_length
            sites = sorted(
                {
                    position
                    for variant_id in source_variants
                    for position in mutation_positions.get(variant_id, [])
                    if site_start <= position < site_end
                }
            )
            intervals = [
                (
                    max(0, position - window_radius),
                    min(genome_length, position + window_radius + 1),
                )
                for position in sites
            ]
        else:
            raise ValueError(f"Unsupported panel kind {panel_kind!r} for {panel_id}")

        merged_intervals = merge_intervals(sorted(intervals))
        start_ranges = intervals_to_start_ranges(merged_intervals, genome_length, read_length)
        if not start_ranges:
            raise ValueError(f"Panel {panel_id} produced no valid read start positions")

        panels[panel_id] = {
            "panel_id": panel_id,
            "display_name": display_name,
            "kind": panel_kind,
            "intervals": merged_intervals,
            "start_ranges": start_ranges,
            "source_variants": ",".join(source_variants),
        }
    return panels


def write_mutation_catalog(
    output_path: Path,
    experiment_id: str,
    reference: str,
    sequences: dict[str, str],
    mutation_positions: dict[str, list[int]],
    mutation_sources: dict[str, str],
) -> None:
    rows: list[dict[str, object]] = []
    for variant_id, positions in mutation_positions.items():
        for mutation_rank, position in enumerate(positions, start=1):
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "variant_id": variant_id,
                    "mutation_source": mutation_sources[variant_id],
                    "mutation_rank": mutation_rank,
                    "position_0based": position,
                    "reference_base": reference[position],
                    "variant_base": sequences[variant_id][position],
                }
            )
    write_csv(
        output_path,
        [
            "experiment_id",
            "variant_id",
            "mutation_source",
            "mutation_rank",
            "position_0based",
            "reference_base",
            "variant_base",
        ],
        rows,
    )


def write_variant_fastas(output_dir: Path, experiment_id: str, sequences: dict[str, str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = output_dir / f"{experiment_id}_reference.fasta"
    variants_path = output_dir / f"{experiment_id}_variants.fasta"

    with reference_path.open("w", encoding="utf-8") as handle:
        handle.write(f">{experiment_id}|reference|synthetic\n")
        handle.write(wrap_fasta(sequences["reference"]) + "\n")

    with variants_path.open("w", encoding="utf-8") as handle:
        for variant_id, sequence in sequences.items():
            handle.write(f">{experiment_id}|{variant_id}|synthetic\n")
            handle.write(wrap_fasta(sequence) + "\n")


def sample_read(
    sequence: str,
    read_length: int,
    rng: random.Random,
    start_ranges: list[tuple[int, int]] | None = None,
) -> tuple[int, int, str]:
    if read_length > len(sequence):
        raise ValueError("read_length cannot be longer than synthetic genome length")
    max_start = len(sequence) - read_length
    if start_ranges:
        lengths = [upper - lower + 1 for lower, upper in start_ranges]
        choice = rng.randint(1, sum(lengths))
        cumulative = 0
        start = 0
        for (lower, upper), length in zip(start_ranges, lengths, strict=True):
            cumulative += length
            if choice <= cumulative:
                start = rng.randint(lower, upper)
                break
    else:
        start = rng.randint(0, max_start)
    end = start + read_length
    return start, end, sequence[start:end]


def simulate_reads(
    config: dict,
    sample_rows: list[dict[str, str]],
    sequences: dict[str, str],
    panels: dict[str, dict[str, object]],
    reads_path: Path,
    read_metadata_path: Path,
) -> int:
    variant_ids = [variant["variant_id"] for variant in config["variants"]]
    mixture_fields = [f"{variant_id}_percent" for variant_id in variant_ids]
    read_length = int(config["read_simulation"]["read_length"])
    standard_sample_fields = {
        "experiment_id",
        "sample_id",
        "month",
        "month_index",
        "replicate_id",
        "dominant_voc",
        "n_reads",
        "simulation_seed",
    }
    extra_sample_fields = [
        field
        for field in sample_rows[0]
        if field not in standard_sample_fields and field not in mixture_fields
        and field not in {"panel_id", "panel_label"}
    ]
    read_metadata_rows: list[dict[str, object]] = []
    total_reads = 0

    reads_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(reads_path, "wt", encoding="utf-8") as reads_handle:
        for sample in sample_rows:
            rng = random.Random(int(sample["simulation_seed"]))
            weights = {
                variant_id: float(sample[f"{variant_id}_percent"])
                for variant_id in variant_ids
                if float(sample[f"{variant_id}_percent"]) > 0
            }
            n_reads = int(sample["n_reads"])
            panel_id = sample.get("panel_id", "")
            panel = panels.get(panel_id) if panel_id else None
            for read_index in range(1, n_reads + 1):
                variant_id = weighted_choice(weights, rng)
                start, end, read_sequence = sample_read(
                    sequences[variant_id],
                    read_length,
                    rng,
                    start_ranges=panel["start_ranges"] if panel else None,
                )
                read_id = f"{sample['sample_id']}_read_{read_index:06d}"
                reads_handle.write(f">{read_id} sample_id={sample['sample_id']} variant_source={variant_id}\n")
                reads_handle.write(wrap_fasta(read_sequence) + "\n")
                read_metadata_rows.append(
                    {
                        "read_id": read_id,
                        "sample_id": sample["sample_id"],
                        "month": sample["month"],
                        "month_index": sample["month_index"],
                        "replicate_id": sample["replicate_id"],
                        "variant_source": variant_id,
                        "dominant_voc": sample["dominant_voc"],
                        "simulation_seed": sample["simulation_seed"],
                        "read_start_0based": start,
                        "read_end_0based": end,
                        "read_length": read_length,
                        "panel_id": panel_id,
                        "panel_label": panel["display_name"] if panel else "",
                        "panel_kind": panel["kind"] if panel else "",
                        **{field: sample[field] for field in mixture_fields},
                        **{field: sample[field] for field in extra_sample_fields},
                    }
                )
                total_reads += 1

    write_csv(
        read_metadata_path,
        [
            "read_id",
            "sample_id",
            "month",
            "month_index",
            "replicate_id",
            "variant_source",
            "dominant_voc",
            "simulation_seed",
            "read_start_0based",
            "read_end_0based",
            "read_length",
            "panel_id",
            "panel_label",
            "panel_kind",
            *mixture_fields,
            *extra_sample_fields,
        ],
        read_metadata_rows,
    )
    return total_reads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/dry_run_simulation.json",
        help="Path to simulation config JSON.",
    )
    parser.add_argument(
        "--sample-metadata",
        default="metadata/sample_metadata.csv",
        help="Sample metadata CSV produced by 01_make_simulation_metadata.py.",
    )
    parser.add_argument(
        "--reference-dir",
        default="data/reference_genomes",
        help="Output directory for synthetic reference and variant FASTA files.",
    )
    parser.add_argument(
        "--reads-dir",
        default="data/simulated_reads",
        help="Output directory for simulated read FASTA files.",
    )
    parser.add_argument(
        "--read-metadata",
        default="metadata/read_metadata.csv",
        help="Output read metadata CSV.",
    )
    parser.add_argument(
        "--mutation-catalog",
        default="metadata/mutation_catalog.csv",
        help="Output CSV describing simulated mutation sites.",
    )
    args = parser.parse_args()

    root = project_root()
    config = load_config(root / args.config)
    experiment_id = config["experiment_id"]

    reference_dir = root / args.reference_dir
    reads_dir = root / args.reads_dir
    read_metadata_path = root / args.read_metadata
    mutation_catalog_path = root / args.mutation_catalog
    ensure_dirs([reference_dir, reads_dir, read_metadata_path.parent, mutation_catalog_path.parent])

    sequences, mutation_positions, mutation_sources = build_variant_sequences(config)
    write_variant_fastas(reference_dir, experiment_id, sequences)
    write_mutation_catalog(
        mutation_catalog_path,
        experiment_id,
        sequences["reference"],
        sequences,
        mutation_positions,
        mutation_sources,
    )

    sample_rows = read_csv(root / args.sample_metadata)
    panels = build_sampling_panels(config, mutation_positions)
    reads_path = reads_dir / f"{experiment_id}_reads.fasta.gz"
    total_reads = simulate_reads(
        config,
        sample_rows,
        sequences,
        panels,
        reads_path,
        read_metadata_path,
    )

    print(f"Wrote {reference_dir / f'{experiment_id}_reference.fasta'}")
    print(f"Wrote {reference_dir / f'{experiment_id}_variants.fasta'}")
    print(f"Wrote {reads_path} ({total_reads} reads)")
    print(f"Wrote {read_metadata_path} ({total_reads} rows)")
    print(f"Wrote {mutation_catalog_path}")


if __name__ == "__main__":
    main()
