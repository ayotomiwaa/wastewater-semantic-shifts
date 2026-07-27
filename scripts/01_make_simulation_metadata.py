#!/usr/bin/env python
"""Create dry-run VOC mixture and sample metadata CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

from sim_utils import load_config, project_root, write_csv


def dominant_variant(mixture: dict[str, int | float]) -> str:
    return max(mixture.items(), key=lambda item: item[1])[0]


def month_metadata_keys(config: dict) -> list[str]:
    keys: list[str] = []
    for month in config["months"]:
        for key in month:
            if key in {"month", "mixture"} or key in keys:
                continue
            keys.append(key)
    return keys


def build_voc_rows(config: dict) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    variant_ids = [variant["variant_id"] for variant in config["variants"]]
    extra_keys = month_metadata_keys(config)
    for month_index, month in enumerate(config["months"], start=1):
        mixture = month["mixture"]
        row: dict[str, object] = {
            "experiment_id": config["experiment_id"],
            "month": month["month"],
            "month_index": month_index,
            "dominant_voc": dominant_variant(mixture),
        }
        for key in extra_keys:
            row[key] = month.get(key, "")
        for variant_id in variant_ids:
            row[f"{variant_id}_percent"] = mixture[variant_id]
        rows.append(row)
    return rows


def build_sample_rows(config: dict) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    variant_ids = [variant["variant_id"] for variant in config["variants"]]
    extra_keys = month_metadata_keys(config)
    samples_per_month = int(config["read_simulation"]["samples_per_month"])
    reads_per_sample = int(config["read_simulation"]["reads_per_sample"])
    base_seed = int(config["random_seed"])

    for month_index, month in enumerate(config["months"], start=1):
        mixture = month["mixture"]
        for replicate_id in range(1, samples_per_month + 1):
            sample_id = f"{config['experiment_id']}_{month['month']}_R{replicate_id:02d}"
            row: dict[str, object] = {
                "experiment_id": config["experiment_id"],
                "sample_id": sample_id,
                "month": month["month"],
                "month_index": month_index,
                "replicate_id": replicate_id,
                "dominant_voc": dominant_variant(mixture),
                "n_reads": reads_per_sample,
                "simulation_seed": base_seed + month_index * 1000 + replicate_id,
            }
            for key in extra_keys:
                row[key] = month.get(key, "")
            for variant_id in variant_ids:
                row[f"{variant_id}_percent"] = mixture[variant_id]
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/dry_run_simulation.json",
        help="Path to simulation config JSON.",
    )
    parser.add_argument(
        "--metadata-dir",
        default="metadata",
        help="Output directory for metadata CSV files.",
    )
    args = parser.parse_args()

    root = project_root()
    config = load_config(root / args.config)
    metadata_dir = root / args.metadata_dir
    variant_ids = [variant["variant_id"] for variant in config["variants"]]

    voc_rows = build_voc_rows(config)
    sample_rows = build_sample_rows(config)
    extra_fields = month_metadata_keys(config)

    shared_fields = ["experiment_id", "month", "month_index", "dominant_voc"]
    shared_fields.extend(extra_fields)
    mixture_fields = [f"{variant_id}_percent" for variant_id in variant_ids]
    write_csv(metadata_dir / "voc_mixtures.csv", shared_fields + mixture_fields, voc_rows)

    sample_fields = [
        "experiment_id",
        "sample_id",
        "month",
        "month_index",
        "replicate_id",
        "dominant_voc",
        "n_reads",
        "simulation_seed",
    ] + extra_fields + mixture_fields
    write_csv(metadata_dir / "sample_metadata.csv", sample_fields, sample_rows)

    print(f"Wrote {metadata_dir / 'voc_mixtures.csv'} ({len(voc_rows)} rows)")
    print(f"Wrote {metadata_dir / 'sample_metadata.csv'} ({len(sample_rows)} rows)")


if __name__ == "__main__":
    main()
