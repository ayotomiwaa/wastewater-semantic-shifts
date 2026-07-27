#!/usr/bin/env python
"""Validate model inputs and materialize transformations that cannot be deferred."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from model_inputs import (
    iter_read_records,
    kmer_vocabulary,
    load_model_config,
    sequence_to_kmers,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reads",
        default="outputs/tables/all_reads.csv",
        help="Canonical combined read table.",
    )
    parser.add_argument(
        "--config",
        default="configs/model_inputs.json",
        help="Model input registry.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/model_inputs",
        help="Output directory for manifests and transformed inputs.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = temporary_path(path)
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def prepare(args: argparse.Namespace) -> None:
    reads_path = Path(args.reads)
    config_path = Path(args.config)
    output_dir = Path(args.output_dir)
    if not reads_path.is_file():
        raise FileNotFoundError(f"Combined reads table not found: {reads_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")

    model_configs = load_model_config(config_path)
    dnabert_config = model_configs["dnabert"]
    dnabert_dir = output_dir / "dnabert"
    dnabert_path = dnabert_dir / "model_inputs.csv"
    manifest_paths = {
        model_name: output_dir / model_name / "input_manifest.json"
        for model_name in model_configs
    }
    vocabulary_path = output_dir / "kmer_spectrum" / "vocabulary.txt"
    output_paths = [dnabert_path, vocabulary_path, *manifest_paths.values()]
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        examples = ", ".join(str(path) for path in existing[:3])
        raise FileExistsError(
            f"Prepared inputs already exist; use --overwrite: {examples}"
        )

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    temporary_dnabert = temporary_path(dnabert_path)
    timepoint_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    min_length: int | None = None
    max_length = 0
    total_reads = 0

    try:
        with temporary_dnabert.open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["read_id", "timepoint", "pair", "model_input"],
            )
            writer.writeheader()
            for record in iter_read_records(reads_path):
                if record.read_id in seen_ids:
                    raise ValueError(f"Duplicate read_id: {record.read_id}")
                seen_ids.add(record.read_id)
                length = len(record.sequence)
                min_length = (
                    length if min_length is None else min(min_length, length)
                )
                max_length = max(max_length, length)
                timepoint_counts[record.timepoint] += 1
                pair_counts[record.pair] += 1
                total_reads += 1
                writer.writerow(
                    {
                        "read_id": record.read_id,
                        "timepoint": record.timepoint,
                        "pair": record.pair,
                        "model_input": sequence_to_kmers(
                            record.sequence,
                            int(dnabert_config["kmer_size"]),
                        ),
                    }
                )
        temporary_dnabert.replace(dnabert_path)
    except Exception:
        temporary_dnabert.unlink(missing_ok=True)
        raise

    if total_reads == 0 or min_length is None:
        raise ValueError(f"No reads found in {reads_path}")

    kmer_config = model_configs["kmer_spectrum"]
    vocabulary = kmer_vocabulary(int(kmer_config["kmer_size"]))
    temporary_vocabulary = temporary_path(vocabulary_path)
    temporary_vocabulary.write_text(
        "\n".join(vocabulary) + "\n", encoding="utf-8"
    )
    temporary_vocabulary.replace(vocabulary_path)

    source_summary = {
        "canonical_reads_table": str(reads_path.resolve()),
        "canonical_reads_sha256": sha256(reads_path),
        "n_reads": total_reads,
        "n_unique_read_ids": len(seen_ids),
        "sequence_length_min": min_length,
        "sequence_length_max": max_length,
        "timepoint_counts": dict(
            sorted(timepoint_counts.items(), key=lambda item: int(item[0][1:]))
        ),
        "pair_counts": dict(sorted(pair_counts.items())),
    }

    for model_name, model_config in model_configs.items():
        manifest: dict[str, object] = {
            "model_name": model_name,
            **model_config,
            **source_summary,
        }
        if model_name == "dnabert":
            manifest["prepared_input"] = str(dnabert_path.resolve())
            manifest["prepared_input_sha256"] = sha256(dnabert_path)
            manifest["prepared_columns"] = [
                "read_id",
                "timepoint",
                "pair",
                "model_input",
            ]
        elif model_name == "kmer_spectrum":
            manifest["vocabulary"] = str(vocabulary_path.resolve())
            manifest["vocabulary_size"] = len(vocabulary)
            manifest["embedding_stage"] = (
                "Count canonical k-mers per read and L1-normalize the vector."
            )
        else:
            manifest["prepared_input"] = str(reads_path.resolve())
            manifest["prepared_column"] = "sequence"
            manifest["tokenization"] = "deferred_to_embedding_batches"
        if model_name == "vir2vec":
            manifest["available"] = False
            manifest["availability_reason"] = (
                "The public repository references a local trained checkpoint; "
                "set VIR2VEC_MODEL_PATH when a checkpoint is available."
            )
        else:
            manifest["available"] = True
        write_json(manifest_paths[model_name], manifest)

    print(f"Validated {total_reads} reads from {reads_path}")
    print(f"Wrote DNABERT 6-mer inputs to {dnabert_path}")
    print(
        f"Wrote {len(vocabulary)} canonical "
        f"{kmer_config['kmer_size']}-mers to {vocabulary_path}"
    )
    print(f"Wrote {len(manifest_paths)} model input manifests under {output_dir}")


def main() -> None:
    prepare(parse_args())


if __name__ == "__main__":
    main()
