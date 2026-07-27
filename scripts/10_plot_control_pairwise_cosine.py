#!/usr/bin/env python
"""Plot pairwise cosine similarity among pure-control centroids within each panel."""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wastewater-matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--month-vectors",
        default="results/pooled_vectors/month_vectors.csv",
        help="Month-level pooled vectors CSV produced by 06_pool_embeddings.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures",
        help="Directory for the heatmap PNG and pairwise CSV.",
    )
    parser.add_argument("--experiment-id", default="sensitivity_controls")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors")
    return float(np.clip(np.dot(left, right) / (left_norm * right_norm), -1.0, 1.0))


def read_rows(path: Path, experiment_id: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["experiment_id"] == experiment_id
        ]
    if not rows:
        raise ValueError(f"No rows found for experiment_id={experiment_id!r}: {path}")
    return rows


def matrix_from_rows(rows: list[dict[str, str]]) -> tuple[list[str], np.ndarray]:
    embedding_columns = [column for column in rows[0] if column.startswith("embedding_")]
    if not embedding_columns:
        raise ValueError("No embedding columns found in month vectors CSV")
    labels = [row.get("condition_group") or row["dominant_voc"] for row in rows]
    matrix = np.asarray(
        [
            [float(row[column]) for column in embedding_columns]
            for row in rows
        ],
        dtype=np.float64,
    )
    return labels, matrix


def main() -> None:
    args = parse_args()
    month_vector_path = Path(args.month_vectors)
    output_dir = Path(args.output_dir)
    heatmap_path = output_dir / "control_pairwise_cosine_heatmap.png"
    pairwise_csv_path = output_dir / "control_pairwise_cosine_pairs.csv"

    if not month_vector_path.exists():
        raise FileNotFoundError(f"Required input not found: {month_vector_path}")
    existing = [path for path in (heatmap_path, pairwise_csv_path) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Outputs already exist; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    rows = read_rows(month_vector_path, args.experiment_id)
    if "panel_id" not in rows[0]:
        raise ValueError("Month vectors CSV does not contain panel_id metadata")

    panel_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    panel_labels: dict[str, str] = {}
    for row in sorted(rows, key=lambda item: int(item["month_index"])):
        panel_id = row["panel_id"]
        panel_rows[panel_id].append(row)
        panel_labels[panel_id] = row.get("panel_label", panel_id)

    pairwise_rows: list[dict[str, object]] = []
    panel_ids = list(panel_rows)
    columns = min(2, max(1, len(panel_ids)))
    figure_rows = math.ceil(len(panel_ids) / columns)
    figure, axes = plt.subplots(
        figure_rows,
        columns,
        figsize=(6.0 * columns, 5.0 * figure_rows),
        squeeze=False,
    )

    global_min_similarity = 1.0
    similarity_matrices: dict[str, tuple[list[str], np.ndarray]] = {}

    for panel_id, group_rows in panel_rows.items():
        labels, matrix = matrix_from_rows(group_rows)
        size = len(labels)
        similarities = np.eye(size, dtype=np.float64)
        for left in range(size):
            for right in range(left + 1, size):
                similarity = cosine_similarity(matrix[left], matrix[right])
                similarities[left, right] = similarity
                similarities[right, left] = similarity
                pairwise_rows.append(
                    {
                        "experiment_id": args.experiment_id,
                        "panel_id": panel_id,
                        "panel_label": panel_labels[panel_id],
                        "left_condition": labels[left],
                        "right_condition": labels[right],
                        "cosine_similarity": format(similarity, ".12g"),
                        "cosine_distance": format(1.0 - similarity, ".12g"),
                    }
                )
        similarity_matrices[panel_id] = (labels, similarities)
        global_min_similarity = min(global_min_similarity, float(similarities.min()))

    for axis in axes.flat[len(panel_ids):]:
        axis.axis("off")

    for index, panel_id in enumerate(panel_ids):
        axis = axes.flat[index]
        labels, similarities = similarity_matrices[panel_id]
        image = axis.imshow(
            similarities,
            vmin=global_min_similarity,
            vmax=1.0,
            cmap="viridis",
        )
        axis.set_title(panel_labels[panel_id])
        axis.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        for row_index in range(len(labels)):
            for col_index in range(len(labels)):
                axis.text(
                    col_index,
                    row_index,
                    f"{similarities[row_index, col_index]:.4f}",
                    ha="center",
                    va="center",
                    color="white" if similarities[row_index, col_index] < 0.995 else "black",
                    fontsize=9,
                )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    figure.suptitle("Pairwise cosine similarity of pure-control centroids", fontsize=14)
    figure.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    with pairwise_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairwise_rows[0]))
        writer.writeheader()
        writer.writerows(pairwise_rows)
    figure.savefig(heatmap_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)

    print(f"Wrote {pairwise_csv_path}")
    print(f"Wrote {heatmap_path}")


if __name__ == "__main__":
    main()
