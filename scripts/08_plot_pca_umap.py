#!/usr/bin/env python
"""Plot PCA and UMAP views of pooled sample-level embeddings."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

# Numba and Matplotlib may otherwise try to cache inside a read-only environment.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/wastewater-matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/wastewater-numba")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from umap import UMAP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-vectors",
        default="results/pooled_vectors/sample_vectors.npz",
    )
    parser.add_argument(
        "--sample-metadata",
        default="metadata/sample_metadata.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures",
    )
    parser.add_argument("--experiment-id", default="dry_run")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_metadata(path: Path, experiment_id: str) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["experiment_id"] == experiment_id
        ]
    metadata = {row["sample_id"]: row for row in rows}
    if not rows:
        raise ValueError(f"No metadata rows found for {experiment_id!r}")
    if len(metadata) != len(rows):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return metadata


def ordered_unique(values: np.ndarray, order: np.ndarray | None = None) -> list[str]:
    if order is None:
        return list(dict.fromkeys(values.astype(str)))
    pairs = sorted(
        zip(order.astype(int), values.astype(str), strict=True),
        key=lambda item: item[0],
    )
    return list(dict.fromkeys(value for _, value in pairs))


def plot_projection(
    coordinates: np.ndarray,
    labels: np.ndarray,
    label_order: list[str],
    sample_ids: np.ndarray,
    output_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    dpi: int,
) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 5.6))
    colors = plt.get_cmap("tab10", len(label_order))

    for index, label in enumerate(label_order):
        selected = labels == label
        axis.scatter(
            coordinates[selected, 0],
            coordinates[selected, 1],
            s=75,
            alpha=0.9,
            color=colors(index),
            edgecolor="white",
            linewidth=0.7,
            label=label,
        )

    for (x_value, y_value), sample_id in zip(
        coordinates, sample_ids.astype(str), strict=True
    ):
        replicate = sample_id.rsplit("_R", maxsplit=1)[-1]
        axis.annotate(
            f"R{replicate}",
            (x_value, y_value),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            alpha=0.8,
        )

    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.axhline(0, color="#dddddd", linewidth=0.7, zorder=0)
    axis.axvline(0, color="#dddddd", linewidth=0.7, zorder=0)
    axis.legend(title=title.rsplit(" by ", maxsplit=1)[-1], frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    vector_path = Path(args.sample_vectors)
    metadata_path = Path(args.sample_metadata)
    output_dir = Path(args.output_dir)
    output_paths = {
        "pca_month": output_dir / "pca_by_month.png",
        "pca_voc": output_dir / "pca_by_voc.png",
        "umap_month": output_dir / "umap_by_month.png",
        "umap_voc": output_dir / "umap_by_voc.png",
    }

    for path in (vector_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Outputs already exist; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    metadata = read_metadata(metadata_path, args.experiment_id)
    with np.load(vector_path, allow_pickle=False) as bundle:
        embeddings = bundle["embeddings"].astype(np.float64)
        sample_ids = bundle["sample_ids"].astype(str)
        months = bundle["months"].astype(str)
        month_indices = bundle["month_indices"].astype(np.int32)

    if embeddings.ndim != 2 or embeddings.shape[0] < 3:
        raise ValueError("At least three sample vectors are required")
    if len(sample_ids) != embeddings.shape[0]:
        raise ValueError("Sample ID count does not match the embedding rows")
    if not np.isfinite(embeddings).all():
        raise ValueError("Sample vectors contain non-finite values")
    if set(sample_ids) != set(metadata):
        raise ValueError("Pooled sample IDs do not exactly match selected metadata")

    dominant_vocs = np.asarray(
        [metadata[sample_id]["dominant_voc"] for sample_id in sample_ids]
    )
    month_order = ordered_unique(months, month_indices)
    voc_order = ordered_unique(dominant_vocs)

    pca = PCA(n_components=2)
    pca_coordinates = pca.fit_transform(embeddings)
    explained = pca.explained_variance_ratio_ * 100.0

    neighbors = min(args.umap_neighbors, embeddings.shape[0] - 1)
    if neighbors < 2:
        raise ValueError("UMAP requires at least two neighbors")
    umap_coordinates = UMAP(
        n_components=2,
        n_neighbors=neighbors,
        min_dist=args.umap_min_dist,
        metric="cosine",
        random_state=args.random_state,
        transform_seed=args.random_state,
    ).fit_transform(embeddings)

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_projection(
        pca_coordinates,
        months,
        month_order,
        sample_ids,
        output_paths["pca_month"],
        "PCA of sample embeddings by month",
        f"PC1 ({explained[0]:.1f}% variance)",
        f"PC2 ({explained[1]:.1f}% variance)",
        args.dpi,
    )
    plot_projection(
        pca_coordinates,
        dominant_vocs,
        voc_order,
        sample_ids,
        output_paths["pca_voc"],
        "PCA of sample embeddings by dominant VOC",
        f"PC1 ({explained[0]:.1f}% variance)",
        f"PC2 ({explained[1]:.1f}% variance)",
        args.dpi,
    )
    plot_projection(
        umap_coordinates,
        months,
        month_order,
        sample_ids,
        output_paths["umap_month"],
        "UMAP of sample embeddings by month",
        "UMAP 1",
        "UMAP 2",
        args.dpi,
    )
    plot_projection(
        umap_coordinates,
        dominant_vocs,
        voc_order,
        sample_ids,
        output_paths["umap_voc"],
        "UMAP of sample embeddings by dominant VOC",
        "UMAP 1",
        "UMAP 2",
        args.dpi,
    )

    print(
        f"Plotted {len(sample_ids)} samples; PCA explained variance: "
        f"PC1={explained[0]:.2f}%, PC2={explained[1]:.2f}%; "
        f"UMAP n_neighbors={neighbors}"
    )
    for path in output_paths.values():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
