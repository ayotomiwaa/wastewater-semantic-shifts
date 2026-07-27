# Wastewater Semantic Shift

Research code for measuring temporal change in wastewater viral sequence
composition using DNA language-model embeddings and cosine similarity. The
repository contains the reusable pipeline, configuration, cluster wrappers, and
tests. Raw reads, reference sequences, embeddings, metadata, and generated
results remain local and are excluded from Git.

## Pipeline

The scripts are numbered in approximate execution order:

1. Convert or simulate reads (`00`-`03`).
2. Create model-neutral embedding chunks (`03`-`04`).
3. Embed reads and merge chunk outputs (`05`).
4. Pool embeddings by sample or timepoint (`06`).
5. Compute cosine-shift metrics (`07`-`08`).
6. Create PCA, UMAP, and cosine-similarity figures (`08`-`11`).

Two related workflows currently coexist: a synthetic sensitivity-control
workflow using `data/`, `metadata/`, and `results/`, and a multi-model workflow
using `outputs/`. Both storage trees are intentionally local-only.

## Repository Layout

```text
configs/    Versioned experiment and model settings
docs/       Workflow and cluster notes
scripts/    Main analysis pipeline and shared helpers
slurm/      SLURM submission wrappers
tests/      Unit tests for reusable pipeline components
```

Local runtime directories such as `data/`, `metadata/`, `simulated_reads/`,
`outputs/`, `results/`, and `logs/` are ignored. Do not force-add files from
those directories; document their provenance or schema in `docs/` instead.

## Environment

Create a Python environment and install the shared analysis dependencies:

```bash
python -m pip install -r requirements.txt
```

Embedding scripts additionally require a PyTorch installation appropriate for
the target GPU/CUDA environment. Model identifiers and input transformations
are recorded in `configs/model_inputs.json`.

## Usage

Run scripts from the repository root. Each script exposes its current inputs
and options through `--help`, for example:

```bash
python scripts/03_create_embedding_chunks.py --help
python scripts/05_embed_read_chunk.py --help
python scripts/07_compute_timepoint_cosine_distances.py --help
```

See `docs/embedding_cluster_workflow.md` for the cluster embedding workflow.

## Tests

```bash
python -m unittest discover -s tests
```

Before committing, preview exactly what Git would add:

```bash
git status --short
git add -n .
```
