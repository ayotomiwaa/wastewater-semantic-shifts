#!/usr/bin/env bash
#SBATCH --job-name=ww_merge
#SBATCH --output=ww_merge_%j.out
#SBATCH --error=ww_merge_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24GB
#SBATCH --time=01:00:00

set -euo pipefail
: "${MODEL_NAME:?Submit with --export=ALL,MODEL_NAME=<model>}"

DATA_ROOT="${DATA_ROOT:-/data/temp-scratch/users/aadeniyi6/semantic_shift_wastewater}"
PYTHON="${PYTHON:-python}"

"${PYTHON}" -u "${DATA_ROOT}/scripts/05_merge_embedding_chunks.py" \
  --model-name "${MODEL_NAME}" \
  --chunk-manifest "${DATA_ROOT}/outputs/embedding_chunks/manifest.csv" \
  --chunk-dir "${DATA_ROOT}/outputs/embedding_chunk_results/${MODEL_NAME}" \
  --output-dir "${DATA_ROOT}/outputs/embeddings/${MODEL_NAME}"
