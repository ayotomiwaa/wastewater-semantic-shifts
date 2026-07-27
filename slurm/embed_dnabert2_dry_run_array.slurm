#!/usr/bin/env bash
#SBATCH --job-name=dnabert2_dryrun
#SBATCH --output=dnabert2_dryrun_%A_%a.out
#SBATCH --error=dnabert2_dryrun_%A_%a.err
#SBATCH --partition=qGPU24
#SBATCH --account=csc1106s182
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=01:00:00
#SBATCH --array=1-6%2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aadeniyi6@student.gsu.edu

set -euo pipefail
trap 'status=$?; echo "ERROR: command failed with status ${status} at line ${LINENO}: ${BASH_COMMAND}" >&2; exit "${status}"' ERR

require_executable() {
    [[ -x "$1" ]] || {
        echo "ERROR: required executable not found: $1" >&2
        exit 1
    }
}

require_file() {
    [[ -f "$1" ]] || {
        echo "ERROR: required file not found: $1" >&2
        exit 1
    }
}

echo "Job ${SLURM_JOB_ID}, array task ${SLURM_ARRAY_TASK_ID} started on $(hostname) at $(date)"
nvidia-smi

# Cluster paths. Keep code in HOME and generated data/results in temp scratch.
ENV_DIR="/home/users/aadeniyi6/dnabert2_env"
PYTHON="${ENV_DIR}/bin/python"
DATA_ROOT="/data/temp-scratch/users/aadeniyi6/semantic_shift_wastewater"
SCRIPTS="${DATA_ROOT}/scripts"

MANIFEST="${DATA_ROOT}/metadata/read_chunk_manifest.csv"
OUTPUT_DIR="${DATA_ROOT}/results/embeddings/dnabert2/dry_run"
MODEL="zhihan1996/DNABERT-2-117M"

export HF_HOME="/data/temp-scratch/users/aadeniyi6/hf_cache"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "PYTHON=${PYTHON}"
echo "SCRIPTS=${SCRIPTS}"
echo "MANIFEST=${MANIFEST}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

require_executable "${PYTHON}"
require_file "${SCRIPTS}/05_embed_reads_dnabert2.py"
require_file "${MANIFEST}"
grep -q 'SCRIPT_REVISION = "2026-06-18-dnabert2-pytorch-attention-v3"' \
    "${SCRIPTS}/05_embed_reads_dnabert2.py" || {
    echo "ERROR: stale embedding worker at ${SCRIPTS}/05_embed_reads_dnabert2.py" >&2
    exit 1
}
"${PYTHON}" -c "import einops, numpy, torch, transformers; print('einops', einops.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
sha256sum "${SCRIPTS}/05_embed_reads_dnabert2.py"
mkdir -p "${OUTPUT_DIR}" "${HF_HOME}"

# Select the manifest row whose chunk_index matches this array task.
IFS=$'\t' read -r CHUNK_ID CHUNK_FILE N_READS < <(
    "${PYTHON}" -c '
import csv
import sys

manifest, task_id = sys.argv[1], int(sys.argv[2])
with open(manifest, newline="", encoding="utf-8") as handle:
    matches = [row for row in csv.DictReader(handle) if int(row["chunk_index"]) == task_id]
if len(matches) != 1:
    raise SystemExit(f"Expected one manifest row for chunk_index={task_id}; found {len(matches)}")
row = matches[0]
print(row["chunk_id"], row["chunk_file"], row["n_reads"], sep="\t")
' "${MANIFEST}" "${SLURM_ARRAY_TASK_ID}"
)

INPUT="${DATA_ROOT}/${CHUNK_FILE}"
OUTPUT="${OUTPUT_DIR}/${CHUNK_ID}.npz"
require_file "${INPUT}"

echo "Embedding ${CHUNK_ID}: ${INPUT}"
"${PYTHON}" -u "${SCRIPTS}/05_embed_reads_dnabert2.py" \
    --input "${INPUT}" \
    --output "${OUTPUT}" \
    --model "${MODEL}" \
    --expected-reads "${N_READS}" \
    --batch-size 64 \
    --max-length 128 \
    --device cuda \
    --attention-backend pytorch \
    --precision float16

echo "Job completed at $(date)"
