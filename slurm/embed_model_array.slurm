#!/usr/bin/env bash
#SBATCH --job-name=ww_embed
#SBATCH --output=ww_embed_%A_%a.out
#SBATCH --error=ww_embed_%A_%a.err
#SBATCH --partition=qGPU24
#SBATCH --account=csc1106s182
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=04:00:00
#SBATCH --array=1-80%2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aadeniyi6@student.gsu.edu

set -euo pipefail
trap 'status=$?; echo "ERROR status ${status} line ${LINENO}: ${BASH_COMMAND}" >&2; exit "${status}"' ERR

: "${MODEL_NAME:?Submit with --export=ALL,MODEL_NAME=<model>}"

DATA_ROOT="${DATA_ROOT:-/data/temp-scratch/users/aadeniyi6/semantic_shift_wastewater}"
SCRIPTS="${DATA_ROOT}/scripts"
CONFIG="${DATA_ROOT}/configs/model_inputs.json"
MANIFEST="${DATA_ROOT}/outputs/embedding_chunks/manifest.csv"
OUTPUT_DIR="${DATA_ROOT}/outputs/embedding_chunk_results/${MODEL_NAME}"

case "${MODEL_NAME}" in
  dnabert2)
    DEFAULT_ENV="/home/users/aadeniyi6/dnabert2_env"
    BATCH_SIZE="${BATCH_SIZE:-64}"
    PRECISION="${PRECISION:-float16}"
    EXTRA_ARGS=(--attention-backend pytorch)
    ;;
  dnabert)
    DEFAULT_ENV=""
    BATCH_SIZE="${BATCH_SIZE:-64}"
    PRECISION="${PRECISION:-float16}"
    EXTRA_ARGS=()
    ;;
  modernbert_dna)
    DEFAULT_ENV=""
    BATCH_SIZE="${BATCH_SIZE:-128}"
    PRECISION="${PRECISION:-bfloat16}"
    EXTRA_ARGS=()
    ;;
  mistral_dna)
    DEFAULT_ENV=""
    BATCH_SIZE="${BATCH_SIZE:-16}"
    PRECISION="${PRECISION:-bfloat16}"
    EXTRA_ARGS=()
    ;;
  *)
    echo "ERROR: unsupported GPU model ${MODEL_NAME}" >&2
    exit 1
    ;;
esac

MODEL_ENV="${MODEL_ENV:-${DEFAULT_ENV}}"
if [[ -z "${MODEL_ENV}" ]]; then
  echo "ERROR: set MODEL_ENV to a compatible conda environment for ${MODEL_NAME}" >&2
  exit 1
fi
PYTHON="${MODEL_ENV}/bin/python"

export HF_HOME="${HF_HOME:-${DATA_ROOT}/hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

[[ -x "${PYTHON}" ]] || { echo "ERROR: missing ${PYTHON}" >&2; exit 1; }
[[ -f "${SCRIPTS}/05_embed_read_chunk.py" ]] || exit 1
[[ -f "${CONFIG}" ]] || exit 1
[[ -f "${MANIFEST}" ]] || exit 1

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} model ${MODEL_NAME} precision ${PRECISION}"
echo "SCRIPT_REVISION expected: 2026-06-22-unified-read-embedding-v2"
sha256sum "${SCRIPTS}/05_embed_read_chunk.py"
"${PYTHON}" -c "import numpy, torch, transformers; print('numpy', numpy.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
nvidia-smi
mkdir -p "${OUTPUT_DIR}" "${HF_HOME}"

IFS=$'\t' read -r CHUNK_ID CHUNK_FILE N_READS < <(
  "${PYTHON}" -c '
import csv, sys
manifest, task = sys.argv[1], int(sys.argv[2])
with open(manifest, newline="", encoding="utf-8") as handle:
    rows = [row for row in csv.DictReader(handle) if int(row["chunk_index"]) == task]
if len(rows) != 1:
    raise SystemExit(f"Expected one manifest row for task {task}; found {len(rows)}")
row = rows[0]
print(row["chunk_id"], row["chunk_file"], row["n_reads"], sep="\t")
' "${MANIFEST}" "${SLURM_ARRAY_TASK_ID}"
)

if [[ "${CHUNK_FILE}" = /* ]]; then
  INPUT="${CHUNK_FILE}"
else
  INPUT="${DATA_ROOT}/${CHUNK_FILE}"
fi
OUTPUT="${OUTPUT_DIR}/${CHUNK_ID}.npz"
[[ -f "${INPUT}" ]] || { echo "ERROR: missing ${INPUT}" >&2; exit 1; }

"${PYTHON}" -u "${SCRIPTS}/05_embed_read_chunk.py" \
  --model-name "${MODEL_NAME}" \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --config "${CONFIG}" \
  --expected-reads "${N_READS}" \
  --batch-size "${BATCH_SIZE}" \
  --device cuda \
  --precision "${PRECISION}" \
  "${EXTRA_ARGS[@]}"

echo "Completed ${MODEL_NAME} ${CHUNK_ID} at $(date)"
