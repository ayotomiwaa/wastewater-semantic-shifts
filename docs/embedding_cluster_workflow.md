# Read-level embedding workflow

The canonical cluster project root is:

`/data/temp-scratch/users/aadeniyi6/semantic_shift_wastewater`

## 1. Create model-neutral chunks

Run once after copying `outputs/tables/all_reads.csv` to the cluster:

```bash
python scripts/03_create_embedding_chunks.py
```

The current dataset produces 80 chunks of 2,000 reads.

## 2. Submit one smoke-test chunk

DNABERT-2 uses the already validated pinned environment:

```bash
sbatch --array=1 \
  --export=ALL,MODEL_NAME=dnabert2 \
  slurm/embed_model_array.slurm
```

For DNABERT, ModernBERT-DNA, and Mistral-DNA, provide a compatible environment:

```bash
sbatch --array=1 \
  --export=ALL,MODEL_NAME=modernbert_dna,MODEL_ENV=/path/to/newer_transformers_env \
  slurm/embed_model_array.slurm
```

Do not use the pinned DNABERT-2 environment for ModernBERT-DNA or Mistral-DNA.
Those models require Transformers 4.34 or newer.
The SLURM wrapper uses BF16 for ModernBERT-DNA and Mistral-DNA because their
published checkpoints use BF16 weights. DNABERT and DNABERT-2 continue to use
FP16.

Confirm that chunk 1 produces both:

```text
outputs/embedding_chunk_results/{model_name}/reads_chunk_0001.npz
outputs/embedding_chunk_results/{model_name}/reads_chunk_0001.json
```

## 3. Submit the remaining chunks

```bash
sbatch --array=2-80%2 \
  --export=ALL,MODEL_NAME=dnabert2 \
  slurm/embed_model_array.slurm
```

Adjust the concurrency limit only after observing GPU memory usage and runtime.

## 4. Merge read-level outputs

After every chunk is complete:

```bash
sbatch --export=ALL,MODEL_NAME=dnabert2 \
  slurm/merge_model_embeddings.slurm
```

This creates:

```text
outputs/embeddings/{model_name}/read_embeddings.npy
outputs/embeddings/{model_name}/read_metadata.csv
outputs/embeddings/{model_name}/embedding_manifest.json
```

Vir2vec is intentionally excluded until a trained checkpoint is available.
