#!/usr/bin/env python
"""Embed one FASTA chunk with DNABERT-2 and save per-read mean-pooled vectors."""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from sim_utils import fasta_read_id, fasta_records

SCRIPT_REVISION = "2026-06-18-dnabert2-pytorch-attention-v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input FASTA or FASTA.GZ chunk.")
    parser.add_argument("--output", required=True, help="Output NumPy .npz bundle.")
    parser.add_argument(
        "--model",
        default="zhihan1996/DNABERT-2-117M",
        help="Hugging Face model name or local model directory.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--expected-reads", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--attention-backend",
        choices=("pytorch", "triton"),
        default="pytorch",
        help="Use portable PyTorch attention or DNABERT-2's legacy Triton kernel.",
    )
    parser.add_argument(
        "--precision",
        choices=("float32", "float16", "bfloat16"),
        default="float16",
        help="CUDA inference precision. CPU inference always uses float32.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_fasta(path: Path) -> tuple[list[str], list[str]]:
    read_ids: list[str] = []
    sequences: list[str] = []
    seen: set[str] = set()

    for header, sequence in fasta_records(path):
        read_id = fasta_read_id(header)
        if read_id in seen:
            raise ValueError(f"Duplicate read ID in {path}: {read_id}")
        sequence = sequence.upper()
        invalid = set(sequence) - set("ACGTN")
        if invalid:
            raise ValueError(f"Read {read_id} contains unsupported bases: {sorted(invalid)}")
        seen.add(read_id)
        read_ids.append(read_id)
        sequences.append(sequence)

    if not read_ids:
        raise ValueError(f"No FASTA records found in {path}")
    return read_ids, sequences


def output_is_complete(
    path: Path,
    metadata_path: Path,
    expected_reads: int | None,
) -> bool:
    if not path.exists() or not metadata_path.exists():
        return False

    import numpy as np

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with np.load(path, allow_pickle=False) as bundle:
            embeddings = bundle["embeddings"]
            read_ids = bundle["read_ids"]
            if embeddings.ndim != 2 or len(read_ids) != embeddings.shape[0]:
                return False
            if int(metadata["n_reads"]) != embeddings.shape[0]:
                return False
            return expected_reads is None or embeddings.shape[0] == expected_reads
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    token_sums = (last_hidden_state * mask).sum(dim=1)
    token_counts = mask.sum(dim=1).clamp_min(1)
    return token_sums / token_counts


def precision_settings(torch, device: str, precision: str):
    if device == "cpu" or precision == "float32":
        return torch.float32, nullcontext

    dtype = torch.float16 if precision == "float16" else torch.bfloat16
    return dtype, lambda: torch.autocast(device_type="cuda", dtype=dtype)


def configure_attention_backend(model, backend: str) -> int:
    if backend == "triton":
        return 0

    configured = 0
    for module in model.modules():
        if module.__class__.__name__ == "BertUnpadSelfAttention":
            # DNABERT-2 selects its PyTorch path when p_dropout is nonzero.
            # model.eval() keeps the associated dropout layer inactive.
            module.p_dropout = 1.0
            configured += 1
    if configured == 0:
        raise RuntimeError("Could not locate DNABERT-2 attention modules")
    return configured


def embed(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    from transformers.models.bert.configuration_bert import BertConfig

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    metadata_path = output_path.with_suffix(".json")

    if not input_path.exists():
        raise FileNotFoundError(f"Input FASTA not found: {input_path}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")
    if args.expected_reads is not None and args.expected_reads <= 0:
        raise ValueError("--expected-reads must be positive")

    if (output_path.exists() or metadata_path.exists()) and not args.overwrite:
        if output_is_complete(output_path, metadata_path, args.expected_reads):
            print(f"Complete output already exists; skipping: {output_path}")
            return
        print(f"Removing incomplete prior output for rerun: {output_path}")
        output_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

    read_ids, sequences = read_fasta(input_path)
    if args.expected_reads is not None and len(read_ids) != args.expected_reads:
        raise ValueError(
            f"Read count mismatch for {input_path}: "
            f"expected {args.expected_reads}, found {len(read_ids)}"
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")

    device = torch.device(args.device)
    inference_dtype, autocast_context = precision_settings(torch, args.device, args.precision)

    print(f"Embedding worker revision: {SCRIPT_REVISION}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Transformers version: {transformers.__version__}")
    print(f"Loading tokenizer and model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    config = BertConfig.from_pretrained(args.model)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    config.__dict__["pad_token_id"] = pad_token_id
    if config.pad_token_id != pad_token_id:
        raise RuntimeError("Failed to set DNABERT-2 config.pad_token_id")
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        config=config,
    )
    model.eval()
    configured_attention_layers = configure_attention_backend(model, args.attention_backend)
    print(
        f"Attention backend: {args.attention_backend} "
        f"({configured_attention_layers} layers configured)"
    )
    model.to(device)

    vectors: list[np.ndarray] = []
    started = time.time()
    with torch.inference_mode():
        for start in range(0, len(sequences), args.batch_size):
            batch = sequences[start : start + args.batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            with autocast_context():
                outputs = model(**encoded)
                hidden_states = (
                    outputs.last_hidden_state
                    if hasattr(outputs, "last_hidden_state")
                    else outputs[0]
                )
                pooled = mean_pool(hidden_states, encoded["attention_mask"])
            vectors.append(pooled.to(dtype=torch.float32).cpu().numpy())
            completed = min(start + len(batch), len(sequences))
            print(f"Embedded {completed}/{len(sequences)} reads", flush=True)

    embeddings = np.concatenate(vectors, axis=0)
    if embeddings.shape[0] != len(read_ids):
        raise RuntimeError("Embedding row count does not match FASTA read count")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    with temp_path.open("wb") as handle:
        np.savez(
            handle,
            embeddings=embeddings,
            read_ids=np.asarray(read_ids),
            sequence_lengths=np.asarray([len(sequence) for sequence in sequences], dtype=np.int32),
        )
    temp_path.replace(output_path)

    metadata = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "script_revision": SCRIPT_REVISION,
        "model": args.model,
        "pad_token_id": config.pad_token_id,
        "attention_backend": args.attention_backend,
        "configured_attention_layers": configured_attention_layers,
        "pooling": "attention-mask mean over last_hidden_state",
        "n_reads": len(read_ids),
        "embedding_dimension": int(embeddings.shape[1]),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": str(device),
        "precision": str(inference_dtype),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path} with shape {embeddings.shape}")
    print(f"Wrote {metadata_path}")


def main() -> None:
    embed(parse_args())


if __name__ == "__main__":
    main()
