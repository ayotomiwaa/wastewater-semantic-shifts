#!/usr/bin/env python
"""Embed one read-table chunk with a configured DNA model or k-mer baseline."""

from __future__ import annotations

import argparse
import csv
import gzip
import inspect
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from model_inputs import (
    kmer_vocabulary,
    load_model_config,
    normalized_kmer_frequencies,
    prepare_sequence,
)


SCRIPT_REVISION = "2026-06-22-unified-read-embedding-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--input", required=True, help="Input chunk CSV or CSV.GZ.")
    parser.add_argument("--output", required=True, help="Output .npz chunk bundle.")
    parser.add_argument(
        "--config",
        default="configs/model_inputs.json",
        help="Model input registry.",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--expected-reads", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--precision",
        choices=("float32", "float16", "bfloat16"),
        default="float16",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("pytorch", "triton"),
        default="pytorch",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def open_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def read_chunk(path: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    read_ids: list[str] = []
    timepoints: list[str] = []
    pairs: list[str] = []
    sequences: list[str] = []
    seen: set[str] = set()
    with open_text(path) as handle:
        reader = csv.DictReader(handle)
        required = {"read_id", "timepoint", "pair", "sequence"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {path}")
        for row_number, row in enumerate(reader, start=2):
            read_id = row["read_id"]
            sequence = row["sequence"].upper()
            invalid = sorted(set(sequence) - set("ACGTN"))
            if invalid:
                raise ValueError(
                    f"Unsupported bases at row {row_number}: {invalid}"
                )
            if read_id in seen:
                raise ValueError(f"Duplicate read_id in {path}: {read_id}")
            seen.add(read_id)
            read_ids.append(read_id)
            timepoints.append(row["timepoint"])
            pairs.append(row["pair"])
            sequences.append(sequence)
    if not read_ids:
        raise ValueError(f"No reads found in {path}")
    return read_ids, timepoints, pairs, sequences


def output_is_complete(
    output_path: Path,
    sidecar_path: Path,
    expected_reads: int | None,
) -> bool:
    if not output_path.exists() or not sidecar_path.exists():
        return False
    try:
        import numpy as np

        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        with np.load(output_path, allow_pickle=False) as bundle:
            embeddings = bundle["embeddings"]
            read_ids = bundle["read_ids"]
            valid = (
                embeddings.ndim == 2
                and embeddings.shape[0] == len(read_ids)
                and int(sidecar["n_reads"]) == embeddings.shape[0]
            )
            return valid and (
                expected_reads is None or embeddings.shape[0] == expected_reads
            )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def precision_settings(torch, device: str, precision: str):
    if device == "cpu" or precision == "float32":
        return torch.float32, nullcontext
    dtype = torch.float16 if precision == "float16" else torch.bfloat16
    return dtype, lambda: torch.autocast(device_type="cuda", dtype=dtype)


def configure_dnabert2_attention(model, backend: str) -> int:
    if backend == "triton":
        return 0
    configured = 0
    for module in model.modules():
        if module.__class__.__name__ == "BertUnpadSelfAttention":
            module.p_dropout = 1.0
            configured += 1
    if configured == 0:
        raise RuntimeError("Could not locate DNABERT-2 attention modules")
    return configured


def pool_hidden_states(torch, hidden_states, attention_mask, pooling: str):
    mask = attention_mask.unsqueeze(-1).to(dtype=torch.bool)
    if pooling == "attention_mask_mean":
        numeric_mask = mask.to(hidden_states.dtype)
        return (hidden_states * numeric_mask).sum(dim=1) / numeric_mask.sum(
            dim=1
        ).clamp_min(1)
    if pooling == "attention_mask_max":
        masked = hidden_states.masked_fill(
            ~mask, torch.finfo(hidden_states.dtype).min
        )
        return masked.max(dim=1).values
    raise ValueError(f"Unsupported token pooling: {pooling}")


def filter_model_inputs(model, encoded: dict[str, object]) -> dict[str, object]:
    """Remove tokenizer outputs unsupported by the model's forward method."""
    signature = inspect.signature(model.forward)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return encoded
    accepted = set(signature.parameters)
    return {name: value for name, value in encoded.items() if name in accepted}


def load_neural_model(
    model_name: str,
    model_path: str,
    model_config: dict[str, object],
    attention_backend: str,
):
    import transformers
    from transformers import AutoModel, AutoTokenizer

    trust_remote_code = bool(model_config.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = str(model_config.get("padding_side", "right"))
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer has no pad or EOS token: {model_path}")
        tokenizer.pad_token = tokenizer.eos_token

    configured_attention_layers = 0
    if model_name == "dnabert2":
        from transformers.models.bert.configuration_bert import BertConfig

        config = BertConfig.from_pretrained(model_path)
        config.__dict__["pad_token_id"] = tokenizer.pad_token_id
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            config=config,
        )
        configured_attention_layers = configure_dnabert2_attention(
            model, attention_backend
        )
    else:
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
        )
    return tokenizer, model, transformers.__version__, configured_attention_layers


def embed_kmer_spectrum(
    sequences: list[str],
    model_config: dict[str, object],
):
    import numpy as np

    vocabulary = kmer_vocabulary(int(model_config["kmer_size"]))
    embeddings = np.asarray(
        [
            normalized_kmer_frequencies(sequence, vocabulary)
            for sequence in sequences
        ],
        dtype=np.float32,
    )
    return embeddings, {"vocabulary_size": len(vocabulary)}


def embed_neural(
    args: argparse.Namespace,
    sequences: list[str],
    model_config: dict[str, object],
    model_path: str,
):
    import numpy as np
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = torch.device(args.device)
    inference_dtype, autocast_context = precision_settings(
        torch, args.device, args.precision
    )
    tokenizer, model, transformers_version, attention_layers = load_neural_model(
        args.model_name,
        model_path,
        model_config,
        args.attention_backend,
    )
    model.eval()
    model.to(device)

    model_inputs = [
        prepare_sequence(sequence, model_config) for sequence in sequences
    ]
    vectors: list[np.ndarray] = []
    max_length = int(model_config["max_length"])
    pooling = str(model_config["token_pooling"])
    with torch.inference_mode():
        for start in range(0, len(model_inputs), args.batch_size):
            batch = model_inputs[start : start + args.batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            encoded = {
                name: tensor.to(device)
                for name, tensor in encoded.items()
                if hasattr(tensor, "to")
            }
            attention_mask = encoded["attention_mask"]
            encoded = filter_model_inputs(model, encoded)
            with autocast_context():
                outputs = model(**encoded)
                hidden_states = (
                    outputs.last_hidden_state
                    if hasattr(outputs, "last_hidden_state")
                    else outputs[0]
                )
                pooled = pool_hidden_states(
                    torch,
                    hidden_states,
                    attention_mask,
                    pooling,
                )
            vectors.append(pooled.float().cpu().numpy())
            print(
                f"Embedded {min(start + len(batch), len(model_inputs))}/"
                f"{len(model_inputs)} reads",
                flush=True,
            )
    return np.concatenate(vectors, axis=0), {
        "torch_version": torch.__version__,
        "transformers_version": transformers_version,
        "configured_attention_layers": attention_layers,
        "inference_dtype": str(inference_dtype),
    }


def embed(args: argparse.Namespace) -> None:
    import numpy as np

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    sidecar_path = output_path.with_suffix(".json")
    configs = load_model_config(args.config)
    if args.model_name not in configs:
        raise ValueError(f"Unknown model name: {args.model_name}")
    model_config = configs[args.model_name]
    if args.model_name == "vir2vec" and not args.model_path:
        raise ValueError(
            "Vir2vec requires --model-path pointing to an available checkpoint"
        )
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input chunk not found: {input_path}")

    if (output_path.exists() or sidecar_path.exists()) and not args.overwrite:
        if output_is_complete(
            output_path, sidecar_path, args.expected_reads
        ):
            print(f"Complete output exists; skipping {output_path}")
            return
        output_path.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)

    read_ids, timepoints, pairs, sequences = read_chunk(input_path)
    if args.expected_reads is not None and len(read_ids) != args.expected_reads:
        raise ValueError(
            f"Expected {args.expected_reads} reads, found {len(read_ids)}"
        )

    started = time.time()
    model_path = args.model_path or model_config.get("model_id")
    runtime: dict[str, object]
    if args.model_name == "kmer_spectrum":
        embeddings, runtime = embed_kmer_spectrum(sequences, model_config)
        model_path = None
    else:
        if not model_path:
            raise ValueError(f"No model path configured for {args.model_name}")
        embeddings, runtime = embed_neural(
            args, sequences, model_config, str(model_path)
        )

    if embeddings.shape[0] != len(read_ids) or embeddings.ndim != 2:
        raise RuntimeError("Embedding matrix does not match input read count")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains non-finite values")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.tmp"
    )
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            embeddings=embeddings.astype(np.float32, copy=False),
            read_ids=np.asarray(read_ids),
            timepoints=np.asarray(timepoints),
            pairs=np.asarray(pairs),
            sequence_lengths=np.asarray(
                [len(sequence) for sequence in sequences], dtype=np.int32
            ),
        )
    temporary.replace(output_path)

    sidecar = {
        "script_revision": SCRIPT_REVISION,
        "model_name": args.model_name,
        "model_path": model_path,
        "input_file": str(input_path),
        "output_file": str(output_path),
        "n_reads": len(read_ids),
        "embedding_dimension": int(embeddings.shape[1]),
        "input_transform": model_config["input_transform"],
        "token_pooling": model_config.get("token_pooling"),
        "batch_size": args.batch_size,
        "max_length": model_config.get("max_length"),
        "device": args.device,
        "precision": args.precision,
        "attention_backend": (
            args.attention_backend if args.model_name == "dnabert2" else None
        ),
        "elapsed_seconds": round(time.time() - started, 3),
        **runtime,
    }
    temporary_sidecar = sidecar_path.with_name(
        f".{sidecar_path.name}.{os.getpid()}.tmp"
    )
    temporary_sidecar.write_text(
        json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
    )
    temporary_sidecar.replace(sidecar_path)
    print(f"Wrote {output_path} with shape {embeddings.shape}")
    print(f"Wrote {sidecar_path}")


def main() -> None:
    embed(parse_args())


if __name__ == "__main__":
    main()
