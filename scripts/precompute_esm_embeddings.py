# -*- coding: utf-8 -*-
"""
precompute_esm_embeddings.py

Encodes every unique PFAM domain sequence in a BGC database with ESM-2 and writes the
vectors to a .npz cache, for the frozen (--esm_mode cached) training runs.

The sequences come from the DomainSequences table that bgc_reprocessing_sequences.py
writes, deduplicated by seq_hash, so each distinct domain sequence is encoded exactly
once however many clusters it occurs in. The rows of the cache are in the same order
load_domain_sequences returns (sorted by seq_hash), which is the order the domain_index
arrays in the datasets address.

Running this is only needed for --esm_tuning frozen and layer_mix. The arms that train
ESM or adapters on it (bitfit, ia3, lora, top_n, full) run ESM inside the training graph
and ignore the cache.

Usage:
    python scripts/precompute_esm_embeddings.py <DATABASE_FILE> <OUTPUT_NPZ> \
        [--esm_model esm2_t6_8M] [--esm_layers last|all] [--esm_pooling mean] \
        [--esm_encode_batch_size 64] [--esm_max_length 1024] [--device auto]

--esm_layers all stores every layer's output per sequence, which is what
--esm_tuning layer_mix needs; the file is then (n_layers + 1) times larger, so it is
practical for the small checkpoints (ESM-2 8M: 7 layers of 320) and gets heavy for the
large ones. --esm_layers last (the default) stores only the final layer and works with
--esm_tuning frozen.

Output (read by src.models.esm_encoder.load_embedding_cache):
    embeddings   (n_sequences, n_stored_layers, esm_dim) float16
    seq_hashes   the seq_hash of each row, in order
    model_name, pooling, layers, version
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

# Make the repository root importable so the `src` package resolves
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.loading import load_domain_sequences
from src.models.esm_encoder import (
    DEFAULT_ESM_MODEL, ESM_MODELS, POOLING_MODES, load_esm_backbone, pool_residues,
    resolve_esm_model, save_embedding_cache,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Encode every unique PFAM domain sequence with ESM-2 into a .npz cache")
    parser.add_argument("database_file", help="SQLite database from bgc_reprocessing_sequences.py")
    parser.add_argument("output_npz", help="Cache file to write (pass it to training as --esm_cache)")
    parser.add_argument("--esm_model", default=DEFAULT_ESM_MODEL,
                        help=f"ESM checkpoint: one of {', '.join(ESM_MODELS)}, or any HuggingFace "
                             f"ESM id (default {DEFAULT_ESM_MODEL})")
    parser.add_argument("--esm_layers", default="last", choices=["last", "all"],
                        help="Store only the final layer (default, works with --esm_tuning frozen) "
                             "or every layer (needed by --esm_tuning layer_mix)")
    parser.add_argument("--esm_pooling", default="mean", choices=list(POOLING_MODES),
                        help="How the per-residue outputs become one vector per domain (default mean, "
                             "over the amino acids only)")
    parser.add_argument("--esm_encode_batch_size", type=int, default=64,
                        help="Sequences encoded per forward pass (default 64)")
    parser.add_argument("--esm_max_length", type=int, default=1024,
                        help="Longer sequences are truncated (default 1024; ESM-2 was trained at 1022 "
                             "residues plus the two special tokens, and PFAM domains are far shorter)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="Device to run ESM on (default auto)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    try:
        from transformers import AutoTokenizer, AutoModel
    except ImportError as e:
        raise ImportError("This script needs the transformers package (pip install transformers).") from e

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)

    seq_hashes, sequences, _ = load_domain_sequences(args.database_file)
    lengths = [len(s) for s in sequences]
    print(f"{len(sequences)} unique domain sequences in {args.database_file} "
          f"(length {min(lengths)}-{max(lengths)}, mean {sum(lengths) / len(lengths):.1f})", flush=True)

    hf_id, _ = resolve_esm_model(args.esm_model)
    print(f"Loading {hf_id} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    # without the unused, randomly initialized pooling head (see load_esm_backbone)
    model = load_esm_backbone(AutoModel, hf_id)
    model.eval().to(device)

    esm_dim = model.config.hidden_size
    n_blocks = model.config.num_hidden_layers
    want_all_layers = args.esm_layers == "all"
    # hidden_states is the embedding output followed by each block's output
    layers = list(range(n_blocks + 1)) if want_all_layers else [n_blocks]
    print(f"{hf_id}: {n_blocks} transformer blocks of width {esm_dim}; storing "
          f"{len(layers)} layer(s) per sequence, pooling {args.esm_pooling}", flush=True)

    # Encoding the shortest sequences first means each batch is padded to a length close
    # to its own sequences' rather than to the longest in the whole database
    order = sorted(range(len(sequences)), key=lambda i: lengths[i])
    embeddings = np.zeros((len(sequences), len(layers), esm_dim), dtype=np.float16)

    started = time.time()
    n_done = 0
    with torch.no_grad():
        for start in range(0, len(order), args.esm_encode_batch_size):
            batch_rows = order[start:start + args.esm_encode_batch_size]
            batch = [sequences[i] for i in batch_rows]
            encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                max_length=args.esm_max_length)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            output = model(**encoded, output_hidden_states=want_all_layers)

            hidden = output.hidden_states if want_all_layers else [output.last_hidden_state]
            pooled = torch.stack(
                [pool_residues(layer, encoded["attention_mask"], args.esm_pooling)
                 for layer in hidden], dim=1)  # (batch, n_layers, esm_dim)
            embeddings[batch_rows] = pooled.to(torch.float16).cpu().numpy()

            n_done += len(batch_rows)
            if start % (args.esm_encode_batch_size * 50) == 0 or n_done == len(order):
                elapsed = time.time() - started
                rate = n_done / max(elapsed, 1e-6)
                print(f"  {n_done}/{len(sequences)} sequences, {rate:.0f}/s, "
                      f"{elapsed:.0f}s elapsed", flush=True)

    save_embedding_cache(args.output_npz, seq_hashes, embeddings,
                         model_name=args.esm_model, pooling=args.esm_pooling, layers=layers)
    size_mb = os.path.getsize(args.output_npz) / (1024 * 1024)
    print(f"Wrote {args.output_npz}: {embeddings.shape[0]} sequences x {embeddings.shape[1]} layer(s) "
          f"x {esm_dim} ({size_mb:.1f} MB)", flush=True)
    print(f"Train with: --esm_cache {args.output_npz} --esm_model {args.esm_model} "
          f"--esm_tuning {'layer_mix' if want_all_layers else 'frozen'}", flush=True)


if __name__ == "__main__":
    main()
