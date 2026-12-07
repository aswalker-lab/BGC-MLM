# -*- coding: utf-8 -*-
"""
Created on Tue Sep 30 11:11:39 2025

@author: Allison Walker

Top-K accuracy and pseudo-perplexity of a pretrained BGC-MLM model.

Updated for the reprocessed SQLite database (bgc_reprocessing.py), the new
tokenization and the int32 token-index data used by run_pretraining.py.

As in the original script, each position i = 1 .. max_bgc_length-1 is masked in
turn in every BGC that has a real token there (not PAD/CLS/SEP). The model
predicts the masked token from the rest of the BGC, and the prediction at that
position is scored. Masking every token once like this is also what
pseudo-perplexity needs, so both come from the same pass.

Usage (run from the repository root):
    python topKPrediction.py <MODEL_FILE> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> <D_MODEL> \
        <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> \
        [--eval_split all|val|train] [--seed 0] [--train_fraction 0.9] \
        [--token_list_file PATH] [--max_bgcs N]

Outputs (next to MODEL_FILE):
    <MODEL_FILE>_topK_accuracy.csv        same format as the original:
                                          avg loss,avg accuracy, avg top 5, top 10
                                          (means over positions, as in the original)
    <MODEL_FILE>_accuracy_by_position.csv same format as the original:
                                          index,accuracy,avg max log-probability
    <MODEL_FILE>_pseudo_perplexity.csv    pseudo-perplexity and token-level metrics (new)
    <MODEL_FILE>_metrics_by_position.csv  all per-position metrics with a header (new)
"""
import os
import sys
import math
import time

import numpy as np
import torch
from torch.utils.data import random_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import src.models.wrappers as model_wrappers
from src.data.loading import load_token_id_matrix
from src.utils import arg_parse

TOP_K = (5, 10)


def load_token_list(path):
    with open(path) as token_list_file:
        return [line.replace("\n", "") for line in token_list_file]


def select_bgcs(padded_bgcs, eval_split, seed, train_fraction):
    """
    eval_split="all": every BGC in the database (like the original, which used every
    file listed in data_set). "val"/"train": rebuild the split made by
    run_pretraining.py. torch.manual_seed(seed) followed by random_split on the same
    number of BGCs gives the same indices, so the database, unknown_threshold,
    max_bgc_length, seed and train_fraction must match the pretraining run.
    """
    if eval_split == "all":
        return np.arange(len(padded_bgcs))
    torch.manual_seed(seed)
    n_train = math.floor(train_fraction * len(padded_bgcs))
    train_set, val_set = random_split(range(len(padded_bgcs)), [n_train, len(padded_bgcs) - n_train])
    return np.array(sorted((val_set if eval_split == "val" else train_set).indices), dtype=np.int64)


@torch.no_grad()
def evaluate(mlm, padded_bgcs, token_list, batch_size, device, log_every=10):
    """
    For each position, mask that position in every BGC that has a real token there and
    record, per position: number of masked tokens, summed negative log-likelihood (NLL)
    of the true token, top-1/5/10 hits, and the summed maximum log-probability.
    NLL and hits are also summed separately for PFAM-domain tokens (not UNK, not
    structural tokens).
    """
    mlm.eval()  # dropout off, as in the original predictSequenceMetrics
    mask_id = token_list.index("MASK")
    special_ids = [token_list.index(t) for t in ("PAD", "CLS", "SEP")]
    non_pfam = {token_list.index(t) for t in ("PAD", "CLS", "SEP", "MASK", "UNK")}
    non_pfam |= {i for i, t in enumerate(token_list) if t.startswith("<") and t.endswith(">")}
    is_pfam = torch.ones(len(token_list), dtype=torch.bool)
    is_pfam[list(non_pfam)] = False
    is_pfam = is_pfam.to(device)

    seq_len = padded_bgcs.shape[1]
    per_position = []
    start = time.time()
    for pos in range(1, seq_len):
        # Original: skip BGCs whose label at this position is PAD/CLS/SEP
        rows = np.nonzero(~np.isin(padded_bgcs[:, pos], special_ids))[0]
        if len(rows) == 0:
            continue
        m = dict(position=pos, n=0, nll=0.0, top1=0, max_logprob=0.0,
                 n_pfam=0, nll_pfam=0.0, top1_pfam=0, **{f"top{k}": 0 for k in TOP_K})
        for b in range(0, len(rows), batch_size):
            x = torch.from_numpy(padded_bgcs[rows[b:b + batch_size]]).long().to(device)
            labels = x[:, pos].clone()
            x[:, pos] = mask_id
            # Encoder over the whole BGC, MLM head only at the masked position. Same values as
            # mlm(x)[:, pos] without computing vocabulary log-probabilities at every position.
            log_probs = mlm.mask_lm(mlm.bgc_mlm(x)[:, pos])          # (B, vocab), log-softmax
            nll = -log_probs.gather(1, labels[:, None]).squeeze(1)    # -log P(true token | rest of BGC)
            topk = log_probs.topk(max(TOP_K), dim=1).indices
            hit1 = topk[:, 0] == labels
            pfam = is_pfam[labels]

            m["n"] += len(labels)
            m["nll"] += nll.sum().item()
            m["top1"] += hit1.sum().item()
            for k in TOP_K:
                m[f"top{k}"] += (topk[:, :k] == labels[:, None]).any(dim=1).sum().item()
            m["max_logprob"] += log_probs.max(dim=1).values.sum().item()
            m["n_pfam"] += pfam.sum().item()
            m["nll_pfam"] += nll[pfam].sum().item()
            m["top1_pfam"] += hit1[pfam].sum().item()
        per_position.append(m)
        if pos % log_every == 0:
            print(f"position {pos}/{seq_len - 1}: {m['n']} masked tokens, "
                  f"accuracy {m['top1'] / m['n']:.4f}, loss {m['nll'] / m['n']:.4f} "
                  f"({time.time() - start:.0f}s)", flush=True)
    return per_position


def main(argv=None):
    args = arg_parse.parse_args("top_k_prediction", argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # load token list written by run_pretraining.py
    token_list_file = args.token_list_file or (
        "token_list_" + str(args.unknown_threshold) + "_" + str(args.max_bgc_length) + ".txt")
    token_list = load_token_list(token_list_file)
    print(f"Loaded {len(token_list)} tokens from {token_list_file}")

    # load model from file
    mlm = model_wrappers.create_mlm_model(
        vocab_size=len(token_list),
        seq_len=args.max_bgc_length,
        d_model=args.d_model,
        n_layers=args.n_layers,
        heads=args.heads,
        dropout=args.dropout
    )
    mlm.load_state_dict(torch.load(args.model_name, weights_only=True, map_location=device))
    mlm.to(device)

    # load BGCs from the database, encoded exactly as for pretraining
    padded_bgcs, n_loaded = load_token_id_matrix(args.data_set, token_list, args.max_bgc_length)
    print(f"Loaded {n_loaded} sequences, " + str(len(padded_bgcs)) + " BGCs under length threshold")

    indices = select_bgcs(padded_bgcs, args.eval_split, args.seed, args.train_fraction)
    if args.max_bgcs is not None and args.max_bgcs < len(indices):
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(indices, size=args.max_bgcs, replace=False))
    padded_bgcs = padded_bgcs[indices]
    print(f"Evaluating {len(padded_bgcs)} BGCs (eval_split={args.eval_split}"
          + (f", random subset of {args.max_bgcs}" if args.max_bgcs else "") + ")")
    if args.eval_split == "all":
        print("Note: eval_split=all includes BGCs the model was trained on if this is the "
              "pretraining database; use --eval_split val for held-out BGCs.")

    per_position = evaluate(mlm, padded_bgcs, token_list, args.batch_size, device)
    if not per_position:
        raise ValueError("No tokens to evaluate.")

    # ---- original metrics: averaged over positions (each position weighted equally)
    n_positions = len(per_position)
    avg_loss = sum(m["nll"] / m["n"] for m in per_position) / n_positions
    avg_accuracy = sum(m["top1"] / m["n"] for m in per_position) / n_positions
    avg_5_accuracy = sum(m["top5"] / m["n"] for m in per_position) / n_positions
    avg_10_accuracy = sum(m["top10"] / m["n"] for m in per_position) / n_positions

    with open(args.model_name + "_topK_accuracy.csv", 'w') as outfile:
        outfile.write("avg loss,avg accuracy, avg top 5, top 10\n")
        outfile.write(str(avg_loss) + "," + str(avg_accuracy) + "," + str(avg_5_accuracy) + "," + str(avg_10_accuracy) + "\n")

    with open(args.model_name + "_accuracy_by_position.csv", 'w') as outfile:
        for i, m in enumerate(per_position):
            outfile.write(str(i) + "," + str(m["top1"] / m["n"]) + "," + str(m["max_logprob"] / m["n"]) + "\n")

    # ---- pseudo-perplexity: over all masked tokens (each token weighted equally)
    n_tokens = sum(m["n"] for m in per_position)
    total_nll = sum(m["nll"] for m in per_position)
    n_pfam = sum(m["n_pfam"] for m in per_position)
    total_nll_pfam = sum(m["nll_pfam"] for m in per_position)
    token_metrics = {
        "n_bgcs": len(padded_bgcs),
        "n_masked_tokens": n_tokens,
        "mean_nll": total_nll / n_tokens,
        "pseudo_perplexity": math.exp(total_nll / n_tokens),
        "token_accuracy": sum(m["top1"] for m in per_position) / n_tokens,
        **{f"token_top{k}_accuracy": sum(m[f"top{k}"] for m in per_position) / n_tokens for k in TOP_K},
        "n_masked_pfam_tokens": n_pfam,
        "pseudo_perplexity_pfam": math.exp(total_nll_pfam / n_pfam) if n_pfam else float("nan"),
        "token_accuracy_pfam": sum(m["top1_pfam"] for m in per_position) / n_pfam if n_pfam else float("nan"),
    }
    with open(args.model_name + "_pseudo_perplexity.csv", 'w') as outfile:
        outfile.write(",".join(token_metrics) + "\n")
        outfile.write(",".join(str(v) for v in token_metrics.values()) + "\n")

    with open(args.model_name + "_metrics_by_position.csv", 'w') as outfile:
        outfile.write("position,n_masked_tokens,avg_loss,pseudo_perplexity,accuracy,"
                      + ",".join(f"top{k}_accuracy" for k in TOP_K) + ",avg_max_logprob\n")
        for m in per_position:
            outfile.write(",".join(str(v) for v in [
                m["position"], m["n"], m["nll"] / m["n"], math.exp(m["nll"] / m["n"]), m["top1"] / m["n"],
                *[m[f"top{k}"] / m["n"] for k in TOP_K], m["max_logprob"] / m["n"]]) + "\n")

    print(f"avg loss {avg_loss:.4f} | avg accuracy {avg_accuracy:.4f} | avg top 5 {avg_5_accuracy:.4f} | "
          f"avg top 10 {avg_10_accuracy:.4f}  (means over positions, as in the original)")
    print(f"pseudo-perplexity {token_metrics['pseudo_perplexity']:.3f} over {n_tokens} masked tokens | "
          f"PFAM tokens only {token_metrics['pseudo_perplexity_pfam']:.3f} | vocab size {len(token_list)}")
    print(f"Results written to {args.model_name}_topK_accuracy.csv, _accuracy_by_position.csv, "
          f"_pseudo_perplexity.csv, _metrics_by_position.csv")


if __name__ == "__main__":
    main()
