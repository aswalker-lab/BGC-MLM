# -*- coding: utf-8 -*-
"""
check_regression_nan.py

Diagnoses NaN losses in run_regression.py: builds the data and model exactly as
run_regression.py does, runs ONE training-mode forward pass on the first batch and
reports the first layer whose output is not finite. No training, nothing written.

Usage: identical arguments to run_regression.py, e.g.
    python scripts/check_regression_nan.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> \
        <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <REGRESSION_VALUES_FILE> [options]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import arg_parse
from src.data.loading import parse_regression_file, load_labeled_token_id_matrix
from src.data.wrappers import BGCRegressionTokenIdDataset
from src.models.architecture import BGCRegression
from src.models.wrappers import create_mlm_model


def finite(t):
    return bool(torch.isfinite(t).all())


def main(argv=None):
    args = arg_parse.parse_args("run_regression", argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("args:", {k: v for k, v in vars(args).items()})

    token_list_file = args.token_list_file or (
        "token_list_" + str(args.unknown_threshold) + "_" + str(args.max_bgc_length) + ".txt")
    with open(token_list_file) as f:
        token_list = [line.replace("\n", "") for line in f]
    print(f"\n[tokens] {len(token_list)} tokens from {token_list_file}; first 5: {token_list[:5]}")

    # ---- label file
    regression_types, bgc_values = parse_regression_file(args.regression_file)
    lengths = {len(v) for v in bgc_values.values()}
    print(f"\n[labels] {args.regression_file}")
    print(f"  {len(regression_types)} target columns: {regression_types[:5]}{' ...' if len(regression_types) > 5 else ''}")
    print(f"  {len(bgc_values)} IDs; values per row: {sorted(lengths)}")
    with open(args.regression_file) as f:
        print(f"  first line (repr): {f.readline()[:200]!r}")
    if not regression_types or lengths == {0}:
        print("  PROBLEM: no target columns -> output layer has 0 units -> MSELoss is NaN. "
              "Is the file comma-separated?")

    # ---- data
    padded, names, stats = load_labeled_token_id_matrix(
        args.data_set, token_list, args.max_bgc_length, bgc_values, None)
    print(f"\n[data] stats {stats}; {len(names)} BGCs used; matrix {padded.shape}")
    if not names:
        print("  PROBLEM: no BGCs loaded"); return
    y = np.array([bgc_values[n] for n in names], dtype=np.float32)
    print(f"  targets shape {y.shape}; finite: {np.isfinite(y).all()}; "
          f"abs max {np.abs(y).max() if y.size else 'n/a'}")
    print(f"  token ids: min {padded.min()}, max {padded.max()} (must be < {len(token_list)}); "
          f"all-PAD rows: {int((padded.max(axis=1) == 0).sum())}")

    # ---- model, as run_regression.py
    mlm = create_mlm_model(vocab_size=len(token_list), seq_len=args.max_bgc_length, d_model=args.d_model,
                           n_layers=args.n_layers, heads=args.heads, dropout=args.dropout)
    if not args.from_scratch:
        sd = torch.load(args.model_name, weights_only=True, map_location=device)
        bad = [k for k, v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
        print(f"\n[weights] non-finite tensors: {bad or 'none'}")
        mlm.load_state_dict(sd)
    model = BGCRegression(mlm.bgc_mlm, args.d_model, y.shape[1], freeze=args.freeze != 0).to(device)
    zero = [n for n, p in model.named_parameters() if p.numel() == 0]
    print(f"[model] zero-element parameters: {zero or 'none'}; output units: {y.shape[1]}")

    # ---- one forward pass in training mode, first non-finite layer
    ds = BGCRegressionTokenIdDataset(padded, token_list, y, seq_len=args.max_bgc_length)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)))
    x, target = batch["bert_input"].to(device), batch["regression_value"].to(device)
    first_bad = []

    def hook(name):
        def fn(module, inp, out):
            if isinstance(out, torch.Tensor) and not first_bad and not finite(out):
                first_bad.append(name)
        return fn
    for name, module in model.named_modules():
        if name:
            module.register_forward_hook(hook(name))

    model.train()
    with torch.no_grad():
        out = model(x)
        loss = torch.nn.MSELoss()(out, target)
    print(f"\n[forward] batch {tuple(x.shape)} -> output {tuple(out.shape)}; output finite: {finite(out)}")
    print(f"  first layer with non-finite output: {first_bad[0] if first_bad else 'none'}")
    print(f"  loss: {loss.item()}")


if __name__ == "__main__":
    main()
