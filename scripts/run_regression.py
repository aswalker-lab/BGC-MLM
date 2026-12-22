# -*- coding: utf-8 -*-
"""
run_regression.py

Regression fine-tuning of a pretrained BGC-MLM model.
Reproduces regressionTask.py from the original repo (main branch), updated for:
  - the SQLite database from bgc_reprocessing.py and its tokenization
    (BGCs encoded exactly as for pretraining: src.data.loading)
  - the token list written by run_pretraining.py
  - PyTorch Lightning (same optimizer and loss; Version 3 learning-rate schedule:
    --lr is the peak, linear warmup over --warmup_fraction of the steps, then cosine decay)
--from_scratch (requires --freeze 0) covers regressionTaksFromScratch.py and --evaluate_only covers
regressionTaskTest.py.

Usage (from the repository root):
    python scripts/run_regression.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> \
        <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <REGRESSION_VALUES_FILE> \
        [--seed 0] [--model_output regression] [--freeze 1] [--epochs 400] [--train_fraction 0.9] \
        [--reverse_prob 0.5] [--bgc_list FILE] [--token_list_file FILE] [--num_workers N] [--log_freq 100] \
        [--save_best 1] [--lr LR] [--warmup_fraction 0.06] \
        [--evaluate_only [--eval_minimal_output 1]] [--from_scratch --freeze 0]

--reverse_prob is data augmentation: with that probability a training BGC's token order is
reversed (a BGC read in either direction makes the same product, and the targets are per
BGC). Only the span between CLS and SEP is reversed. The validation split and every
evaluation pass use the stored order. Pass 0 to disable it.
--save_best 1 (the default) ends training on the weights from the epoch with the lowest
validation loss instead of the last epoch's; the saved model, the metrics, plots and
predictions use those weights. Pass 0 for the previous behaviour.

REGRESSION_VALUES_FILE: CSV, header "bgc_id,<target1>,<target2>,..." then one row of
numeric values per BGC. bgc_id is matched to database rows by locus/region (see
src.data.loading.bgc_name_candidates), e.g. MIBiG IDs such as BGC0000002.

Targets are standardized for training: (value - mean) / std per target, with the mean and
std of the training split, stored in the saved model (BGCRegression.target_mean/target_std).
Metrics, plots and predictions are in the original units (predictions are unscaled with the
stored values, also with --evaluate_only); the loss file is in standardized units.

Outputs (training):
    <PRETRAINED_MODEL>_<model_output>                   regression model state_dict (as the original)
    regression_loss_file.txt                            epoch,train_loss,val_loss (MSE of standardized targets)
    <target>.png                                        true vs predicted, train blue / val orange (as the original)
    <PRETRAINED_MODEL>_<model_output>_metrics.csv       per-target MSE/MAE/Pearson (new; the original only printed them)
    <PRETRAINED_MODEL>_<model_output>_predictions.csv   per-BGC true and predicted values (new)
Outputs (--evaluate_only, PRETRAINED_MODEL = trained regression model):
    <DATABASE>_<REGRESSION_VALUES_FILE>_regression.txt  model_name,MAE,MSE,pearsons_r, appended (as regressionTaskTest.py)
    <target>_<DATABASE>.png                             true vs predicted (as regressionTaskTest.py)
    <PRETRAINED_MODEL>_<DATABASE>_metrics.csv, <PRETRAINED_MODEL>_<DATABASE>_predictions.csv
    With --eval_minimal_output 1 (the default) only the summary _regression.txt is appended to;
    pass --eval_minimal_output 0 to also write the plots, metrics CSV and predictions CSV.
"""
import os
import sys
import csv
import math

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")  # no display on Slurm/Colab workers
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import arg_parse
from src.data.loading import parse_regression_file, load_labeled_token_id_matrix
from src.data.wrappers import (BGCRegressionTokenIdDataset, batch_padding_collate,
                               augmented_random_split)
from src.models.architecture import BGCRegression, check_layernorm_keys
from src.models.wrappers import create_mlm_model
from src.training.trainer import (BGCRegressionLightningModule, LossHistoryCallback, BestEpochCallback,
                                  default_num_workers, single_process_plugins)


def load_token_list(path):
    with open(path) as token_list_file:
        return [line.replace("\n", "") for line in token_list_file]


def write_loss_file(train_loss_list, val_loss_list, path="regression_loss_file.txt"):
    """ Same file name and format as the original. """
    with open(path, 'w') as loss_outfile:
        for i in range(0, len(train_loss_list)):
            loss_outfile.write(str(i) + "," + str(train_loss_list[i]) + "," + str(val_loss_list[i]) + "\n")


@torch.no_grad()
def predict(model, dataset, batch_size, device):
    """
    Predictions and true values in the original (unscaled) units, in dataset order
    (original BGCRegressionTrainier.predict). The model predicts standardized values;
    model.unscale applies the training-split mean/std stored in the model.
    """
    model.eval()
    model.to(device)
    predictions, values = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=batch_padding_collate):
        predictions.append(model.unscale(model(batch["bert_input"].to(device))).cpu())
        values.append(batch["regression_value"])
    return torch.cat(values).numpy(), torch.cat(predictions).numpy()


def regression_metrics(regression_types, splits):
    """
    Per target and split, prints MSE, MAE and Pearson's correlation as the original.
    splits: list of (name, true_y, predicted_y) arrays of shape (n_bgcs, n_targets).
    """
    rows = []
    for i, target in enumerate(regression_types):
        print(target)
        for split, true_all, predicted_all in splits:
            true_y, predicted_y = true_all[:, i], predicted_all[:, i]
            mse = mean_squared_error(true_y, predicted_y)
            mae = mean_absolute_error(true_y, predicted_y)
            if len(true_y) > 1 and np.ptp(true_y) > 0 and np.ptp(predicted_y) > 0:
                corr = pearsonr(true_y, predicted_y)
                r, p = float(corr.statistic), float(corr.pvalue)
            else:  # undefined for constant values or a single BGC
                r, p = float("nan"), float("nan")
            print(split.capitalize() + " MSE: " + str(mse))
            print(split.capitalize() + " MAE: " + str(mae))
            print("Pearson's correlation: r=" + str(r) + ", p=" + str(p))
            rows.append({"target": target, "split": split, "n": len(true_y),
                         "mse": mse, "mae": mae, "pearson_r": r, "pearson_p": p})
    return rows


def plot_true_vs_predicted(regression_types, splits, path_fn):
    """ One scatter plot per target, all splits on the same axes (train blue, val orange, as the original). """
    colors = {"train": "blue", "val": "orange", "test": "blue"}
    for i, target in enumerate(regression_types):
        plt.figure()
        all_values = [0.0]  # the original always included 0 in the axis range
        for split, true_all, predicted_all in splits:
            plt.scatter(true_all[:, i], predicted_all[:, i], c=colors.get(split, "blue"), label=split)
            all_values += list(true_all[:, i]) + list(predicted_all[:, i])
        plt.xlim(min(all_values), max(all_values))
        plt.ylim(min(all_values), max(all_values))
        plt.xlabel("True value")
        plt.ylabel("Predicted value")
        plt.title(target)
        if len(splits) > 1:
            plt.legend()
        plt.savefig(path_fn(target))
        plt.close()


def write_metrics_file(rows, path, model):
    """ Metrics are in original units; target_mean/target_std are the scaling stored in the model. """
    means, stds = model.target_mean.tolist(), model.target_std.tolist()
    targets = list(dict.fromkeys(row["target"] for row in rows))
    scaling = {t: (means[i], stds[i]) for i, t in enumerate(targets)} if len(targets) == len(means) else {}
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["target", "split", "n", "mse", "mae", "pearson_r", "pearson_p",
                                               "target_mean", "target_std"])
        writer.writeheader()
        for row in rows:
            mean, std = scaling.get(row["target"], ("", ""))
            writer.writerow({**row, "target_mean": mean, "target_std": std})
    print(f"Metrics written to {path}")


def write_predictions_file(regression_types, splits, path):
    """ splits: list of (name, bgc_names, true_y, predicted_y). """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bgc_id", "split"] + [f"true_{t}" for t in regression_types]
                        + [f"predicted_{t}" for t in regression_types])
        for split, names, true_y, predicted_y in splits:
            for name, t, p in zip(names, true_y, predicted_y):
                writer.writerow([name, split] + list(t) + list(p))
    print(f"Predictions written to {path}")


def append_test_summary(rows, model_name, data_set, regression_file):
    """ Summary file of regressionTaskTest.py: one line per target, appended across models. """
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    path = stem(data_set) + "_" + stem(regression_file) + "_regression.txt"
    new_file = not os.path.isfile(path)
    with open(path, "a") as outfile:
        if new_file:
            outfile.write("model_name,MAE,MSE,pearsons_r\n")
        for row in rows:
            outfile.write(os.path.basename(model_name) + "_" + str(row["target"]) + ","
                          + str(row["mae"]) + "," + str(row["mse"]) + "," + str(row["pearson_r"]) + "\n")
    print(f"Summary appended to {path}")


def print_target_scaling(regression_types, model):
    print("Target scaling (training split; the model predicts (value - mean) / std):")
    for t, m, s in zip(regression_types, model.target_mean.tolist(), model.target_std.tolist()):
        print(f"  {t}: mean {m:.6g}, std {s:.6g}")


def main(argv=None):
    args = arg_parse.parse_args("run_regression", argv)
    arg_parse.check_from_scratch_freeze(args)
    # --seed for Python's random, NumPy, torch (CPU and CUDA) and DataLoader workers
    pl.seed_everything(args.seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("cuda available")
    print(torch.cuda.is_available())
    model_output = args.model_output or "regression"
    db_name = os.path.splitext(os.path.basename(args.data_set))[0]
    # evaluate only: named after the database too, so the training run's files are not overwritten
    output_path = args.model_name + ("_" + db_name if args.evaluate_only else "_" + model_output)

    # ---- token list written by run_pretraining.py (same vocabulary as the pretrained model)
    token_list_file = args.token_list_file or (
        "token_list_" + str(args.unknown_threshold) + "_" + str(args.max_bgc_length) + ".txt")
    token_list = load_token_list(token_list_file)
    print(f"Loaded {len(token_list)} tokens from {token_list_file}")

    # ---- model (original: build BGC_MLM + MLM, then load the pretrained weights)
    mlm = create_mlm_model(
        vocab_size=len(token_list),
        seq_len=args.max_bgc_length,
        d_model=args.d_model,
        n_layers=args.n_layers,
        heads=args.heads,
        dropout=args.dropout
    )
    if args.evaluate_only:
        print(f"Evaluate only: regression model weights will be loaded from {args.model_name}")
    elif args.from_scratch:
        print("Training from scratch (random initialization, no pretrained weights)")
    else:
        state_dict = torch.load(args.model_name, weights_only=True, map_location=device)
        check_layernorm_keys(state_dict, args.model_name)
        vocab_in_model = state_dict["bgc_mlm.embedding.token.weight"].shape[0]
        if vocab_in_model != len(token_list):
            raise ValueError(f"{args.model_name} was trained with {vocab_in_model} tokens but {token_list_file} "
                             f"has {len(token_list)}. Use the token list written by the same pretraining run.")
        mlm.load_state_dict(state_dict)
    mlm.to(device)

    # ---- regression values
    regression_types, bgc_values = parse_regression_file(args.regression_file)
    if not regression_types or not any(bgc_values.values()):
        # Otherwise the output layer has 0 units and MSELoss of an empty tensor is NaN
        raise ValueError(f"{args.regression_file}: no regression target columns found. Expected a "
                         "comma-separated file with header 'bgc_id,<target1>,...' (tab- or "
                         "semicolon-separated files are not supported).")
    print(f"{len(regression_types)} regression targets, values for {len(bgc_values)} BGC IDs")
    allowed_names = None
    if args.bgc_list:
        with open(args.bgc_list) as f:
            allowed_names = {line.strip() for line in f if line.strip()}

    # ---- BGCs from the database that have values
    padded_bgcs, bgc_names, stats = load_labeled_token_id_matrix(
        args.data_set, token_list, args.max_bgc_length, bgc_values, allowed_names)
    print(f"Matched {stats['matched']} BGCs with regression values in the database; {stats['unmatched_labels']} "
          f"IDs not found; {stats['duplicate_matches']} extra database rows matched an already used ID (ignored)")
    print(str(len(bgc_names)) + " BGCs under length threshold")
    if stats["too_long"]:
        print(f"{stats['too_long']} matched BGCs skipped: more than max_bgc_length - 2 = "
              f"{args.max_bgc_length - 2} tokens")
    if not bgc_names:
        if stats["matched"]:
            raise ValueError(f"All {stats['matched']} matched BGCs are longer than max_bgc_length - 2 = "
                             f"{args.max_bgc_length - 2} tokens; a model pretrained with a larger "
                             "max_bgc_length is needed.")
        raise ValueError("No BGCs with regression values found in the database "
                         "(check that the bgc_id values match the database).")
    y_vals = np.array([bgc_values[name] for name in bgc_names], dtype=np.float32)
    n_tasks = y_vals.shape[1]
    if n_tasks != len(regression_types):
        raise ValueError(f"{args.regression_file}: header has {len(regression_types)} targets "
                         f"but rows have {n_tasks} values")

    # Two views of the same rows: the training split reverses a BGC's token order with
    # probability --reverse_prob, every evaluation uses the stored order
    train_dataset = BGCRegressionTokenIdDataset(
        padded_bgcs, token_list, y_vals, seq_len=args.max_bgc_length, reverse_prob=args.reverse_prob)
    regression_dataset = BGCRegressionTokenIdDataset(
        padded_bgcs, token_list, y_vals, seq_len=args.max_bgc_length)

    # regressionTask.py used --freeze (default 1); --from_scratch requires --freeze 0
    # (check_from_scratch_freeze), as regressionTaksFromScratch.py trained the whole model
    freeze = args.freeze != 0

    # ---- evaluate only (regressionTaskTest.py): metrics for every BGC with values
    if args.evaluate_only:
        regression_model = BGCRegression(mlm.bgc_mlm, args.d_model, n_tasks, freeze=True)
        state_dict = torch.load(args.model_name, weights_only=True, map_location=device)
        check_layernorm_keys(state_dict, args.model_name)
        if "target_mean" not in state_dict:
            raise ValueError(f"{args.model_name} has no target scaling (target_mean/target_std): it was "
                             "trained before targets were standardized. Retrain it with the current code.")
        regression_model.load_state_dict(state_dict)
        print_target_scaling(regression_types, regression_model)
        true_y, predicted_y = predict(regression_model, regression_dataset, args.batch_size, device)
        rows = regression_metrics(regression_types, [("test", true_y, predicted_y)])
        append_test_summary(rows, args.model_name, args.data_set, args.regression_file)
        if args.eval_minimal_output:
            return
        plot_true_vs_predicted(regression_types, [("test", true_y, predicted_y)],
                               lambda t: f"{t}_{db_name}.png")
        write_metrics_file(rows, output_path + "_metrics.csv", regression_model)
        write_predictions_file(regression_types, [("test", bgc_names, true_y, predicted_y)],
                               output_path + "_predictions.csv")
        return

    n_train = math.floor(args.train_fraction * len(bgc_names))
    # train_set is augmented; val_set and eval_train_set (the training BGCs, for the metrics,
    # plots and predictions below) come from the unaugmented dataset. The split itself is as
    # before for a given --seed.
    train_set, val_set, eval_train_set = augmented_random_split(
        train_dataset, regression_dataset, n_train)
    print(f"train len {len(train_set)}, val len {len(val_set)}")
    print(f"Reversed-BGC augmentation: p={args.reverse_prob} on the training split "
          "(validation and the metrics are never reversed)" if args.reverse_prob else
          "Reversed-BGC augmentation: off (--reverse_prob 0)")

    regression_model = BGCRegression(mlm.bgc_mlm, args.d_model, n_tasks, freeze=freeze)
    # Standardize the targets with the mean/std of the TRAINING split only (stored in the
    # model, so evaluation and prediction use the same values)
    regression_model.set_target_scaling(y_vals[train_set.indices])
    print_target_scaling(regression_types, regression_model)

    num_workers = default_num_workers() if args.num_workers is None else args.num_workers
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              pin_memory=torch.cuda.is_available(), num_workers=num_workers,
                              collate_fn=batch_padding_collate)  # pad each batch to its longest BGC
    # Original validated with a fixed batch size of 64
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=num_workers,
                            collate_fn=batch_padding_collate)

    pl_module = BGCRegressionLightningModule(regression_model, lr=arg_parse.finetune_lr(args),
        warmup_fraction=args.warmup_fraction)
    # Original wrote the loss file after epochs 10, 20 and 50, and at the end
    loss_history = LossHistoryCallback(write_fn=write_loss_file, write_epochs=(10, 20, 50), log_freq=args.log_freq)
    # after loss_history in the callbacks list: it reads that epoch's recorded validation loss
    best_epoch = BestEpochCallback(loss_history) if args.save_best else None
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        enable_checkpointing=True,
        default_root_dir=os.getcwd(),
        callbacks=[loss_history] + ([best_epoch] if best_epoch else []),
        plugins=single_process_plugins(),  # ignore Slurm --ntasks (single process)
        enable_progress_bar=False  # LossHistoryCallback prints every log_freq batches instead
    )
    print(f"DataLoader workers: {num_workers}")
    print(f"Peak learning rate: {arg_parse.finetune_lr(args):g}" + ("" if args.lr is not None else " (default for this --freeze/--from_scratch setting)"))
    print("Starting Training with PyTorch Lightning..."
          + ("" if best_epoch else " (--save_best 0: the last epoch's weights are kept)"))
    trainer.fit(pl_module, train_loader, val_loader)
    write_loss_file(loss_history.train_loss_list, loss_history.val_loss_list)
    # the saved model, and the metrics below, use the restored weights
    if best_epoch:
        best_epoch.restore(regression_model)

    # check metrics
    val_true, val_predictions = predict(regression_model, val_set, args.batch_size, device)
    train_true, train_predictions = predict(regression_model, eval_train_set, args.batch_size, device)
    print(val_predictions.shape)
    splits = [("train", train_true, train_predictions), ("val", val_true, val_predictions)]
    rows = regression_metrics(regression_types, splits)
    plot_true_vs_predicted(regression_types, splits, lambda t: f"{t}.png")
    write_metrics_file(rows, output_path + "_metrics.csv", regression_model)
    write_predictions_file(
        regression_types,
        [("train", [bgc_names[i] for i in train_set.indices], train_true, train_predictions),
         ("val", [bgc_names[i] for i in val_set.indices], val_true, val_predictions)],
        output_path + "_predictions.csv")

    torch.save(regression_model.state_dict(), output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    # The __main__ guard is required: DataLoader workers re-import this module on Windows
    main()
