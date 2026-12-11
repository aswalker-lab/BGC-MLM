# -*- coding: utf-8 -*-
"""
run_classification.py

Multilabel classification fine-tuning of a pretrained BGC-MLM model.
Reproduces classificationTask.py from the original repo (main branch), updated for:
  - the SQLite database from bgc_reprocessing.py and its tokenization
    (BGCs encoded exactly as for pretraining: src.data.loading)
  - the token list written by run_pretraining.py
  - PyTorch Lightning (same optimizer, learning-rate schedule and loss)

Usage (from the repository root):
    python scripts/run_classification.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> \
        <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <CLASSIFICATION_LABELS_FILE> \
        [--seed 0] [--model_output classification] [--freeze 1] [--epochs 50] [--use_pos_weights 1] \
        [--write_metrics 1] [--train_fraction 0.9] [--bgc_list FILE] [--token_list_file FILE] \
        [--num_workers N] [--log_freq 100] [--evaluate_only] [--from_scratch --freeze 0]

CLASSIFICATION_LABELS_FILE: CSV, header "bgc_id,<class1>,<class2>,..." then one row of
0/1 labels per BGC. bgc_id is matched to database rows by locus/region (see
src.data.loading.bgc_name_candidates), e.g. MIBiG IDs such as BGC0000002.

Outputs:
    <PRETRAINED_MODEL>_<model_output>                 classifier state_dict (as the original)
    classification_loss_file.txt                      epoch,train_loss,val_loss (as the original)
    <PRETRAINED_MODEL>_<model_output>_metrics.csv     per-class metrics (new; the original only printed them)
"""
import os
import sys
import csv
import math

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import arg_parse
from src.data.loading import parse_classification_file, load_labeled_token_id_matrix
from src.data.wrappers import BGCClassificationTokenIdDataset
from src.models.architecture import BGCMultiLabelClassifier
from src.models.wrappers import create_mlm_model
from src.training.trainer import BGCMultiLabelLightningModule, LossHistoryCallback, default_num_workers, single_process_plugins


def load_token_list(path):
    with open(path) as token_list_file:
        return [line.replace("\n", "") for line in token_list_file]


def write_loss_file(train_loss_list, val_loss_list, path="classification_loss_file.txt"):
    """ Same file name and format as the original. """
    with open(path, 'w') as loss_outfile:
        for i in range(0, len(train_loss_list)):
            loss_outfile.write(str(i) + "," + str(train_loss_list[i]) + "," + str(val_loss_list[i]) + "\n")


@torch.no_grad()
def predict(model, dataset, batch_size, device):
    """ Sigmoid probabilities and true labels, in dataset order (original BGCMultiLabelTrainier.predict). """
    model.eval()
    model.to(device)
    probabilities, labels = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        probabilities.append(torch.sigmoid(model(batch["bert_input"].to(device))).cpu())
        labels.append(batch["classification_label"])
    return torch.cat(labels).numpy(), torch.cat(probabilities).numpy()


def classification_metrics(classification_types, splits):
    """
    Per class, prints accuracy, balanced accuracy, precision, recall (threshold 0.5) and
    ROC AUC for each split, as the original. splits: list of (name, true_y, predicted_y).
    As in the original, a class is skipped when a split has fewer than 2 positives, and
    the remaining splits of that class are skipped too.
    """
    rows = []
    for i, class_name in enumerate(classification_types):
        print(class_name)
        for split, true_all, predicted_all in splits:
            true_y = [int(v) for v in true_all[:, i]]
            if sum(true_y) < 2:
                print("not enough of class")
                break
            predicted_y = predicted_all[:, i]
            predicted_y_class = [x > 0.5 for x in predicted_y]
            row = {
                "class": class_name, "split": split, "n": len(true_y), "n_positive": sum(true_y),
                "accuracy": accuracy_score(true_y, predicted_y_class),
                "balanced_accuracy": balanced_accuracy_score(true_y, predicted_y_class),
                "precision": precision_score(true_y, predicted_y_class),
                "recall": recall_score(true_y, predicted_y_class),
                "roc_auc": roc_auc_score(true_y, predicted_y),
            }
            print(split + " accuracy: " + str(row["accuracy"]))
            print(split + " balanced accuracy: " + str(row["balanced_accuracy"]))
            print(split + " precision: " + str(row["precision"]))
            print(split + " recall: " + str(row["recall"]))
            print(split + " ROC AUC: " + str(row["roc_auc"]))
            rows.append(row)
    return rows


def write_metrics_file(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "split", "n", "n_positive", "accuracy",
                                               "balanced_accuracy", "precision", "recall", "roc_auc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metrics written to {path}")


def main(argv=None):
    args = arg_parse.parse_args("run_classification", argv)
    arg_parse.check_from_scratch_freeze(args)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("cuda available")
    print(torch.cuda.is_available())
    model_output = args.model_output or "classification"
    output_path = args.model_name + "_" + model_output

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
        print(f"Evaluate only: classifier weights will be loaded from {args.model_name}")
    elif args.from_scratch:
        print("Training from scratch (random initialization, no pretrained weights)")
    else:
        state_dict = torch.load(args.model_name, weights_only=True, map_location=device)
        vocab_in_model = state_dict["bgc_mlm.embedding.token.weight"].shape[0]
        if vocab_in_model != len(token_list):
            raise ValueError(f"{args.model_name} was trained with {vocab_in_model} tokens but {token_list_file} "
                             f"has {len(token_list)}. Use the token list written by the same pretraining run.")
        mlm.load_state_dict(state_dict)
    mlm.to(device)

    # ---- labels (whole file, as the original: pos_weights use counts from every labeled BGC)
    classification_types, classification_counts, bgc_classifications, total_count = \
        parse_classification_file(args.classification_file)
    allowed_names = None
    if args.bgc_list:
        with open(args.bgc_list) as f:
            allowed_names = {line.strip() for line in f if line.strip()}

    # ---- BGCs from the database that have labels
    padded_bgcs, bgc_names, stats = load_labeled_token_id_matrix(
        args.data_set, token_list, args.max_bgc_length, bgc_classifications, allowed_names)
    print(f"Matched {stats['matched']} labeled BGCs in the database; {stats['unmatched_labels']} label IDs "
          f"not found; {stats['duplicate_matches']} extra database rows matched an already used ID (ignored)")
    print(str(len(bgc_names)) + " BGCs under length threshold")
    if stats["too_long"]:
        print(f"{stats['too_long']} matched BGCs skipped: more than max_bgc_length - 2 = "
              f"{args.max_bgc_length - 2} tokens")
    if not bgc_names:
        if stats["matched"]:
            raise ValueError(f"All {stats['matched']} matched BGCs are longer than max_bgc_length - 2 = "
                             f"{args.max_bgc_length - 2} tokens; a model pretrained with a larger "
                             "max_bgc_length is needed.")
        raise ValueError("No labeled BGCs found in the database (check that the bgc_id values match the database).")
    y_vals = np.array([bgc_classifications[name] for name in bgc_names], dtype=np.int64)

    pos_weights = []
    for c in classification_counts:
        if args.use_pos_weights == 0:
            pos_weights.append(1)
            continue
        if classification_counts[c] != 0:
            pos_weights.append((total_count - classification_counts[c]) / classification_counts[c])
        else:
            pos_weights.append((total_count - classification_counts[c]) / 1)
    print(pos_weights)
    pos_weights = torch.as_tensor(pos_weights, dtype=torch.float)

    classification_dataset = BGCClassificationTokenIdDataset(
        padded_bgcs, token_list, y_vals, seq_len=args.max_bgc_length)

    # --from_scratch requires --freeze 0 (check_from_scratch_freeze), as
    # classificationTaskFromScratch.py trained the whole model
    freeze = args.freeze != 0

    # ---- evaluate only: metrics for every labeled BGC with a trained classifier
    if args.evaluate_only:
        classifier_model = BGCMultiLabelClassifier(mlm.bgc_mlm, args.d_model, y_vals.shape[1], freeze=freeze)
        classifier_model.load_state_dict(torch.load(args.model_name, weights_only=True, map_location=device))
        true_y, predicted_y = predict(classifier_model, classification_dataset, args.batch_size, device)
        rows = classification_metrics(classification_types, [("test", true_y, predicted_y)])
        write_metrics_file(rows, output_path + "_metrics.csv")
        return

    n_train = math.floor(args.train_fraction * len(bgc_names))
    train_set, val_set = random_split(classification_dataset, [n_train, len(bgc_names) - n_train])
    print(f"train len {len(train_set)}, val len {len(val_set)}")

    # using pretrained model
    classifier_model = BGCMultiLabelClassifier(mlm.bgc_mlm, args.d_model, y_vals.shape[1], freeze=freeze)

    num_workers = default_num_workers() if args.num_workers is None else args.num_workers
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              pin_memory=torch.cuda.is_available(), num_workers=num_workers)
    # Original validated with a fixed batch size of 64
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=num_workers)

    pl_module = BGCMultiLabelLightningModule(classifier_model, pos_weights, d_model=args.d_model, warmup_steps=1000)
    loss_history = LossHistoryCallback(write_fn=write_loss_file, write_epochs=(10, 20), log_freq=args.log_freq)
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        enable_checkpointing=True,
        default_root_dir=os.getcwd(),
        callbacks=[loss_history],
        plugins=single_process_plugins(),  # ignore Slurm --ntasks (single process)
        enable_progress_bar=False  # LossHistoryCallback prints every log_freq batches instead
    )
    print(f"DataLoader workers: {num_workers}")
    print("Starting Training with PyTorch Lightning...")
    trainer.fit(pl_module, train_loader, val_loader)
    write_loss_file(loss_history.train_loss_list, loss_history.val_loss_list)

    if args.write_metrics == 0:
        torch.save(classifier_model.state_dict(), output_path)
        print(f"Model saved to {output_path}")
        return

    # check metrics
    val_true, val_predictions = predict(classifier_model, val_set, args.batch_size, device)
    train_true, train_predictions = predict(classifier_model, train_set, args.batch_size, device)
    print(val_predictions.shape)
    rows = classification_metrics(classification_types, [("train", train_true, train_predictions),
                                                         ("val", val_true, val_predictions)])
    write_metrics_file(rows, output_path + "_metrics.csv")

    torch.save(classifier_model.state_dict(), output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    # The __main__ guard is required: DataLoader workers re-import this module on Windows
    main()
