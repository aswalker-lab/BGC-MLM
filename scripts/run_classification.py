# -*- coding: utf-8 -*-
"""
run_classification.py

Multilabel classification fine-tuning of a pretrained BGC-MLM model.
Reproduces classificationTask.py from the original repo (main branch), updated for:
  - the SQLite database from bgc_reprocessing.py and its tokenization
    (BGCs encoded exactly as for pretraining: src.data.loading)
  - the token list written by run_pretraining.py
  - PyTorch Lightning (same optimizer and loss; Version 3 learning-rate schedule:
    --lr is the peak, linear warmup over --warmup_fraction of the steps, then cosine decay)

Usage (from the repository root):
    python scripts/run_classification.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> \
        <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <CLASSIFICATION_LABELS_FILE> \
        [--seed 0] [--model_output classification] [--freeze 1] [--epochs 50] [--use_pos_weights 1] \
        [--write_metrics 1] [--train_fraction 0.9] [--bgc_list FILE] [--token_list_file FILE] \
        [--num_workers N] [--log_freq 100] [--lr LR] [--warmup_fraction 0.06] [--evaluate_only [--eval_minimal_output 1]] \
        [--from_scratch --freeze 0]

CLASSIFICATION_LABELS_FILE: CSV, header "bgc_id,<class1>,<class2>,..." then one row of
0/1 labels per BGC. bgc_id is matched to database rows by locus/region (see
src.data.loading.bgc_name_candidates), e.g. MIBiG IDs such as BGC0000002.

Outputs:
    <PRETRAINED_MODEL>_<model_output>                 classifier state_dict (as the original)
    classification_loss_file.txt                      epoch,train_loss,val_loss (as the original)
    <PRETRAINED_MODEL>_<model_output>_metrics.csv     per-class metrics (new; the original only printed them)
Outputs (--evaluate_only, PRETRAINED_MODEL = trained classifier), created if missing, otherwise appended to:
    <DATABASE>_<LABELS_FILE>_classification.txt          one line per class (as classificationTaskTest.py):
                                                         model_name,accuracy,balanced_accuracy,precision,recall,ROC_AUC,PRC_AUC
    <DATABASE>_<LABELS_FILE>_classification_overall.txt  one line per run (as classificationTaskTestOverallMetrics.py)
    With --eval_minimal_output 0 also <PRETRAINED_MODEL>_<DATABASE>_metrics.csv (default 1: not written).
"""
import os
import sys
import csv
import math

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, f1_score, jaccard_score, hamming_loss
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import arg_parse
from src.data.loading import parse_classification_file, load_labeled_token_id_matrix
from src.data.wrappers import BGCClassificationTokenIdDataset, batch_padding_collate
from src.models.architecture import BGCMultiLabelClassifier, check_layernorm_keys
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
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=batch_padding_collate):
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
                # None (left empty in output files) when the split has only positives
                "roc_auc": roc_auc_score(true_y, predicted_y) if 0 < sum(true_y) < len(true_y) else None,
                "prc_auc": average_precision_score(true_y, predicted_y),
            }
            print(split + " accuracy: " + str(row["accuracy"]))
            print(split + " balanced accuracy: " + str(row["balanced_accuracy"]))
            print(split + " precision: " + str(row["precision"]))
            print(split + " recall: " + str(row["recall"]))
            if row["roc_auc"] is None:
                print(split + " ROC AUC: not defined (only one class present in y_true); left empty")
            else:
                print(split + " ROC AUC: " + str(row["roc_auc"]))
            rows.append(row)
    return rows


def write_metrics_file(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "split", "n", "n_positive", "accuracy",
                                               "balanced_accuracy", "precision", "recall", "roc_auc", "prc_auc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metrics written to {path}")


def _summary_prefix(data_set, classification_file):
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    return stem(data_set) + "_" + stem(classification_file)


def _fmt(value):
    """ Metric value for a summary line; None (metric not defined) is left empty. """
    return "" if value is None else str(value)


def _append_line(path, header, line):
    """ Creates path with header if missing, then appends line. """
    new_file = not os.path.isfile(path)
    with open(path, "a") as outfile:
        if new_file:
            outfile.write(header + "\n")
        outfile.write(line + "\n")


def append_class_summary(rows, model_name, data_set, classification_file):
    """ Summary file of classificationTaskTest.py: one line per class, appended across runs. """
    path = _summary_prefix(data_set, classification_file) + "_classification.txt"
    for row in rows:
        _append_line(path, "model_name,accuracy,balanced_accuracy,precision,recall,ROC_AUC,PRC_AUC",
                     ",".join([os.path.basename(model_name) + "_" + str(row["class"])]
                              + [_fmt(row[k]) for k in ("accuracy", "balanced_accuracy", "precision",
                                                       "recall", "roc_auc", "prc_auc")]))
    print(f"Per-class summary appended to {path}")


OVERALL_COLUMNS = ["f1_micro", "prec_micro", "recall_micro", "f1_macro", "prec_macro", "recall_macro",
                   "f1_samples", "prec_samples", "recall_samples", "jaccard_micro", "jaccard_macro",
                   "jaccard_sample", "hloss", "ap_micro", "ap_macro", "auroc_micro", "auroc_macro"]


def overall_metrics(true_y, predicted_y):
    """
    Multilabel metrics over all classes, as classificationTaskTestOverallMetrics.py.
    true_y: 0/1 array (n_bgcs, n_classes); predicted_y: probabilities, same shape.
    """
    true_y = np.asarray(true_y).astype(int)
    predicted_y_class = predicted_y > 0.5
    m = {
        "f1_micro": f1_score(true_y, predicted_y_class, average="micro"),
        "prec_micro": precision_score(true_y, predicted_y_class, average="micro"),
        "recall_micro": recall_score(true_y, predicted_y_class, average="micro"),
        "f1_macro": f1_score(true_y, predicted_y_class, average="macro"),
        "prec_macro": precision_score(true_y, predicted_y_class, average="macro"),
        "recall_macro": recall_score(true_y, predicted_y_class, average="macro"),
        "f1_samples": f1_score(true_y, predicted_y_class, average="samples"),
        "prec_samples": precision_score(true_y, predicted_y_class, average="samples", zero_division=0),
        "recall_samples": recall_score(true_y, predicted_y_class, average="samples", zero_division=0),
        "jaccard_micro": jaccard_score(true_y, predicted_y_class, average="micro"),
        "jaccard_macro": jaccard_score(true_y, predicted_y_class, average="macro"),
        "jaccard_sample": jaccard_score(true_y, predicted_y_class, average="samples"),
        "hloss": hamming_loss(true_y, predicted_y_class),
        # From the probabilities (the original used the 0/1 predictions, so these values
        # differ from classificationTaskTestOverallMetrics.py results)
        "ap_micro": average_precision_score(true_y, predicted_y, average="micro"),
        "ap_macro": average_precision_score(true_y, predicted_y, average="macro"),
    }
    # AUROC only over classes with both positive and negative BGCs, as the original
    valid = [j for j in range(true_y.shape[1]) if np.any(true_y[:, j] == 1) and np.any(true_y[:, j] == 0)]
    if valid:
        m["auroc_micro"] = roc_auc_score(true_y[:, valid], predicted_y[:, valid], average="micro")
        m["auroc_macro"] = roc_auc_score(true_y[:, valid], predicted_y[:, valid], average="macro")
    else:  # the original raised ValueError here
        print("WARNING: no class has both positive and negative BGCs; AUROC not defined, left empty")
        m["auroc_micro"] = m["auroc_macro"] = None
    for k in OVERALL_COLUMNS:
        print(k + ": " + _fmt(m[k]))
    return m


def append_overall_summary(metrics, model_name, data_set, classification_file):
    """ Summary file of classificationTaskTestOverallMetrics.py: one line per run, appended across runs. """
    path = _summary_prefix(data_set, classification_file) + "_classification_overall.txt"
    _append_line(path, "model_name," + ",".join(OVERALL_COLUMNS),
                 ",".join([os.path.basename(model_name)] + [_fmt(metrics[k]) for k in OVERALL_COLUMNS]))
    print(f"Overall summary appended to {path}")


def main(argv=None):
    args = arg_parse.parse_args("run_classification", argv)
    arg_parse.check_from_scratch_freeze(args)
    # --seed for Python's random, NumPy, torch (CPU and CUDA) and DataLoader workers
    pl.seed_everything(args.seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("cuda available")
    print(torch.cuda.is_available())
    model_output = args.model_output or "classification"
    db_name = os.path.splitext(os.path.basename(args.data_set))[0]
    # evaluate only: named after the database too, so evaluations on different test sets do not overwrite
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
        print(f"Evaluate only: classifier weights will be loaded from {args.model_name}")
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
        state_dict = torch.load(args.model_name, weights_only=True, map_location=device)
        check_layernorm_keys(state_dict, args.model_name)
        classifier_model.load_state_dict(state_dict)
        true_y, predicted_y = predict(classifier_model, classification_dataset, args.batch_size, device)
        rows = classification_metrics(classification_types, [("test", true_y, predicted_y)])
        append_class_summary(rows, args.model_name, args.data_set, args.classification_file)
        append_overall_summary(overall_metrics(true_y, predicted_y), args.model_name,
                               args.data_set, args.classification_file)
        if not args.eval_minimal_output:
            write_metrics_file(rows, output_path + "_metrics.csv")
        return

    n_train = math.floor(args.train_fraction * len(bgc_names))
    train_set, val_set = random_split(classification_dataset, [n_train, len(bgc_names) - n_train])
    print(f"train len {len(train_set)}, val len {len(val_set)}")

    # using pretrained model
    classifier_model = BGCMultiLabelClassifier(mlm.bgc_mlm, args.d_model, y_vals.shape[1], freeze=freeze)

    num_workers = default_num_workers() if args.num_workers is None else args.num_workers
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              pin_memory=torch.cuda.is_available(), num_workers=num_workers,
                              collate_fn=batch_padding_collate)  # pad each batch to its longest BGC
    # Original validated with a fixed batch size of 64
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=num_workers,
                            collate_fn=batch_padding_collate)

    pl_module = BGCMultiLabelLightningModule(classifier_model, pos_weights, lr=arg_parse.finetune_lr(args),
        warmup_fraction=args.warmup_fraction)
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
    print(f"Peak learning rate: {arg_parse.finetune_lr(args):g}" + ("" if args.lr is not None else " (default for this --freeze/--from_scratch setting)"))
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
