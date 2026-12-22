# -*- coding: utf-8 -*-
"""
run_multitask.py

Multitask fine-tuning of a pretrained BGC-MLM model: several classification and
regression tasks at once, on one shared encoder. Combines run_classification.py and
run_regression.py, and allows missing labels - a BGC does not need a label for every
task, and a task's loss is computed only on the BGCs that have one.

Architecture (--shared_hidden_layers S, --head_hidden_layers H, both default 1):

    encoder (BGC_MLM) -> masked mean over non-PAD positions
        -> S shared hidden layers (Linear(d_model, d_model) + ReLU)   [S = 0: none]
        -> one head per task: H hidden layers, then that task's output layer

    S = 1, H = 1 (the default) gives one shared hidden layer, then one hidden layer and
    an output layer per task. S = 0 removes the shared part, so each head sits directly
    on the pooled encoder output (fully separate heads). H = 0 makes each head a single
    linear layer on the shared representation (maximum sharing). Correlated tasks
    benefit from a larger S; tasks that interfere benefit from a larger H.

Usage (from the repository root):
    python scripts/run_multitask.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> \
        <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <TASK_FILE> \
        [--seed 0] [--model_output multitask] [--freeze 1] [--epochs 400] \
        [--shared_hidden_layers 1] [--head_hidden_layers 1] [--use_pos_weights 1] [--save_best 1] \
        [--write_metrics 1] [--train_fraction 0.9] [--reverse_prob 0.5] [--bgc_list FILE] \
        [--token_list_file FILE] [--num_workers N] [--log_freq 100] [--lr LR] [--warmup_fraction 0.06] \
        [--evaluate_only [--eval_minimal_output 1]] [--from_scratch --freeze 0]

--reverse_prob is data augmentation: with that probability a training BGC's token order is
reversed (a BGC read in either direction makes the same product, and every task's labels
are per BGC). Only the span between CLS and SEP is reversed, so CLS/SEP/PAD stay in place;
the structural tokens <gene>/<short-gap>/<long-gap> describe symmetric relations between
neighbouring domains and need no rewriting. The validation split and every evaluation pass
use the stored order. Pass 0 to disable it.

TASK_FILE: CSV with a header, one row per task:
    label_file,task_type[,task_name,weight,use_pos_weights,head_lr_scale,eval_metrics]
    label_file  path to that task's label CSV (relative paths are also looked for next
                to the task file)
    task_type   regression, multilabel or multiclass
    task_name   name in the logs, metrics and outputs (default: the label file's name)
    weight      weight of the task's loss in the total loss (default 1.0)
    use_pos_weights  1 or 0: whether this classification task weights its classes by how
                rare they are, as --use_pos_weights does in run_classification.py. Blank,
                or the column left out, follows --use_pos_weights, so the command line
                sets the default and the column overrides it for one task. Ignored (with
                a warning) on a regression task.
    head_lr_scale  multiplier on the learning rate of this task's head only (default
                1.0). Below 1 that head learns more slowly and so reaches its best
                validation loss later: use it on a task that starts overfitting well
                before the others, to even out when the tasks peak. The shared trunk and
                the encoder are not affected, so the other tasks keep their own speed.
    eval_metrics  how --evaluate_only reports a classification task: per_class (default,
                one row per label or class), averaged (micro- and macro-averaged over the
                task's classes, the same metrics run_classification.py writes for a whole
                label set) or both. Ignored with a warning on a regression task. It does
                not change the metrics written at the end of a training run, which stay
                per-class.

Each label file is a CSV with the header "bgc_id,<output1>,<output2>,..." as the
single-task scripts, matched to database rows by locus/region (see
src.data.loading.bgc_name_candidates):
    regression  float values, one column per target
    multilabel  0/1, one column per label
    multiclass  one column holding each BGC's class, or one-hot columns
Missing labels: leave the field empty or write NA (see src.data.loading.MISSING_VALUES),
or leave the BGC out of that task's file entirely. A BGC is used if any task has a label
for it.

Loss: per task, the mean over the labeled elements of the batch (MSE on standardized
targets for regression, BCEWithLogits for multilabel, cross entropy for multiclass),
combined as a weighted sum over the tasks present in the batch. Classification tasks
weight their classes by how rare they are unless that is switched off, counted over the
labeled BGCs of the training split.

Outputs:
    <PRETRAINED_MODEL>_<model_output>                 multitask model state_dict
    multitask_loss_file.txt                           header row, then per epoch:
                                                      epoch,train_loss,val_loss,
                                                      train_loss_<task>...,val_loss_<task>...
    <PRETRAINED_MODEL>_<model_output>_metrics.csv     per-task, per-output metrics
Outputs (--evaluate_only, PRETRAINED_MODEL = a trained multitask model):
    <DATABASE>_<TASK_FILE>_multitask.txt              one line per task output, appended
                                                      across models. A task with
                                                      eval_metrics averaged/both also has
                                                      rows with output "averaged", one
                                                      per averaged metric.
    With --eval_minimal_output 0 also <PRETRAINED_MODEL>_<DATABASE>_metrics.csv and
    <PRETRAINED_MODEL>_<DATABASE>_predictions.csv.
"""
import os
import sys
import csv
import math

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, f1_score, mean_squared_error, mean_absolute_error
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import arg_parse
from src.data.loading import (
    parse_multitask_spec, load_multitask_labels, multitask_arrays, load_labeled_token_id_matrix)
from src.utils.classification_metrics import OVERALL_COLUMNS, overall_metrics, one_hot
from src.data.wrappers import (BGCMultiTaskTokenIdDataset, batch_padding_collate,
                               augmented_random_split)
from src.models.architecture import BGCMultiTask, check_layernorm_keys
from src.models.wrappers import create_mlm_model
from src.training.trainer import (
    BGCMultiTaskLightningModule, multitask_predictions, LossHistoryCallback, BestEpochCallback,
    default_num_workers, single_process_plugins)


def load_token_list(path):
    with open(path) as token_list_file:
        return [line.replace("\n", "") for line in token_list_file]


def write_loss_file(train_loss_list, val_loss_list, task_names=(), task_loss_history=None,
                    path="multitask_loss_file.txt"):
    """
    One row per epoch: epoch,train_loss,val_loss as the single-task scripts, then the
    unweighted loss of each task, first on the training split (train_loss_<task>, in
    task-file order) and then on the validation split (val_loss_<task>). A header row
    names the columns. A task with no labeled batch in an epoch has an empty field.
    task_loss_history: BGCMultiTaskLightningModule.task_loss_history.
    """
    history = task_loss_history or {"train": [], "val": []}
    fmt = lambda value: "" if value is None else str(value)
    with open(path, 'w') as loss_outfile:
        loss_outfile.write(",".join(["epoch", "train_loss", "val_loss"]
                                    + [f"train_loss_{name}" for name in task_names]
                                    + [f"val_loss_{name}" for name in task_names]) + "\n")
        for i in range(0, len(train_loss_list)):
            row = [str(i), str(train_loss_list[i]), str(val_loss_list[i])]
            for stage in ("train", "val"):
                per_task = history[stage][i] if i < len(history[stage]) else [None] * len(task_names)
                row += [fmt(value) for value in per_task]
            loss_outfile.write(",".join(row) + "\n")


class PeriodicLossFileCallback(pl.Callback):
    """
    Writes the loss file after the epochs in write_epochs (and write_loss_file is called
    again at the end of training). It writes in on_train_epoch_end, which Lightning calls
    after validation and after BGCMultiTaskLightningModule.on_validation_epoch_end, so the
    per-task losses of that epoch are already recorded. LossHistoryCallback's own write_fn
    runs before that hook, which would leave the last row's per-task fields empty.
    """
    def __init__(self, loss_history, task_names, write_epochs=(10, 20)):
        super().__init__()
        self.loss_history = loss_history
        self.task_names = task_names
        self.write_epochs = set(write_epochs)

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch in self.write_epochs:
            write_loss_file(self.loss_history.train_loss_list, self.loss_history.val_loss_list,
                            self.task_names, pl_module.task_loss_history)


@torch.no_grad()
def predict(model, dataset, task_specs, batch_size, device):
    """
    Predictions, targets and masks for every task, in dataset order.
    Returns a list with one dict per task: predicted, target, mask (numpy arrays).
        regression  predicted in original units
        multilabel  sigmoid probabilities
        multiclass  softmax probabilities, target = class index, mask = (n_bgcs,)
    """
    model.eval()
    model.to(device)
    collected = [{"predicted": [], "target": [], "mask": []} for _ in task_specs]
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=batch_padding_collate):
        predictions = multitask_predictions(model, batch["bert_input"].to(device), task_specs)
        for k in range(len(task_specs)):
            collected[k]["predicted"].append(predictions[k].cpu())
            collected[k]["target"].append(batch[f"task{k}_target"])
            collected[k]["mask"].append(batch[f"task{k}_mask"])
    return [{key: torch.cat(values).numpy() for key, values in task.items()} for task in collected]


def _row(task, output, split, n, metric, value):
    return {"task": task["task_name"], "task_type": task["task_type"], "output": output,
            "split": split, "n": n, "metric": metric, "value": value}


def regression_metrics(task, output_names, split, predicted, target, mask):
    """ MSE, MAE and Pearson correlation per target, over the labeled BGCs only. """
    rows = []
    for i, output in enumerate(output_names):
        labeled = mask[:, i] > 0
        true_y, predicted_y = target[labeled, i], predicted[labeled, i]
        n = int(labeled.sum())
        print(f"  {task['task_name']}/{output} ({split}): n={n}")
        if n == 0:
            print("    no labeled BGCs in this split")
            continue
        mse = mean_squared_error(true_y, predicted_y)
        mae = mean_absolute_error(true_y, predicted_y)
        if n > 1 and np.ptp(true_y) > 0 and np.ptp(predicted_y) > 0:
            corr = pearsonr(true_y, predicted_y)
            r, p = float(corr.statistic), float(corr.pvalue)
        else:  # undefined for constant values or a single BGC
            r, p = float("nan"), float("nan")
        print(f"    MSE {mse:.6g}, MAE {mae:.6g}, Pearson r={r:.4g} (p={p:.4g})")
        rows += [_row(task, output, split, n, "mse", mse), _row(task, output, split, n, "mae", mae),
                 _row(task, output, split, n, "pearson_r", r), _row(task, output, split, n, "pearson_p", p)]
    return rows


def multilabel_metrics(task, output_names, split, predicted, target, mask):
    """
    Per label, over the labeled BGCs only: accuracy, balanced accuracy, precision,
    recall (threshold 0.5), ROC AUC and PRC AUC. A label with fewer than 2 positives or
    no negatives in the split is skipped, as the single-task scripts.
    """
    rows = []
    for i, output in enumerate(output_names):
        labeled = mask[:, i] > 0
        true_y = target[labeled, i].astype(int)
        predicted_y = predicted[labeled, i]
        n = int(labeled.sum())
        print(f"  {task['task_name']}/{output} ({split}): n={n}, positives={int(true_y.sum()) if n else 0}")
        if n == 0 or true_y.sum() < 2 or true_y.sum() == n:
            print("    not enough of class")
            continue
        predicted_labels = (predicted_y > 0.5).astype(int)
        values = {
            "accuracy": accuracy_score(true_y, predicted_labels),
            "balanced_accuracy": balanced_accuracy_score(true_y, predicted_labels),
            "precision": precision_score(true_y, predicted_labels, zero_division=0),
            "recall": recall_score(true_y, predicted_labels, zero_division=0),
            "roc_auc": roc_auc_score(true_y, predicted_y),
            "prc_auc": average_precision_score(true_y, predicted_y),
        }
        print("    " + ", ".join(f"{k} {v:.4g}" for k, v in values.items()))
        rows += [_row(task, output, split, n, metric, value) for metric, value in values.items()]
    return rows


def multiclass_metrics(task, output_names, split, predicted, target, mask):
    """ Accuracy, balanced accuracy and macro F1 over the labeled BGCs, then per-class recall. """
    labeled = mask > 0
    true_y = target[labeled].astype(int)
    predicted_y = predicted[labeled].argmax(axis=1)
    n = int(labeled.sum())
    print(f"  {task['task_name']} ({split}): n={n}, {len(output_names)} classes")
    if n == 0:
        print("    no labeled BGCs in this split")
        return []
    values = {
        "accuracy": accuracy_score(true_y, predicted_y),
        "balanced_accuracy": balanced_accuracy_score(true_y, predicted_y),
        "macro_f1": f1_score(true_y, predicted_y, average="macro", zero_division=0),
    }
    print("    " + ", ".join(f"{k} {v:.4g}" for k, v in values.items()))
    rows = [_row(task, "all_classes", split, n, metric, value) for metric, value in values.items()]
    per_class = recall_score(true_y, predicted_y, average=None, zero_division=0,
                             labels=list(range(len(output_names))))
    for i, output in enumerate(output_names):
        support = int((true_y == i).sum())
        rows.append(_row(task, output, split, support, "recall", per_class[i]))
    return rows


def averaged_metrics(task, output_names, split, predicted, target, mask):
    """
    Micro- and macro-averaged metrics over all of a classification task's classes: the
    set run_classification.py writes for a whole label set (src/utils/classification_
    metrics.OVERALL_COLUMNS), so the two scripts report the same numbers. Written as rows
    with output "averaged", beside the per-class rows the other functions produce.

    Missing labels: these averages are computed over a complete true/predicted matrix,
    which the per-label masks of a multilabel task do not give. Only the BGCs labeled for
    EVERY label of the task are used, and how many were dropped is printed; a multiclass
    task has one label per BGC, so every labeled BGC is used.

    multilabel: each label is called positive at probability > 0.5, as run_classification.
    multiclass: each BGC's predicted class is its argmax, so exactly one class is
        predicted per BGC (a 0.5 threshold could give a BGC none or several). The
        micro-averaged precision, recall and F1 of a single-label problem all equal the
        accuracy, and jaccard_sample/hloss follow from it; they are kept so the column
        set matches run_classification.py.
    """
    if task["task_type"] == "multiclass":
        labeled = mask > 0
        n = int(labeled.sum())
        print(f"  {task['task_name']} ({split}) averaged over {len(output_names)} classes: n={n}")
        if n == 0:
            print("    no labeled BGCs in this split")
            return []
        true_y = one_hot(target[labeled].astype(int), len(output_names))
        probabilities = predicted[labeled]
        predicted_labels = one_hot(probabilities.argmax(axis=1), len(output_names))
    else:  # multilabel
        complete = (mask > 0).all(axis=1)
        n = int(complete.sum())
        dropped = int(len(complete) - n)
        print(f"  {task['task_name']} ({split}) averaged over {len(output_names)} labels: n={n}")
        if dropped:
            print(f"    {dropped} BGCs left out: averaged metrics need a BGC labeled for every label")
        if n == 0:
            print("    no BGC in this split has a label for every label of the task")
            return []
        true_y = target[complete].astype(int)
        probabilities = predicted[complete]
        predicted_labels = None  # overall_metrics thresholds at 0.5, as run_classification.py
    values = overall_metrics(true_y, probabilities, predicted_labels=predicted_labels,
                             print_values=True, print_prefix="    ")
    return [_row(task, "averaged", split, n, metric, values[metric]) for metric in OVERALL_COLUMNS]


METRIC_FUNCTIONS = {"regression": regression_metrics, "multilabel": multilabel_metrics,
                    "multiclass": multiclass_metrics}


def task_metrics(tasks, task_labels, splits, use_eval_metrics=False):
    """
    splits: list of (split name, per-task dicts from predict()).
    use_eval_metrics: follow each task's eval_metrics column (per_class, averaged or
    both). Only --evaluate_only passes True; the metrics written at the end of a training
    run stay per-class whatever the column says.
    """
    rows = []
    for split, per_task in splits:
        print(f"--- {split} metrics")
        for task, labels, predicted in zip(tasks, task_labels, per_task):
            mode = task["eval_metrics"] if use_eval_metrics else "per_class"
            if task["task_type"] == "regression":
                mode = "per_class"  # nothing to average over
            if mode in ("per_class", "both"):
                rows += METRIC_FUNCTIONS[task["task_type"]](
                    task, labels["output_names"], split, predicted["predicted"], predicted["target"],
                    predicted["mask"])
            if mode in ("averaged", "both"):
                rows += averaged_metrics(
                    task, labels["output_names"], split, predicted["predicted"], predicted["target"],
                    predicted["mask"])
    return rows


def write_metrics_file(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "task_type", "output", "split", "n", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metrics written to {path}")


def write_predictions_file(tasks, task_labels, bgc_names, splits, path):
    """ One row per BGC and task output; an unlabeled output is written as an empty true value. """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bgc_id", "split", "task", "task_type", "output", "true_value", "predicted_value"])
        for split, indices, per_task in splits:
            for task, labels, predicted in zip(tasks, task_labels, per_task):
                for position, index in enumerate(indices):
                    if task["task_type"] == "multiclass":
                        has_label = predicted["mask"][position] > 0
                        true_value = labels["output_names"][int(predicted["target"][position])] if has_label else ""
                        best = int(predicted["predicted"][position].argmax())
                        writer.writerow([bgc_names[index], split, task["task_name"], task["task_type"],
                                         "predicted_class", true_value, labels["output_names"][best]])
                        continue
                    for i, output in enumerate(labels["output_names"]):
                        has_label = predicted["mask"][position, i] > 0
                        writer.writerow([bgc_names[index], split, task["task_name"], task["task_type"], output,
                                         predicted["target"][position, i] if has_label else "",
                                         predicted["predicted"][position, i]])
    print(f"Predictions written to {path}")


def append_test_summary(rows, model_name, data_set, task_file):
    """ One line per task output, appended across models (as the single-task test scripts). """
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    path = stem(data_set) + "_" + stem(task_file) + "_multitask.txt"
    new_file = not os.path.isfile(path)
    with open(path, "a") as outfile:
        if new_file:
            outfile.write("model_name,task,task_type,output,split,n,metric,value\n")
        for row in rows:
            outfile.write(",".join([os.path.basename(model_name), str(row["task"]), str(row["task_type"]),
                                    str(row["output"]), str(row["split"]), str(row["n"]), str(row["metric"]),
                                    str(row["value"])]) + "\n")
    print(f"Summary appended to {path}")


def use_pos_weights_for(task, cli_default):
    """
    Whether a task weights its classes by how rare they are: the use_pos_weights column
    of the task file when it sets one, otherwise the --use_pos_weights command-line flag.
    """
    return bool(cli_default) if task["use_pos_weights"] is None else task["use_pos_weights"]


def class_weights(task, output_names, targets, mask, use_weights):
    """
    Class weights of a classification task, counted over the labeled BGCs of the training
    split only (missing labels count as neither positive nor negative), or None for a
    regression task.

    multilabel: negatives / positives per label, used as BCEWithLogits pos_weight, so a
        rare label counts more. A label with no positives gets the count of negatives,
        as run_classification.py.
    multiclass: (labeled BGCs - BGCs of this class) / BGCs of this class per class, the
        same ratio, used as the cross-entropy class weights. A class with no BGCs gets
        the count of labeled BGCs.
    use_weights False gives every class weight 1, which is what --use_pos_weights 0 does
    in run_classification.py (a weight of 1 everywhere is the unweighted loss).
    """
    if task["task_type"] == "regression":
        return None
    n_outputs = len(output_names)
    if not use_weights:
        print(f"  {task['task_name']}: class weighting off (every weight 1)")
        return torch.ones(n_outputs, dtype=torch.float)

    weights = []
    if task["task_type"] == "multilabel":
        for i in range(n_outputs):
            labeled = mask[:, i] > 0
            positives = float(targets[labeled, i].sum())
            negatives = float(labeled.sum()) - positives
            weights.append(negatives / positives if positives > 0 else negatives)
    else:  # multiclass
        labeled = mask > 0
        n_labeled = float(labeled.sum())
        for i in range(n_outputs):
            in_class = float((targets[labeled] == i).sum())
            weights.append((n_labeled - in_class) / in_class if in_class > 0 else n_labeled)
    print(f"  {task['task_name']} class weights: "
          + ", ".join(f"{name} {weight:.3g}" for name, weight in zip(output_names, weights)))
    return torch.as_tensor(weights, dtype=torch.float)


def describe_tasks(tasks, task_labels, task_arrays, bgc_names, use_pos_weights=1):
    """ Prints how many BGCs have a label for each task, and whether it weights its classes. """
    print(f"{len(tasks)} tasks over {len(bgc_names)} BGCs:")
    for task, labels, (targets, mask, _) in zip(tasks, task_labels, task_arrays):
        labeled = int((mask.max(axis=1) > 0).sum()) if mask.ndim == 2 else int((mask > 0).sum())
        missing = len(bgc_names) - labeled
        weighting = ""
        if task["task_type"] != "regression":
            source = "task file" if task["use_pos_weights"] is not None else "--use_pos_weights"
            weighting = (f", class weighting {'on' if use_pos_weights_for(task, use_pos_weights) else 'off'} "
                         f"({source})")
        head_lr = "" if task["head_lr_scale"] == 1.0 else f", head lr scale {task['head_lr_scale']:g}"
        if task["task_type"] != "regression" and task["eval_metrics"] != "per_class":
            weighting += f", --evaluate_only metrics: {task['eval_metrics']}"
        print(f"  {task['task_name']}: {task['task_type']}, {len(labels['output_names'])} outputs, "
              f"{labeled} BGCs labeled, {missing} missing, loss weight {task['weight']:g}"
              f"{head_lr}{weighting}")


def main(argv=None):
    args = arg_parse.parse_args("run_multitask", argv)
    arg_parse.check_from_scratch_freeze(args)
    # --seed for Python's random, NumPy, torch (CPU and CUDA) and DataLoader workers
    pl.seed_everything(args.seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("cuda available")
    print(torch.cuda.is_available())
    model_output = args.model_output or "multitask"
    db_name = os.path.splitext(os.path.basename(args.data_set))[0]
    # evaluate only: named after the database too, so evaluations on different test sets do not overwrite
    output_path = args.model_name + ("_" + db_name if args.evaluate_only else "_" + model_output)

    # ---- token list written by run_pretraining.py (same vocabulary as the pretrained model)
    token_list_file = args.token_list_file or (
        "token_list_" + str(args.unknown_threshold) + "_" + str(args.max_bgc_length) + ".txt")
    token_list = load_token_list(token_list_file)
    print(f"Loaded {len(token_list)} tokens from {token_list_file}")

    # ---- tasks and their labels
    tasks = parse_multitask_spec(args.task_file)
    allowed_names = None
    if args.bgc_list:
        with open(args.bgc_list) as f:
            allowed_names = {line.strip() for line in f if line.strip()}
    task_labels, all_labeled_names = load_multitask_labels(tasks, allowed_names)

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
        print(f"Evaluate only: multitask weights will be loaded from {args.model_name}")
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

    # ---- BGCs from the database that have a label for at least one task
    padded_bgcs, bgc_names, stats = load_labeled_token_id_matrix(
        args.data_set, token_list, args.max_bgc_length, all_labeled_names, allowed_names)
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

    # ---- targets and masks per task, in the row order of padded_bgcs
    task_arrays = [multitask_arrays(task, labels, bgc_names) for task, labels in zip(tasks, task_labels)]
    describe_tasks(tasks, task_labels, task_arrays, bgc_names, args.use_pos_weights)
    for task, (targets, mask, _) in zip(tasks, task_arrays):
        if float(mask.sum()) == 0:
            raise ValueError(f"Task {task['task_name']!r} has no labels for any of the matched BGCs; "
                             "remove it from the task file or check its bgc_id values.")

    task_specs = [{"name": task["task_name"], "type": task["task_type"],
                   "n_outputs": len(labels["output_names"]), "weight": task["weight"],
                   "head_lr_scale": task["head_lr_scale"]}
                  for task, labels in zip(tasks, task_labels)]
    # Two views of the same rows: the training split reverses a BGC's token order with
    # probability --reverse_prob, every evaluation uses the stored order
    dataset = BGCMultiTaskTokenIdDataset(
        padded_bgcs, token_list, [targets for targets, _, _ in task_arrays],
        [mask for _, mask, _ in task_arrays], seq_len=args.max_bgc_length)
    train_dataset = BGCMultiTaskTokenIdDataset(
        padded_bgcs, token_list, [targets for targets, _, _ in task_arrays],
        [mask for _, mask, _ in task_arrays], seq_len=args.max_bgc_length,
        reverse_prob=args.reverse_prob)

    # --from_scratch requires --freeze 0 (check_from_scratch_freeze)
    freeze = args.freeze != 0
    build_model = lambda: BGCMultiTask(
        mlm.bgc_mlm, args.d_model, task_specs, shared_hidden_layers=args.shared_hidden_layers,
        head_hidden_layers=args.head_hidden_layers, freeze=freeze)

    # ---- evaluate only: metrics for every labeled BGC with a trained multitask model
    if args.evaluate_only:
        model = build_model()
        state_dict = torch.load(args.model_name, weights_only=True, map_location=device)
        check_layernorm_keys(state_dict, args.model_name)
        model.load_state_dict(state_dict)
        predictions = predict(model, dataset, task_specs, args.batch_size, device)
        # the eval_metrics column of the task file applies here only
        rows = task_metrics(tasks, task_labels, [("test", predictions)], use_eval_metrics=True)
        append_test_summary(rows, args.model_name, args.data_set, args.task_file)
        if not args.eval_minimal_output:
            write_metrics_file(rows, output_path + "_metrics.csv")
            write_predictions_file(tasks, task_labels, bgc_names,
                                   [("test", list(range(len(bgc_names))), predictions)],
                                   output_path + "_predictions.csv")
        return

    n_train = math.floor(args.train_fraction * len(bgc_names))
    # train_set is augmented; val_set and eval_train_set (the training BGCs, for the metrics
    # and predictions below) come from the unaugmented dataset. The split itself is as before
    # for a given --seed.
    train_set, val_set, eval_train_set = augmented_random_split(train_dataset, dataset, n_train)
    print(f"train len {len(train_set)}, val len {len(val_set)}")
    print(f"Reversed-BGC augmentation: p={args.reverse_prob} on the training split "
          "(validation and the metrics are never reversed)" if args.reverse_prob else
          "Reversed-BGC augmentation: off (--reverse_prob 0)")

    model = build_model()
    print(f"Head architecture: {args.shared_hidden_layers} shared hidden layer(s), then per task "
          f"{args.head_hidden_layers} hidden layer(s) and an output layer")

    # ---- regression target scaling and multilabel positive weights, from the TRAINING split only
    train_indices = list(train_set.indices)
    pos_weights = []
    for k, (task, (targets, mask, raw)) in enumerate(zip(tasks, task_arrays)):
        if task["task_type"] == "regression":
            model.set_target_scaling(k, raw[train_indices])
            means, stds = model.target_scaling(k)
            for output, mean, std in zip(task_labels[k]["output_names"], means.tolist(), stds.tolist()):
                print(f"  {task['task_name']}/{output} scaling: mean {mean:.6g}, std {std:.6g}")
        pos_weights.append(class_weights(task, task_labels[k]["output_names"], targets[train_indices],
                                         mask[train_indices], use_pos_weights_for(task, args.use_pos_weights)))

    num_workers = default_num_workers() if args.num_workers is None else args.num_workers
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              pin_memory=torch.cuda.is_available(), num_workers=num_workers,
                              collate_fn=batch_padding_collate)  # pad each batch to its longest BGC
    # Original validated with a fixed batch size of 64
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=num_workers,
                            collate_fn=batch_padding_collate)

    pl_module = BGCMultiTaskLightningModule(model, task_specs, pos_weights=pos_weights,
                                            lr=arg_parse.finetune_lr(args),
                                            warmup_fraction=args.warmup_fraction)
    # the loss file is written by PeriodicLossFileCallback, so it includes the per-task losses
    loss_history = LossHistoryCallback(write_fn=None, log_freq=args.log_freq)
    task_names = [spec["name"] for spec in task_specs]
    loss_file_writer = PeriodicLossFileCallback(loss_history, task_names, write_epochs=(10, 20))
    # after loss_history in the callbacks list: it reads that epoch's recorded validation loss
    best_epoch = BestEpochCallback(loss_history) if args.save_best else None
    callbacks = [loss_history, loss_file_writer] + ([best_epoch] if best_epoch else [])
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        enable_checkpointing=True,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        plugins=single_process_plugins(),  # ignore Slurm --ntasks (single process)
        enable_progress_bar=False  # LossHistoryCallback prints every log_freq batches instead
    )
    print(f"DataLoader workers: {num_workers}")
    print(f"Peak learning rate: {arg_parse.finetune_lr(args):g}"
          + ("" if args.lr is not None else " (default for this --freeze/--from_scratch setting)"))
    print("Starting Training with PyTorch Lightning..."
          + ("" if best_epoch else " (--save_best 0: the last epoch's weights are kept)"))
    trainer.fit(pl_module, train_loader, val_loader)
    write_loss_file(loss_history.train_loss_list, loss_history.val_loss_list, task_names,
                    pl_module.task_loss_history)
    # the saved model, and the metrics below, use the restored weights
    if best_epoch:
        best_epoch.restore(model)

    if args.write_metrics == 0:
        torch.save(model.state_dict(), output_path)
        print(f"Model saved to {output_path}")
        return

    # check metrics
    val_predictions = predict(model, val_set, task_specs, args.batch_size, device)
    train_predictions = predict(model, eval_train_set, task_specs, args.batch_size, device)
    rows = task_metrics(tasks, task_labels, [("train", train_predictions), ("val", val_predictions)])
    write_metrics_file(rows, output_path + "_metrics.csv")
    write_predictions_file(tasks, task_labels, bgc_names,
                           [("train", train_indices, train_predictions),
                            ("val", list(val_set.indices), val_predictions)],
                           output_path + "_predictions.csv")

    torch.save(model.state_dict(), output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    # The __main__ guard is required: DataLoader workers re-import this module on Windows
    main()
