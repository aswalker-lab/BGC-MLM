# -*- coding: utf-8 -*-
"""
Averaged (micro/macro/samples) classification metrics over all of a task's classes.

The canonical implementation used by both run_classification.py (where it reproduces
classificationTaskTestOverallMetrics.py) and run_multitask.py, so the two scripts report
the same numbers for the same predictions.
"""

import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score, average_precision_score, f1_score,
    jaccard_score, hamming_loss
)


OVERALL_COLUMNS = ["f1_micro", "prec_micro", "recall_micro", "f1_macro", "prec_macro", "recall_macro",
                   "f1_samples", "prec_samples", "recall_samples", "jaccard_micro", "jaccard_macro",
                   "jaccard_sample", "hloss", "ap_micro", "ap_macro", "auroc_micro", "auroc_macro"]


def fmt_metric(value):
    """ Metric value for a summary line; None (metric not defined) is left empty. """
    return "" if value is None else str(value)


def overall_metrics(true_y, predicted_y, predicted_labels=None, print_values=True, print_prefix=""):
    """
    Multilabel metrics over all classes, as classificationTaskTestOverallMetrics.py.
    true_y: 0/1 array (n_bgcs, n_classes); predicted_y: probabilities, same shape.

    predicted_labels: the 0/1 predictions to score, (n_bgcs, n_classes). The default,
    predicted_y > 0.5, is what run_classification.py uses, each label called on its own.
    A multiclass task passes the one-hot of its argmax instead, so that every BGC gets
    exactly one predicted class (a 0.5 threshold could give a BGC none or several).
    The probabilities are always used for ap_* and auroc_*, which are threshold-free.
    """
    true_y = np.asarray(true_y).astype(int)
    predicted_y = np.asarray(predicted_y)
    predicted_y_class = (predicted_y > 0.5) if predicted_labels is None else np.asarray(predicted_labels)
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
        print(f"{print_prefix}WARNING: no class has both positive and negative BGCs; "
              "AUROC not defined, left empty")
        m["auroc_micro"] = m["auroc_macro"] = None
    if print_values:
        for k in OVERALL_COLUMNS:
            print(print_prefix + k + ": " + fmt_metric(m[k]))
    return m


def one_hot(class_indices, n_classes):
    """ (n_bgcs,) class indices -> (n_bgcs, n_classes) 0/1 matrix. """
    class_indices = np.asarray(class_indices).astype(int)
    encoded = np.zeros((len(class_indices), n_classes), dtype=int)
    if len(class_indices):
        encoded[np.arange(len(class_indices)), class_indices] = 1
    return encoded
