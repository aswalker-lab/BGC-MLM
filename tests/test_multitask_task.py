# -*- coding: utf-8 -*-
"""
Tests for the multitask fine-tuning pipeline (scripts/run_multitask.py).

Covers the task spec and label parsing, the missing-label masks, the head
architecture (--shared_hidden_layers / --head_hidden_layers) and the masked loss.
"""

import os
import sys
import csv
import math
import pytest
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data.loading import (
    parse_multitask_spec, parse_multitask_label_file, load_multitask_labels, multitask_arrays)
from src.data.wrappers import BGCMultiTaskTokenIdDataset, batch_padding_collate
from src.models.architecture import BGC_MLM, BGCMultiTask
from src.training.trainer import BGCMultiTaskLightningModule, BestEpochCallback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from run_multitask import class_weights, use_pos_weights_for


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def label_files(tmp_path):
    """
    Three label files over the BGCs bgc_001..bgc_005, with missing labels:
      regression (2 targets): bgc_002 missing one target, bgc_005 absent
      multilabel (3 labels):  bgc_003 missing one label
      multiclass (3 classes): bgc_004 missing its class
    """
    def write(name, rows):
        path = tmp_path / name
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        return str(path)

    regression = write("reg.csv", [["bgc_id", "logP", "mass"],
                                   ["bgc_001", 1.5, 200], ["bgc_002", "", 300],
                                   ["bgc_003", 2.0, 400], ["bgc_004", 0.5, 500]])
    multilabel = write("ml.csv", [["bgc_id", "a", "b", "c"],
                                  ["bgc_001", 1, 0, 1], ["bgc_002", 0, 1, 0],
                                  ["bgc_003", 1, "NA", 1], ["bgc_004", 0, 0, 1],
                                  ["bgc_005", 1, 1, 0]])
    multiclass = write("mc.csv", [["bgc_id", "product"],
                                  ["bgc_001", "nrps"], ["bgc_002", "pks"], ["bgc_003", "terpene"],
                                  ["bgc_004", ""], ["bgc_005", "nrps"]])
    spec = write("tasks.csv", [["label_file", "task_type", "task_name", "weight", "use_pos_weights"],
                               [regression, "regression", "physchem", 2.0, ""],
                               [multilabel, "multilabel", "classes", 1.0, 1],
                               [multiclass, "multiclass", "product", 0.5, 0]])
    return {"spec": spec, "regression": regression, "multilabel": multilabel, "multiclass": multiclass}


@pytest.fixture
def multitask_setup(label_files, token_list, sample_bgc_tokens):
    """Tasks, merged labels, target/mask arrays and the dataset for 5 BGCs."""
    tasks = parse_multitask_spec(label_files["spec"])
    task_labels, _ = load_multitask_labels(tasks)
    bgc_names = ["bgc_001", "bgc_002", "bgc_003", "bgc_004", "bgc_005"]
    arrays = [multitask_arrays(task, labels, bgc_names) for task, labels in zip(tasks, task_labels)]
    data = np.array([[token_list.index(t) for t in seq] for seq in sample_bgc_tokens], dtype=np.int32)
    dataset = BGCMultiTaskTokenIdDataset(
        data, token_list, [targets for targets, _, _ in arrays], [mask for _, mask, _ in arrays], seq_len=12)
    task_specs = [{"name": task["task_name"], "type": task["task_type"],
                   "n_outputs": len(labels["output_names"]), "weight": task["weight"]}
                  for task, labels in zip(tasks, task_labels)]
    return {"tasks": tasks, "task_labels": task_labels, "arrays": arrays, "dataset": dataset,
            "task_specs": task_specs, "bgc_names": bgc_names, "token_list": token_list}


@pytest.fixture
def encoder(token_list):
    return BGC_MLM(vocab_size=len(token_list), seq_len=12, d_model=16, n_layers=1, heads=2, dropout=0.0)


# ---------------------------------------------------------------------------
# Task spec and label parsing
# ---------------------------------------------------------------------------

def test_spec_file_columns(label_files):
    tasks = parse_multitask_spec(label_files["spec"])
    assert [t["task_name"] for t in tasks] == ["physchem", "classes", "product"]
    assert [t["task_type"] for t in tasks] == ["regression", "multilabel", "multiclass"]
    assert [t["weight"] for t in tasks] == [2.0, 1.0, 0.5]


def test_use_pos_weights_column(label_files):
    tasks = parse_multitask_spec(label_files["spec"])
    assert tasks[0]["use_pos_weights"] is None   # blank on the regression task
    assert tasks[1]["use_pos_weights"] is True   # 1
    assert tasks[2]["use_pos_weights"] is False  # 0


def test_use_pos_weights_defaults_to_none_when_column_absent(tmp_path, label_files):
    spec = tmp_path / "nocolumn.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type"], [label_files["multilabel"], "multilabel"]])
    assert parse_multitask_spec(str(spec))[0]["use_pos_weights"] is None


@pytest.mark.parametrize("value,expected", [("1", True), ("0", False), ("true", True), ("FALSE", False),
                                            ("yes", True), ("no", False), ("", None)])
def test_use_pos_weights_accepted_values(tmp_path, label_files, value, expected):
    spec = tmp_path / f"v{value or 'blank'}.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "use_pos_weights"],
                                 [label_files["multilabel"], "multilabel", value]])
    assert parse_multitask_spec(str(spec))[0]["use_pos_weights"] is expected


def test_use_pos_weights_rejects_other_values(tmp_path, label_files):
    spec = tmp_path / "bad.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "use_pos_weights"],
                                 [label_files["multilabel"], "multilabel", "maybe"]])
    with pytest.raises(ValueError, match="use_pos_weights"):
        parse_multitask_spec(str(spec))


def test_use_pos_weights_column_alias(tmp_path, label_files):
    spec = tmp_path / "alias.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "class_weights"],
                                 [label_files["multilabel"], "multilabel", 0]])
    assert parse_multitask_spec(str(spec))[0]["use_pos_weights"] is False


def test_use_pos_weights_on_regression_warns_and_is_ignored(tmp_path, label_files, capsys):
    spec = tmp_path / "onreg.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "use_pos_weights"],
                                 [label_files["regression"], "regression", 1]])
    task = parse_multitask_spec(str(spec))[0]
    assert task["use_pos_weights"] is None
    assert "does nothing" in capsys.readouterr().out


def test_spec_file_defaults_name_to_file_stem(tmp_path, label_files):
    spec = tmp_path / "defaults.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type"], [label_files["regression"], "regression"]])
    task = parse_multitask_spec(str(spec))[0]
    assert task["task_name"] == "reg" and task["weight"] == 1.0


def test_spec_file_rejects_unknown_task_type(tmp_path, label_files):
    spec = tmp_path / "bad.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type"], [label_files["regression"], "ordinal"]])
    with pytest.raises(ValueError, match="ordinal"):
        parse_multitask_spec(str(spec))


def test_spec_file_rejects_duplicate_task_names(tmp_path, label_files):
    spec = tmp_path / "dup.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "task_name"],
                                 [label_files["regression"], "regression", "x"],
                                 [label_files["multilabel"], "multilabel", "x"]])
    with pytest.raises(ValueError, match="unique"):
        parse_multitask_spec(str(spec))


def test_regression_labels_keep_missing_as_nan(label_files):
    names, values = parse_multitask_label_file(label_files["regression"], "regression")
    assert names == ["logP", "mass"]
    assert values["bgc_001"] == [1.5, 200.0]
    assert math.isnan(values["bgc_002"][0]) and values["bgc_002"][1] == 300.0


def test_multilabel_rejects_non_binary(tmp_path):
    path = tmp_path / "bad.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["bgc_id", "a"], ["bgc_001", 7]])
    with pytest.raises(ValueError, match="expected 0 or 1"):
        parse_multitask_label_file(str(path), "multilabel")


def test_multiclass_single_column_builds_class_list(label_files):
    names, values = parse_multitask_label_file(label_files["multiclass"], "multiclass")
    assert names == ["nrps", "pks", "terpene"]
    assert values["bgc_001"] == 0 and values["bgc_004"] == -1  # missing


def test_multiclass_one_hot_columns(tmp_path):
    path = tmp_path / "onehot.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["bgc_id", "x", "y", "z"], ["bgc_001", 0, 1, 0], ["bgc_002", 0, 0, 0]])
    names, values = parse_multitask_label_file(str(path), "multiclass")
    assert names == ["x", "y", "z"] and values["bgc_001"] == 1
    assert values["bgc_002"] == -1  # a row of all zeros has no class


def test_multiclass_rejects_two_positive_classes(tmp_path):
    path = tmp_path / "two.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["bgc_id", "x", "y"], ["bgc_001", 1, 1]])
    with pytest.raises(ValueError, match="multilabel"):
        parse_multitask_label_file(str(path), "multiclass")


def test_labels_merge_on_bgc_id(label_files):
    tasks = parse_multitask_spec(label_files["spec"])
    _, all_names = load_multitask_labels(tasks)
    # bgc_005 has no regression value but is kept, because the other tasks label it
    assert list(all_names) == ["bgc_001", "bgc_002", "bgc_003", "bgc_004", "bgc_005"]


def test_bgc_list_filters_labels(label_files):
    tasks = parse_multitask_spec(label_files["spec"])
    _, all_names = load_multitask_labels(tasks, allowed_names={"bgc_001", "bgc_003"})
    assert list(all_names) == ["bgc_001", "bgc_003"]


# ---------------------------------------------------------------------------
# Masks for missing labels
# ---------------------------------------------------------------------------

def test_missing_labels_are_zero_with_zero_mask(multitask_setup):
    targets, mask, raw = multitask_setup["arrays"][0]  # regression
    assert np.array_equal(mask, np.array([[1, 1], [0, 1], [1, 1], [1, 1], [0, 0]], dtype=np.float32))
    assert not np.isnan(targets).any(), "a NaN target poisons the gradient even when masked out"
    assert targets[1, 0] == 0.0 and targets[4].tolist() == [0.0, 0.0]
    assert np.isnan(raw[1, 0]) and np.isnan(raw[4]).all(), "raw keeps NaN for the target scaling"


def test_multiclass_mask_marks_missing_class(multitask_setup):
    targets, mask, raw = multitask_setup["arrays"][2]
    assert mask.tolist() == [1.0, 1.0, 1.0, 0.0, 1.0]  # bgc_004 has no class
    assert targets.tolist() == [0, 1, 2, 0, 0] and raw is None


def test_dataset_items_carry_targets_and_masks(multitask_setup):
    item = multitask_setup["dataset"][1]
    assert item["task0_target"].shape == (2,) and item["task0_mask"].tolist() == [0.0, 1.0]
    assert item["task1_target"].shape == (3,)
    assert item["task2_target"].ndim == 0 and item["task2_target"].dtype == torch.long


def test_collate_keeps_task_keys(multitask_setup):
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    assert batch["task0_target"].shape == (5, 2) and batch["task0_mask"].shape == (5, 2)
    assert batch["task2_target"].shape == (5,) and batch["task2_mask"].shape == (5,)


# ---------------------------------------------------------------------------
# Head architecture
# ---------------------------------------------------------------------------

def _linear_counts(model):
    shared = sum(1 for m in model.dense_layers.modules() if isinstance(m, torch.nn.Linear))
    per_head = [sum(1 for m in head.modules() if isinstance(m, torch.nn.Linear)) for head in model.heads]
    return shared, per_head


def test_default_one_shared_and_one_head_hidden_layer(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    assert model.shared_hidden_layers == 1 and model.head_hidden_layers == 1
    shared, per_head = _linear_counts(model)
    assert shared == 1                      # one shared hidden layer
    assert per_head == [2, 2, 2]            # one hidden layer + the output layer per task


def test_zero_shared_hidden_layers_removes_shared_part(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"], shared_hidden_layers=0)
    shared, per_head = _linear_counts(model)
    assert shared == 0 and len(model.dense_layers) == 0
    assert per_head == [2, 2, 2]


def test_zero_head_hidden_layers_gives_linear_heads(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"], head_hidden_layers=0)
    shared, per_head = _linear_counts(model)
    assert shared == 1 and per_head == [1, 1, 1]  # output layer only


def test_hidden_layer_counts_are_respected(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"],
                         shared_hidden_layers=3, head_hidden_layers=2)
    shared, per_head = _linear_counts(model)
    assert shared == 3 and per_head == [3, 3, 3]


def test_negative_hidden_layers_rejected(encoder, multitask_setup):
    with pytest.raises(ValueError, match=">= 0"):
        BGCMultiTask(encoder, 16, multitask_setup["task_specs"], shared_hidden_layers=-1)


def test_forward_returns_one_output_per_task(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = model(batch["bert_input"])
    assert [o.shape for o in outputs] == [(5, 2), (5, 3), (5, 3)]


def test_heads_do_not_share_parameters(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    head_params = [{id(p) for p in head.parameters()} for head in model.heads]
    assert head_params[0].isdisjoint(head_params[1]) and head_params[1].isdisjoint(head_params[2])


def test_freeze_freezes_only_the_encoder(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"], freeze=True)
    assert all(not p.requires_grad for p in model.bgc_mlm.parameters())
    assert all(p.requires_grad for p in model.heads.parameters())


# ---------------------------------------------------------------------------
# Target scaling
# ---------------------------------------------------------------------------

def test_target_scaling_ignores_missing_values(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    raw = multitask_setup["arrays"][0][2]
    model.set_target_scaling(0, raw)
    present = raw[:, 0][np.isfinite(raw[:, 0])]  # 1.5, 2.0, 0.5
    assert model.target_mean_0[0].item() == pytest.approx(present.mean())
    assert model.target_std_0[0].item() == pytest.approx(present.std())


def test_target_scaling_round_trip(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    model.set_target_scaling(0, multitask_setup["arrays"][0][2])
    values = torch.tensor([[1.5, 200.0], [2.0, 400.0]])
    assert torch.allclose(model.unscale(0, model.scale(0, values)), values, atol=1e-5)


def test_scaling_buffers_only_for_regression_tasks(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    keys = model.state_dict().keys()
    assert "target_mean_0" in keys and "target_std_0" in keys
    assert not any(k.startswith("target_mean_1") or k.startswith("target_mean_2") for k in keys)


def test_set_target_scaling_rejects_non_regression_task(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    with pytest.raises(ValueError, match="not a regression task"):
        model.set_target_scaling(1, np.zeros((5, 3)))


# ---------------------------------------------------------------------------
# Masked loss
# ---------------------------------------------------------------------------

def _module(encoder, multitask_setup, **kwargs):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"], **kwargs)
    return BGCMultiTaskLightningModule(model, multitask_setup["task_specs"])


def test_loss_ignores_missing_labels(encoder, multitask_setup):
    """
    The loss of a task must not change when a masked-out target is changed: a BGC
    without a label for that task contributes nothing to it.
    """
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = pl_module.model(batch["bert_input"])
    before = pl_module.task_loss(0, outputs[0], batch).item()
    batch["task0_target"][1, 0] = 999.0   # masked out (bgc_002 has no logP)
    batch["task0_target"][4] = -999.0     # masked out (bgc_005 absent from the file)
    assert pl_module.task_loss(0, outputs[0], batch).item() == pytest.approx(before)


def test_loss_counts_only_labeled_elements(encoder, multitask_setup):
    """ The regression loss is the mean over labeled elements, not over all elements. """
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = pl_module.model(batch["bert_input"])
    loss = pl_module.task_loss(0, outputs[0], batch)
    mask = batch["task0_mask"]
    squared = (outputs[0] - pl_module.model.scale(0, batch["task0_target"])) ** 2
    expected = (squared * mask).sum() / mask.sum()   # 7 labeled of 10 elements
    assert mask.sum().item() == 7
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_task_with_no_labels_in_batch_is_skipped(encoder, multitask_setup):
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][4]])  # bgc_005: no regression label
    outputs = pl_module.model(batch["bert_input"])
    assert pl_module.task_loss(0, outputs[0], batch) is None
    assert pl_module.task_loss(2, outputs[2], batch) is not None


def test_total_loss_is_the_weighted_sum_of_present_tasks(encoder, multitask_setup):
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = pl_module.model(batch["bert_input"])
    per_task = [pl_module.task_loss(k, outputs[k], batch) for k in range(3)]
    expected = sum(spec["weight"] * loss for spec, loss in zip(multitask_setup["task_specs"], per_task))
    total = pl_module._loss(batch, "train")
    assert total.item() == pytest.approx(expected.item(), rel=1e-5)


def test_loss_and_gradients_are_finite_with_missing_labels(encoder, multitask_setup):
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    loss = pl_module._loss(batch, "train")
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in pl_module.model.parameters() if p.grad is not None]
    assert grads, "no gradients were computed"
    assert all(torch.isfinite(g).all() for g in grads), "a missing label produced a NaN gradient"


def test_masked_out_bgc_does_not_reach_a_head(encoder, multitask_setup):
    """
    A BGC labeled only for the multiclass task must leave the regression head's output
    layer without gradient, since the regression loss skips it.
    """
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][4]])  # bgc_005
    pl_module._loss(batch, "train").backward()
    regression_output = pl_module.model.heads[0][-1]
    multiclass_output = pl_module.model.heads[2][-1]
    assert regression_output.weight.grad is None or torch.count_nonzero(regression_output.weight.grad) == 0
    assert torch.count_nonzero(multiclass_output.weight.grad) > 0


def test_multiclass_loss_ignores_unlabeled_bgcs(encoder, multitask_setup):
    pl_module = _module(encoder, multitask_setup)
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = pl_module.model(batch["bert_input"])
    before = pl_module.task_loss(2, outputs[2], batch).item()
    batch["task2_target"][3] = 2   # bgc_004 has no class; changing it must not matter
    assert pl_module.task_loss(2, outputs[2], batch).item() == pytest.approx(before)


def test_use_pos_weights_for_follows_the_column_then_the_flag(label_files):
    tasks = parse_multitask_spec(label_files["spec"])
    # the column wins where it is set, whatever the command line says
    assert use_pos_weights_for(tasks[1], 0) is True and use_pos_weights_for(tasks[1], 1) is True
    assert use_pos_weights_for(tasks[2], 1) is False and use_pos_weights_for(tasks[2], 0) is False
    # blank column: --use_pos_weights decides
    assert use_pos_weights_for(tasks[0], 1) is True and use_pos_weights_for(tasks[0], 0) is False


def test_class_weights_multilabel_is_negatives_over_positives(multitask_setup):
    task = dict(multitask_setup["tasks"][1])
    targets, mask, _ = multitask_setup["arrays"][1]
    weights = class_weights(task, multitask_setup["task_labels"][1]["output_names"], targets, mask, True)
    # label a: 5 labeled, 3 positive -> 2/3; label b: 4 labeled (bgc_003 is NA), 2 positive -> 1
    assert weights[0].item() == pytest.approx(2 / 3)
    assert weights[1].item() == pytest.approx(1.0)


def test_class_weights_multiclass_is_other_classes_over_class(multitask_setup):
    task = dict(multitask_setup["tasks"][2])
    targets, mask, _ = multitask_setup["arrays"][2]
    weights = class_weights(task, multitask_setup["task_labels"][2]["output_names"], targets, mask, True)
    # 4 labeled BGCs: nrps 2, pks 1, terpene 1 (bgc_004 has no class)
    assert weights.tolist() == pytest.approx([(4 - 2) / 2, (4 - 1) / 1, (4 - 1) / 1])


def test_class_weights_off_gives_all_ones(multitask_setup):
    for k in (1, 2):
        task = dict(multitask_setup["tasks"][k])
        targets, mask, _ = multitask_setup["arrays"][k]
        weights = class_weights(task, multitask_setup["task_labels"][k]["output_names"], targets, mask, False)
        assert torch.equal(weights, torch.ones(len(multitask_setup["task_labels"][k]["output_names"])))


def test_class_weights_none_for_regression(multitask_setup):
    targets, mask, _ = multitask_setup["arrays"][0]
    assert class_weights(dict(multitask_setup["tasks"][0]),
                         multitask_setup["task_labels"][0]["output_names"], targets, mask, True) is None


def test_class_weights_ignore_missing_labels(multitask_setup):
    """ A BGC without a label for a task must not count towards its class weights. """
    task = dict(multitask_setup["tasks"][2])
    targets, mask, _ = multitask_setup["arrays"][2]
    names = multitask_setup["task_labels"][2]["output_names"]
    before = class_weights(task, names, targets, mask, True)
    targets = targets.copy()
    targets[3] = 2            # bgc_004 is unlabeled (mask 0); its stored class must not matter
    assert torch.equal(class_weights(task, names, targets, mask, True), before)


def test_multiclass_weights_change_the_loss(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    weights = [None, None, torch.tensor([5.0, 1.0, 1.0])]
    weighted = BGCMultiTaskLightningModule(model, multitask_setup["task_specs"], pos_weights=weights)
    unweighted = BGCMultiTaskLightningModule(model, multitask_setup["task_specs"])
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = model(batch["bert_input"])
    assert torch.equal(weighted.pos_weights_2, torch.tensor([5.0, 1.0, 1.0]))
    assert weighted.task_loss(2, outputs[2], batch).item() != \
        pytest.approx(unweighted.task_loss(2, outputs[2], batch).item())


def test_positive_weights_are_used_for_multilabel(encoder, multitask_setup):
    model = BGCMultiTask(encoder, 16, multitask_setup["task_specs"])
    weights = [None, torch.tensor([2.0, 3.0, 4.0]), None]
    pl_module = BGCMultiTaskLightningModule(model, multitask_setup["task_specs"], pos_weights=weights)
    assert torch.equal(pl_module.pos_weights_1, torch.tensor([2.0, 3.0, 4.0]))
    batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
    outputs = pl_module.model(batch["bert_input"])
    unweighted = BGCMultiTaskLightningModule(model, multitask_setup["task_specs"])
    assert pl_module.task_loss(1, outputs[1], batch).item() != \
        pytest.approx(unweighted.task_loss(1, outputs[1], batch).item())


# ---------------------------------------------------------------------------
# head_lr_scale: a slower head for a task that overfits early
# ---------------------------------------------------------------------------

def test_head_lr_scale_defaults_to_one(label_files):
    """ The column is absent from the fixture's spec file. """
    assert [t["head_lr_scale"] for t in parse_multitask_spec(label_files["spec"])] == [1.0, 1.0, 1.0]


def test_head_lr_scale_column_is_parsed(tmp_path, label_files):
    spec = tmp_path / "lrscale.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "head_lr_scale"],
                                 [label_files["regression"], "regression", 0.25],
                                 [label_files["multilabel"], "multilabel", ""]])
    tasks = parse_multitask_spec(str(spec))
    assert tasks[0]["head_lr_scale"] == 0.25
    assert tasks[1]["head_lr_scale"] == 1.0  # blank follows the default


def test_head_lr_scale_column_alias(tmp_path, label_files):
    spec = tmp_path / "lralias.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "lr_scale"],
                                 [label_files["regression"], "regression", 0.5]])
    assert parse_multitask_spec(str(spec))[0]["head_lr_scale"] == 0.5


@pytest.mark.parametrize("value", ["0", "-1", "fast"])
def test_head_lr_scale_rejects_bad_values(tmp_path, label_files, value):
    spec = tmp_path / f"badlr{value}.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "head_lr_scale"],
                                 [label_files["regression"], "regression", value]])
    with pytest.raises(ValueError, match="head_lr_scale"):
        parse_multitask_spec(str(spec))


def _scaled_module(encoder, multitask_setup, scales, lr=1e-3):
    specs = [dict(spec, head_lr_scale=scale) for spec, scale in zip(multitask_setup["task_specs"], scales)]
    model = BGCMultiTask(encoder, 16, specs)
    return BGCMultiTaskLightningModule(model, specs, lr=lr), model


def test_param_groups_are_one_group_when_every_scale_is_one(encoder, multitask_setup):
    pl_module, model = _scaled_module(encoder, multitask_setup, [1.0, 1.0, 1.0])
    groups = pl_module.optimizer_param_groups()
    assert len(groups) == 1
    assert "lr" not in groups[0]  # the optimizer's own lr applies
    assert len(groups[0]["params"]) == len(list(model.parameters()))


def test_param_groups_give_a_scaled_head_its_own_lr(encoder, multitask_setup):
    """ The scaled head's parameters sit in their own group at lr * scale, once. """
    pl_module, model = _scaled_module(encoder, multitask_setup, [0.25, 1.0, 1.0], lr=1e-3)
    groups = pl_module.optimizer_param_groups()
    assert len(groups) == 2
    rest, scaled = groups
    assert scaled["lr"] == pytest.approx(1e-3 * 0.25)
    head_ids = {id(p) for p in model.heads[0].parameters()}
    assert {id(p) for p in scaled["params"]} == head_ids
    # the other parameters keep the peak rate, and nothing is in two groups
    assert "lr" not in rest
    assert not ({id(p) for p in rest["params"]} & head_ids)
    assert len(rest["params"]) + len(scaled["params"]) == len(list(model.parameters()))


def test_param_groups_cover_every_parameter_with_several_scales(encoder, multitask_setup):
    pl_module, model = _scaled_module(encoder, multitask_setup, [0.25, 1.0, 0.5], lr=1e-3)
    groups = pl_module.optimizer_param_groups()
    assert [group.get("lr") for group in groups] == [None, pytest.approx(2.5e-4), pytest.approx(5e-4)]
    grouped = [id(p) for group in groups for p in group["params"]]
    assert len(grouped) == len(set(grouped)), "a parameter is in more than one group"
    assert set(grouped) == {id(p) for p in model.parameters()}
    # the shared trunk stays at the peak rate even though two heads are scaled
    shared_ids = {id(p) for p in model.dense_layers.parameters()}
    assert shared_ids <= {id(p) for p in groups[0]["params"]}


def test_scaled_head_takes_a_smaller_step(encoder, multitask_setup):
    """
    One AdamW step: the scaled head moves less than the same head at scale 1. AdamW
    normalizes by the gradient size, so the step is set by the group's lr.
    """
    def head_step(scale):
        torch.manual_seed(0)
        pl_module, model = _scaled_module(encoder, multitask_setup, [scale, 1.0, 1.0], lr=1e-3)
        before = model.heads[0][-1].weight.detach().clone()
        optimizer = torch.optim.AdamW(pl_module.optimizer_param_groups(), lr=pl_module.lr)
        batch = batch_padding_collate([multitask_setup["dataset"][i] for i in range(5)])
        pl_module._loss(batch, "train").backward()
        optimizer.step()
        return (model.heads[0][-1].weight.detach() - before).abs().mean().item()

    assert head_step(0.25) == pytest.approx(0.25 * head_step(1.0), rel=0.05)


# ---------------------------------------------------------------------------
# BestEpochCallback: end training on the best epoch's weights
# ---------------------------------------------------------------------------

class _FakeTrainer:
    def __init__(self):
        self.current_epoch = 0
        self.sanity_checking = False


class _FakeLossHistory:
    def __init__(self):
        self.val_loss_list = []


def _run_epochs(callback, trainer, pl_module, losses, history, mark=None):
    """ Feeds one validation loss per epoch, as LossHistoryCallback would. """
    for epoch, loss in enumerate(losses):
        trainer.current_epoch = epoch
        if mark is not None:
            mark(pl_module, epoch)
        history.val_loss_list.append(loss)
        callback.on_validation_epoch_end(trainer, pl_module)


def test_best_epoch_tracks_the_lowest_validation_loss(encoder, multitask_setup):
    pl_module = _module(encoder, multitask_setup)
    history, trainer = _FakeLossHistory(), _FakeTrainer()
    callback = BestEpochCallback(history)
    _run_epochs(callback, trainer, pl_module, [1.0, 0.7, 0.4, 0.5, 0.9], history)
    assert callback.best_epoch == 2
    assert callback.best_loss == pytest.approx(0.4)


def test_best_epoch_restores_those_weights(encoder, multitask_setup):
    """ The restored weights are the ones the model had at the best epoch, not the last. """
    pl_module = _module(encoder, multitask_setup)
    history, trainer = _FakeLossHistory(), _FakeTrainer()
    callback = BestEpochCallback(history)
    weight = pl_module.model.heads[0][-1].weight

    def mark(module, epoch):  # a different weight value each epoch, so the epoch is identifiable
        with torch.no_grad():
            weight.fill_(float(epoch))

    _run_epochs(callback, trainer, pl_module, [1.0, 0.3, 0.8], history, mark=mark)
    assert weight.detach().flatten()[0].item() == pytest.approx(2.0)  # the last epoch's value
    assert callback.restore(pl_module.model) is True
    assert weight.detach().flatten()[0].item() == pytest.approx(1.0)  # epoch 1, the best


def test_best_epoch_ignores_the_sanity_check_and_nan_losses(encoder, multitask_setup):
    pl_module = _module(encoder, multitask_setup)
    history, trainer = _FakeLossHistory(), _FakeTrainer()
    callback = BestEpochCallback(history)
    trainer.sanity_checking = True
    history.val_loss_list.append(0.01)  # a sanity-check value must not be taken as the best
    callback.on_validation_epoch_end(trainer, pl_module)
    assert callback.best_state is None
    trainer.sanity_checking = False
    history.val_loss_list = []
    _run_epochs(callback, trainer, pl_module, [float("nan"), 0.6, float("inf")], history)
    assert callback.best_epoch == 1 and callback.best_loss == pytest.approx(0.6)


def test_restore_without_a_best_epoch_keeps_the_last_weights(encoder, multitask_setup, capsys):
    pl_module = _module(encoder, multitask_setup)
    callback = BestEpochCallback(_FakeLossHistory())
    assert callback.restore(pl_module.model) is False
    assert "last epoch" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# eval_metrics column: per-class or averaged metrics under --evaluate_only
# ---------------------------------------------------------------------------

def test_eval_metrics_defaults_to_per_class(label_files):
    """ The column is absent from the fixture's spec file. """
    assert [t["eval_metrics"] for t in parse_multitask_spec(label_files["spec"])] == ["per_class"] * 3


@pytest.mark.parametrize("value,expected", [
    ("per_class", "per_class"), ("by_class", "per_class"), ("individual", "per_class"),
    ("averaged", "averaged"), ("average", "averaged"), ("AVG", "averaged"), ("overall", "averaged"),
    ("both", "both"), ("all", "both"), ("", "per_class")])
def test_eval_metrics_accepted_values(tmp_path, label_files, value, expected):
    spec = tmp_path / f"em{value or 'blank'}.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "eval_metrics"],
                                 [label_files["multilabel"], "multilabel", value]])
    assert parse_multitask_spec(str(spec))[0]["eval_metrics"] == expected


def test_eval_metrics_column_alias(tmp_path, label_files):
    spec = tmp_path / "emalias.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "metrics"],
                                 [label_files["multiclass"], "multiclass", "averaged"]])
    assert parse_multitask_spec(str(spec))[0]["eval_metrics"] == "averaged"


def test_eval_metrics_rejects_other_values(tmp_path, label_files):
    spec = tmp_path / "embad.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "eval_metrics"],
                                 [label_files["multilabel"], "multilabel", "micro"]])
    with pytest.raises(ValueError, match="eval_metrics"):
        parse_multitask_spec(str(spec))


def test_eval_metrics_on_regression_warns_and_is_ignored(tmp_path, label_files, capsys):
    spec = tmp_path / "emreg.csv"
    with open(spec, "w", newline="") as f:
        csv.writer(f).writerows([["label_file", "task_type", "eval_metrics"],
                                 [label_files["regression"], "regression", "averaged"]])
    task = parse_multitask_spec(str(spec))[0]
    assert task["eval_metrics"] == "per_class"
    assert "does nothing" in capsys.readouterr().out


def _predicted(target, mask, predicted):
    return {"target": np.asarray(target), "mask": np.asarray(mask), "predicted": np.asarray(predicted)}


@pytest.fixture
def averaged_inputs(multitask_setup):
    """ A multilabel and a multiclass task with predictions, for the averaged metrics. """
    tasks = [dict(task) for task in multitask_setup["tasks"]]
    labels = multitask_setup["task_labels"]
    multilabel = _predicted(
        [[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 0]],
        [[1, 1, 1], [1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]],   # bgc_003 missing label b
        [[0.9, 0.2, 0.8], [0.1, 0.7, 0.3], [0.8, 0.4, 0.6], [0.2, 0.3, 0.9], [0.7, 0.6, 0.4]])
    multiclass = _predicted(
        [0, 1, 2, 0, 0], [1, 1, 1, 0, 1],                          # bgc_004 unlabeled
        [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7], [0.4, 0.4, 0.2], [0.5, 0.3, 0.2]])
    return {"tasks": tasks, "labels": labels, "multilabel": multilabel, "multiclass": multiclass}


def test_averaged_metrics_reports_the_run_classification_columns(averaged_inputs):
    from run_multitask import averaged_metrics
    from src.utils.classification_metrics import OVERALL_COLUMNS
    task, data = averaged_inputs["tasks"][1], averaged_inputs["multilabel"]
    rows = averaged_metrics(task, averaged_inputs["labels"][1]["output_names"], "test",
                            data["predicted"], data["target"], data["mask"])
    assert [row["metric"] for row in rows] == OVERALL_COLUMNS
    assert {row["output"] for row in rows} == {"averaged"}
    assert {row["split"] for row in rows} == {"test"}


def test_averaged_multilabel_uses_only_fully_labeled_bgcs(averaged_inputs):
    """ bgc_003 has no label for 'b', so it is left out of the averages. """
    from run_multitask import averaged_metrics
    from src.utils.classification_metrics import overall_metrics
    task, data = averaged_inputs["tasks"][1], averaged_inputs["multilabel"]
    rows = averaged_metrics(task, averaged_inputs["labels"][1]["output_names"], "test",
                            data["predicted"], data["target"], data["mask"])
    assert {row["n"] for row in rows} == {4}  # 5 BGCs, one incomplete
    complete = [0, 1, 3, 4]
    expected = overall_metrics(data["target"][complete].astype(int), data["predicted"][complete],
                               print_values=False)
    by_metric = {row["metric"]: row["value"] for row in rows}
    for metric, value in expected.items():
        assert by_metric[metric] == pytest.approx(value) if value is not None else by_metric[metric] is None


def test_averaged_multiclass_predicts_one_class_per_bgc(averaged_inputs):
    """
    The multiclass averages come from the argmax, not a 0.5 threshold, so every labeled
    BGC has exactly one predicted class; micro-averaged recall is then the accuracy.
    """
    from run_multitask import averaged_metrics
    task, data = averaged_inputs["tasks"][2], averaged_inputs["multiclass"]
    rows = averaged_metrics(task, averaged_inputs["labels"][2]["output_names"], "test",
                            data["predicted"], data["target"], data["mask"])
    by_metric = {row["metric"]: row["value"] for row in rows}
    assert {row["n"] for row in rows} == {4}          # bgc_004 is unlabeled
    # labeled BGCs 0,1,2,4 have classes 0,1,2,0 and argmax 0,1,2,0: all four correct
    assert by_metric["recall_micro"] == pytest.approx(1.0)
    assert by_metric["f1_micro"] == pytest.approx(1.0)


def test_averaged_metrics_empty_when_no_bgc_is_labeled(averaged_inputs):
    from run_multitask import averaged_metrics
    task, data = averaged_inputs["tasks"][2], averaged_inputs["multiclass"]
    assert averaged_metrics(task, averaged_inputs["labels"][2]["output_names"], "test",
                            data["predicted"], data["target"], np.zeros(5, dtype=int)) == []


def test_task_metrics_follows_eval_metrics_only_when_asked(averaged_inputs, multitask_setup):
    """
    The column applies with use_eval_metrics=True (--evaluate_only) and is ignored
    otherwise, so a training run keeps writing per-class rows.
    """
    from run_multitask import task_metrics
    tasks = [dict(task) for task in averaged_inputs["tasks"]]
    tasks[1]["eval_metrics"] = "averaged"
    tasks[2]["eval_metrics"] = "both"
    regression = _predicted(np.zeros((5, 2)), np.ones((5, 2)), np.zeros((5, 2)))
    split = ("test", [regression, averaged_inputs["multilabel"], averaged_inputs["multiclass"]])

    outputs = lambda rows, name: {row["output"] for row in rows if row["task"] == name}
    as_evaluated = task_metrics(tasks, averaged_inputs["labels"], [split], use_eval_metrics=True)
    assert outputs(as_evaluated, "classes") == {"averaged"}          # averaged: no per-label rows
    assert "averaged" in outputs(as_evaluated, "product")            # both: averaged and per-class
    assert outputs(as_evaluated, "product") - {"averaged"}

    as_trained = task_metrics(tasks, averaged_inputs["labels"], [split])
    assert "averaged" not in outputs(as_trained, "classes")
    assert "averaged" not in outputs(as_trained, "product")
