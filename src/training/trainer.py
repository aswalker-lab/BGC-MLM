# -*- coding: utf-8 -*-

# adapted from https://medium.com/data-and-beyond/complete-guide-to-building-bert-model-from-sratch-3e6562228891

import os
import math
import random
import sqlite3
from contextlib import closing
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from ..models.factory import (
        pairwise_cosine_vector,
        cosine_similarity_matrix,
        cosine_distance_matrix
    )
from ..models.architecture import BGC_MLM, MLM
from ..models.esm_encoder import (build_domain_encoder, check_tuning_mode, LiveESMDomainEncoder,
                                  DEFAULT_ESM_MODEL)
from ..data.wrappers import (MLMTokenIdDataset, batch_padding_collate, augmented_random_split,
                            check_reverse_prob, DEFAULT_REVERSE_PROB)
from ..data.loading import (load_token_id_matrix, load_domain_sequences, load_domain_pfam_ids,
                           require_domain_sequence_tables)
from ..utils import arg_parse


def warmup_cosine_factor(step, warmup_steps, total_steps):
    """
    Learning-rate multiplier for optimizer step `step` (0-based): rises linearly to 1
    over warmup_steps (1/warmup_steps at the first step), then follows a cosine from 1
    down to 0 at the last step (total_steps - 1). The peak learning rate is reached at
    the end of warmup, so lr * factor never exceeds lr.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    # 0 at the first step after warmup, 1 at the last step
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


class BaseLightningModule(pl.LightningModule):
    """
    Abstract base class for all BGC Lightning modules.
    Handles the optimizer and learning-rate schedule.

    Optimizer: AdamW(weight_decay=0.01, betas=(0.9, 0.999)), as the original.
    Schedule (Version 3; replaces the original ScheduledOptim formula): lr is the peak
    learning rate. Linear warmup from lr/warmup_steps to lr over the first
    warmup_fraction of all training steps, then cosine decay to 0 at the end of
    training. The total number of steps comes from the Lightning trainer
    (epochs x batches per epoch).
    """
    def __init__(
        self,
        model,
        lr=1e-4,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        warmup_fraction=0.06,
        esm_lr=None,
    ):
        super().__init__()
        if lr <= 0:
            raise ValueError(f"Learning rate must be > 0, got {lr}")
        if not 0 <= warmup_fraction < 1:
            raise ValueError(f"warmup_fraction must be in [0, 1), got {warmup_fraction}")
        if esm_lr is not None and esm_lr <= 0:
            raise ValueError(f"esm_lr must be > 0, got {esm_lr}")
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = betas
        self.warmup_fraction = warmup_fraction
        self.esm_lr = esm_lr
        self.save_hyperparameters(ignore=['model'])

    def forward(self, x, domain_index=None):
        return self.model(x, domain_index)

    def esm_param_group(self):
        """
        (esm_params, group) splitting ESM's own trainable parameters off into their own
        group at self.esm_lr, or ([], None) when the model has no live ESM encoder.

        ESM is pretrained, so it needs a much smaller peak learning rate than the
        randomly initialized BGC transformer: at the main rate the first warmup steps
        would overwrite what it already knows about protein sequences. The schedule's
        warmup and cosine factor multiplies every group, so ESM follows the same shape at
        a lower peak. The projection into d_model, the learned token embeddings and the
        layer-mix weights are new parameters and stay at the main rate (see
        DomainEmbedding.esm_parameters).
        """
        embedding = getattr(getattr(self.model, "bgc_mlm", None), "embedding", None)
        if embedding is None or not hasattr(embedding, "esm_parameters"):
            return [], None
        esm_params = embedding.esm_parameters()
        if not esm_params:
            return [], None
        esm_lr = self.lr / 10.0 if self.esm_lr is None else self.esm_lr
        print(f"ESM parameters: {sum(p.numel() for p in esm_params)} trainable at peak learning rate "
              f"{esm_lr:g} ({'--esm_lr' if self.esm_lr is not None else 'default --lr / 10'}); "
              f"the rest of the model at {self.lr:g}", flush=True)
        return esm_params, {"params": esm_params, "lr": esm_lr}

    def optimizer_param_groups(self):
        """
        Parameter groups for AdamW. One group with every parameter at the peak learning
        rate, plus a separate group for a live ESM encoder's own parameters at the
        smaller --esm_lr. A subclass can split the parameters further (see
        BGCMultiTaskLightningModule, which gives each task's head its own group).
        """
        esm_params, esm_group = self.esm_param_group()
        if esm_group is None:
            return [{"params": list(self.model.parameters())}]
        esm_ids = {id(p) for p in esm_params}
        rest = [p for p in self.model.parameters() if id(p) not in esm_ids]
        return [{"params": rest}, esm_group]

    def configure_optimizers(self):
        optimizer = AdamW(
            self.optimizer_param_groups(),
            lr=self.lr,  # peak learning rate; the scheduler multiplies it by a factor <= 1
            betas=self.betas,
            weight_decay=self.weight_decay
        )

        total_steps = int(self.trainer.estimated_stepping_batches)
        warmup_steps = round(self.warmup_fraction * total_steps)
        if self.warmup_fraction > 0:
            warmup_steps = max(1, warmup_steps)
        print(f"Learning rate: peak {self.lr:g}; linear warmup over {warmup_steps} of {total_steps} steps "
              f"(warmup_fraction {self.warmup_fraction:g}), then cosine decay to 0", flush=True)

        scheduler = {
            'scheduler': torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: warmup_cosine_factor(step, warmup_steps, total_steps)),
            'interval': 'step',
            'frequency': 1,
            'name': 'warmup_cosine'
        }
        return [optimizer], [scheduler]


class MLMLightningModule(BaseLightningModule):
    def __init__(self, model, vocab_size=None, **kwargs):
        super().__init__(model, **kwargs)
        self.criterion = torch.nn.NLLLoss(ignore_index=0)
        self.vocab_size = vocab_size

    def training_step(self, batch, batch_idx):
        # batch is a dict; domain_index is absent unless the run uses the ESM encodings
        mask_lm_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        mask_loss = self.criterion(
            mask_lm_output.transpose(1, 2), batch["bert_label"]
        )
        self.log("train_loss", mask_loss, prog_bar=True)
        return mask_loss

    def validation_step(self, batch, batch_idx):
        mask_lm_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        mask_loss = self.criterion(
            mask_lm_output.transpose(1, 2), batch["bert_label"]
        )
        self.log("val_loss", mask_loss, prog_bar=True)
        
        # Calculate Metrics logic from original code
        # Specifically accuracy, top-5, top-10
        # This can be expensive, so maybe do it less frequently or lighter version?
        # Original code did this loop-wise.
        
        # Vectorized implementation of accuracy
        predictions = torch.argmax(mask_lm_output, dim=2) # (B, Seq)
        labels = batch["bert_label"] # (B, Seq)
        
        # Mask special tokens (0=PAD, 1=CLS, 2=SEP typically but original code checks 0, 1, 2)
        # Original: if data["bert_label"][0][predicted_index] in [0,1,2] -> continue
        # The logic was weird: predicted_index = torch.argmax(data["bert_label"]) ??
        # Wait, bert_label is ONE dimensional per scalar? Or sequence?
        # Standard BERT MLM label: (B, Seq). 0 for ignored.
        
        # Original code:
        # predicted_index = torch.argmax(data["bert_label"]) <-- THIS IS WEIRD if label is indices.
        # If label is OneHot, simple argmax works. 
        # But usually labels are LongTensor of indices.
        # If labels are indices, argmax gives the position of maximum index?? No.
        
        # Let's assume standard PyTorch NLLLoss targets: LongTensor (B, Seq).
        # ignore_index=0.
        
        # Calculate accuracy on non-ignored tokens
        mask = (labels != 0) # Basic mask
        
        correct = (predictions == labels) & mask
        accuracy = correct.sum().float() / mask.sum().float()
        
        self.log("val_acc", accuracy, prog_bar=True)
        return mask_loss

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)


class BGCMultiLabelLightningModule(BaseLightningModule):
    def __init__(self, model, pos_weights, **kwargs):
        super().__init__(model, **kwargs)
        self.pos_weights = pos_weights
        self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=self.pos_weights)

    def training_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        loss = self.criterion(model_output, batch["classification_label"].float())
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        loss = self.criterion(model_output, batch["classification_label"].float())
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def predict_step(self, batch, batch_idx):
        predictions = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        return torch.sigmoid(predictions)


class BGCRegressionLightningModule(BaseLightningModule):
    """
    MSE on standardized targets: the model (BGCRegression) predicts (y - mean) / std
    with the training-split mean/std stored in the model, so every target contributes
    on the same scale and the logged losses are in standardized units.
    """
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.criterion = torch.nn.MSELoss()

    def _loss(self, batch):
        model_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        return self.criterion(model_output, self.model.scale(batch["regression_value"].float()))

    def training_step(self, batch, batch_idx):
        loss = self._loss(batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._loss(batch)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def predict_step(self, batch, batch_idx):
        # original units
        return self.model.unscale(self.model.forward(batch["bert_input"], batch.get("domain_index")))


class BGCMultiTaskLightningModule(BaseLightningModule):
    """
    Multitask fine-tuning (run_multitask.py): one loss per task, each computed only on
    the BGCs of the batch that have a label for that task, then combined into a weighted
    sum.

    Missing labels: every task carries a mask (1 where a label is present). A task's loss
    is the mean over the labeled elements of the batch, so a BGC without a label for a
    task contributes nothing to it; a task with no labels at all in a batch is left out
    of the total, rather than adding a zero that would shrink the other tasks' gradients.
    The targets of missing labels are 0, not NaN (see multitask_arrays): a NaN that is
    masked out afterwards still makes the gradient NaN.

    Per task type:
        regression  MSE on standardized targets ((y - mean) / std, the training-split
                    scaling stored in the model), so targets on different scales
                    contribute comparably, as BGCRegressionLightningModule
        multilabel  BCEWithLogits, with that task's positive-class weights
        multiclass  cross entropy over the task's classes, with that task's class weights
    The total loss is sum(weight_k * loss_k) over the tasks present in the batch, with
    the weights from the task spec file (1.0 unless set). It is a plain weighted sum, so
    a task's gradient does not depend on how many other tasks happen to be labeled in
    the same batch.

    task_specs: list of dicts in output order with keys name, type, n_outputs, weight
    (the same list given to BGCMultiTask, plus weight).
    pos_weights: list with one entry per task, a tensor of class weights for the
    classification tasks (BCEWithLogits pos_weight for multilabel, cross-entropy class
    weights for multiclass) and None for regression tasks and for any task whose
    weighting is switched off. Whether a task is weighted comes from the use_pos_weights
    column of the task file, or from --use_pos_weights when that column is blank.
    """
    def __init__(self, model, task_specs, pos_weights=None, **kwargs):
        super().__init__(model, **kwargs)
        self.task_specs = [dict(spec) for spec in task_specs]
        pos_weights = pos_weights or [None] * len(self.task_specs)
        if len(pos_weights) != len(self.task_specs):
            raise ValueError(f"{len(pos_weights)} positive-weight entries for {len(self.task_specs)} tasks")
        # buffers, so Lightning moves them to the accelerator with the model
        for k, weights in enumerate(pos_weights):
            if weights is not None:
                self.register_buffer(f"pos_weights_{k}", torch.as_tensor(weights, dtype=torch.float))
        # per-task loss sums over the current epoch, for the per-epoch printout:
        # stage -> [sum of per-batch losses, number of batches with a label] per task
        self._epoch_task_losses = {"train": self._empty_task_sums(), "val": self._empty_task_sums()}
        # one entry per finished epoch: the list epoch_task_losses(stage) gave at its end
        self.task_loss_history = {"train": [], "val": []}

    def _empty_task_sums(self):
        return [[0.0, 0] for _ in self.task_specs]

    def optimizer_param_groups(self):
        """
        One parameter group per task whose head_lr_scale is not 1, at lr * head_lr_scale,
        and one group with everything else (the encoder, the shared trunk and the heads
        at scale 1) at the peak learning rate. The scheduler's warmup and cosine factor
        multiplies every group, so a scaled head keeps the same schedule shape at a lower
        peak. A head at a lower rate reaches its best validation loss later, which is the
        point of the setting: a task that overfits early can be brought into line with
        the others without changing the shared trunk's training.
        """
        scaled_groups, scaled_ids = [], set()
        for task_index, spec in enumerate(self.task_specs):
            scale = float(spec.get("head_lr_scale", 1.0) or 1.0)
            if scale == 1.0:
                continue
            head_params = list(self.model.heads[task_index].parameters())
            if not head_params:  # a head with no parameters of its own cannot happen, but be safe
                continue
            scaled_groups.append({"params": head_params, "lr": self.lr * scale})
            scaled_ids.update(id(param) for param in head_params)
            print(f"Task {spec['name']!r}: head learning rate {self.lr * scale:g} "
                  f"(head_lr_scale {scale:g} of the peak {self.lr:g})", flush=True)
        if not scaled_groups:
            return super().optimizer_param_groups()
        # A live ESM encoder keeps its own, smaller peak rate alongside the scaled heads
        esm_params, esm_group = self.esm_param_group()
        excluded = set(scaled_ids) | {id(p) for p in esm_params}
        rest = [param for param in self.model.parameters() if id(param) not in excluded]
        groups = [{"params": rest}] + scaled_groups
        return groups + [esm_group] if esm_group is not None else groups

    def _log_if_attached(self, name, value, **kwargs):
        """ self.log() only works while the module is attached to a trainer (the tests
        call the loss directly), so logging is skipped otherwise. """
        if self._trainer is not None:
            self.log(name, value, **kwargs)

    def task_loss(self, task_index, output, batch):
        """
        Loss of one task over the labeled elements of the batch, or None when the batch
        has no label for it. output: that task's head output (batch, n_outputs).
        """
        spec = self.task_specs[task_index]
        target = batch[f"task{task_index}_target"]
        mask = batch[f"task{task_index}_mask"]
        count = mask.sum()
        if count.item() == 0:  # no BGC in this batch has a label for this task
            return None

        if spec["type"] == "multiclass":
            labeled = mask > 0
            return F.cross_entropy(output[labeled], target[labeled],
                                   weight=getattr(self, f"pos_weights_{task_index}", None))

        if spec["type"] == "regression":
            per_element = (output - self.model.scale(task_index, target)) ** 2
        else:  # multilabel
            per_element = F.binary_cross_entropy_with_logits(
                output, target, pos_weight=getattr(self, f"pos_weights_{task_index}", None), reduction="none")
        return (per_element * mask).sum() / count  # mean over the labeled elements only

    def _loss(self, batch, stage):
        outputs = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        total, present = None, 0
        for task_index, spec in enumerate(self.task_specs):
            loss = self.task_loss(task_index, outputs[task_index], batch)
            if loss is None:
                continue
            self._log_if_attached(f"{stage}_loss_{spec['name']}", loss, prog_bar=False)
            sums = self._epoch_task_losses[stage][task_index]
            sums[0] += loss.item()
            sums[1] += 1
            weighted = spec.get("weight", 1.0) * loss
            total = weighted if total is None else total + weighted
            present += 1
        if total is None:
            # every task is unlabeled for every BGC of this batch; keep the graph valid
            total = sum(output.sum() for output in outputs) * 0.0
        self._log_if_attached(f"{stage}_tasks_in_batch", float(present), prog_bar=False)
        self._log_if_attached(f"{stage}_loss", total, prog_bar=True)
        return total

    def training_step(self, batch, batch_idx):
        return self._loss(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._loss(batch, "val")

    def on_train_epoch_start(self):
        self._epoch_task_losses["train"] = self._empty_task_sums()

    def on_validation_epoch_start(self):
        self._epoch_task_losses["val"] = self._empty_task_sums()

    def epoch_task_losses(self, stage):
        """
        Mean loss of each task over the batches of the current epoch that had a label for
        it (unweighted, as task_loss returns it), in task order; None for a task with no
        labeled batch in the epoch.
        """
        return [total / n if n else None for total, n in self._epoch_task_losses[stage]]

    def on_validation_epoch_end(self):
        # Validation runs at the end of each training epoch, so the training sums cover the
        # whole epoch here. Lightning calls this after the callbacks' hook, so these lines
        # follow LossHistoryCallback's "EP<n>, train: ..." line.
        if self._trainer is None or self.trainer.sanity_checking:
            return
        fmt = lambda value: "n/a" if value is None else f"{value:.6g}"
        for stage in ("train", "val"):
            losses = self.epoch_task_losses(stage)
            self.task_loss_history[stage].append(losses)
            per_task = ", ".join(f"{spec['name']}={fmt(value)}" for spec, value
                                 in zip(self.task_specs, losses))
            print(f"EP{self.current_epoch}, {stage} loss by task: {per_task}", flush=True)

    def predict_step(self, batch, batch_idx):
        """ Per task: regression in original units, multilabel sigmoid, multiclass softmax. """
        return multitask_predictions(self.model, batch["bert_input"], self.task_specs,
                                    batch.get("domain_index"))


def multitask_predictions(model, bert_input, task_specs, domain_index=None):
    """
    Head outputs turned into predictions: regression in original units (unscaled),
    multilabel sigmoid probabilities, multiclass softmax probabilities.
    """
    predictions = []
    for task_index, (spec, output) in enumerate(zip(task_specs, model.forward(bert_input, domain_index))):
        if spec["type"] == "regression":
            predictions.append(model.unscale(task_index, output))
        elif spec["type"] == "multilabel":
            predictions.append(torch.sigmoid(output))
        else:
            predictions.append(torch.softmax(output, dim=1))
    return predictions


class BGCMetricLightningModule(BaseLightningModule):
    def __init__(self, model, loss_type="correlation", **kwargs):
        super().__init__(model, **kwargs)
        self.loss_type = loss_type

    def correlation_loss(self, d_embed, d_target, eps=1e-8):
        # d_embed, d_target are shape (num_pairs,)
        d_embed_centered = d_embed - d_embed.mean()
        d_target_centered = d_target - d_target.mean()

        numerator = (d_embed_centered * d_target_centered).sum()
        denominator = torch.sqrt(
            (d_embed_centered**2).sum() * (d_target_centered**2).sum() + eps
        )
        corr = numerator / denominator
        return 1 - corr

    def cross_entropy_similarity_loss(self, z, target_sims, sigma=1.0, eps=1e-8):
        device = z.device
        B = z.size(0)
        # Pairwise squared distances
        diff = z.unsqueeze(1) - z.unsqueeze(0)
        sqdist = (diff**2).sum(dim=-1)
        sim = torch.exp(-sqdist / (2.0 * sigma**2))
        
        diag_mask = torch.eye(B, dtype=torch.bool, device=device)
        sim = sim.masked_fill(diag_mask, 0.0)
        
        row_sums_q = sim.sum(dim=1, keepdim=True) + eps
        q = sim / row_sums_q
        
        target_sims = target_sims.to(device).float()
        target_sims = target_sims.masked_fill(diag_mask, 0.0)
        row_sums_p = target_sims.sum(dim=1, keepdim=True) + eps
        p = target_sims / row_sums_p
        
        return -(p * (q + eps).log()).sum()

    def triplet_loss(self, anchor, pos, neg, margin=0.1):
        d_pos = ((anchor - pos) ** 2).sum(dim=-1).sqrt()
        d_neg = ((anchor - neg) ** 2).sum(dim=-1).sqrt()
        return torch.relu(d_pos - d_neg + margin).mean()

    def sample_triplets_indices(self, D, num_triplets, tau_pos=0.2, tau_neg=0.2):
        device = D.device
        N = D.shape[0]
        a = torch.randint(0, N, (num_triplets,), device=device)
        rows = D[a]
        
        # Positives
        tau_pos = max(float(tau_pos), 1e-6)
        pos_logits = -rows / tau_pos
        pos_logits[torch.arange(num_triplets, device=device), a] = -float("inf")
        pos_probs = torch.softmax(pos_logits, dim=1)
        p = torch.multinomial(pos_probs, 1).squeeze(1)
        
        # Negatives
        tau_neg = max(float(tau_neg), 1e-6)
        neg_logits = rows / tau_neg
        neg_logits[torch.arange(num_triplets, device=device), a] = -float("inf")
        neg_probs = torch.softmax(neg_logits, dim=1)
        n = torch.multinomial(neg_probs, 1).squeeze(1)
        
        return a.long(), p.long(), n.long()

    def loss_function(self, model_output, batch):
        if self.loss_type == "correlation":
            d_embed = pairwise_cosine_vector(model_output)
            d_target = pairwise_cosine_vector(batch["target_embedding"].float())
            return self.correlation_loss(d_embed, d_target)
        elif self.loss_type == "cross_entropy":
            sim = cosine_similarity_matrix(batch["target_embedding"].float())
            return self.cross_entropy_similarity_loss(model_output, sim)
        elif self.loss_type == "triplet":
            d_target = cosine_distance_matrix(batch["target_embedding"].float())
            a, p, n = self.sample_triplets_indices(d_target, 2048, tau_pos=0.1, tau_neg=0.1)
            return self.triplet_loss(model_output[a], model_output[p], model_output[n], margin=0.1)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def training_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        loss = self.loss_function(model_output, batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"], batch.get("domain_index"))
        loss = self.loss_function(model_output, batch)
        self.log("val_loss", loss, prog_bar=True)
        return loss


def available_cpu_count():
    """
    Number of CPUs this process may use. On Linux, sched_getaffinity respects
    limits set by Slurm (--cpus-per-task), Colab and containers; os.cpu_count()
    would report every core on the node. This is the same count PyTorch's
    DataLoader uses for its "suggested max number of worker" warning.
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def default_num_workers(max_workers=4):
    """ DataLoader workers: one per available CPU, capped at max_workers (the previous fixed value). """
    return max(0, min(max_workers, available_cpu_count()))


def single_process_plugins():
    """
    Trainer plugins for the single-process (devices=1) runs of these scripts.
    Inside a Slurm job Lightning otherwise picks its SLURMEnvironment, which assumes
    Slurm launched one process per task and fails on e.g. `#SBATCH --ntasks=4`
    ("You set `--ntasks=4` in your SLURM bash script, but this variable is not
    supported"). LightningEnvironment ignores the Slurm task variables. Request CPUs
    for DataLoader workers with `#SBATCH --cpus-per-task=N` (see available_cpu_count).
    """
    from pytorch_lightning.plugins.environments import LightningEnvironment
    return [LightningEnvironment()]


class LossHistoryCallback(pl.Callback):
    """
    Reproduces the loss bookkeeping of the original MLMTrainer: one entry per
    epoch in train_loss_list (mean of per-batch training losses) and
    val_loss_list (mean of per-batch validation losses). Optionally calls
    write_fn after the epochs listed in write_epochs (the original script wrote
    the loss file after epochs 10 and 25 and again at the end of training).

    Also prints a progress line every log_freq training batches, in the same
    format as the original MLMTrainer (which used log_freq=10). The Lightning
    progress bar is disabled in BGCTrainer.train, because in Colab and Slurm logs
    it can print a line for every batch.
    """
    def __init__(self, write_fn=None, write_epochs=(10, 25), log_freq=100):
        super().__init__()
        self.write_fn = write_fn
        self.write_epochs = set(write_epochs)
        self.log_freq = log_freq
        self.train_loss_list = []
        self.val_loss_list = []
        self._train_sum, self._train_n = 0.0, 0
        self._val_sum, self._val_n = 0.0, 0

    def on_train_start(self, trainer, pl_module):
        # Device the model's weights are on once Lightning has set it up
        device = pl_module.device
        msg = f"Training on device: {device}"
        if device.type == "cuda":
            msg += f" ({torch.cuda.get_device_name(device)})"
        print(msg, flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        self._train_sum, self._train_n = 0.0, 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        loss = loss.item()
        self._train_sum += loss
        self._train_n += 1
        if self.log_freq and batch_idx % self.log_freq == 0:
            post_fix = {
                "epoch": trainer.current_epoch,
                "iter": batch_idx,
                "avg_loss": self._train_sum / self._train_n,
                "loss": loss,
                "lr": trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else None
            }
            print(str(post_fix), flush=True)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._val_sum, self._val_n = 0.0, 0

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.sanity_checking:
            return
        self._val_sum += outputs.item()
        self._val_n += 1

    def on_validation_epoch_end(self, trainer, pl_module):
        # Validation runs once at the end of each training epoch, after all training batches
        if trainer.sanity_checking or self._train_n == 0:
            return
        epoch = trainer.current_epoch
        train_loss = self._train_sum / self._train_n
        val_loss = self._val_sum / max(self._val_n, 1)
        self.train_loss_list.append(train_loss)
        self.val_loss_list.append(val_loss)
        print(f"EP{epoch}, train: avg_loss={train_loss}, val_loss={val_loss}", flush=True)
        if self.write_fn is not None and epoch in self.write_epochs:
            self.write_fn(self.train_loss_list, self.val_loss_list)


class BestEpochCallback(pl.Callback):
    """
    Keeps a copy of the model's weights from the epoch with the lowest validation loss,
    so training can end on those weights instead of the last epoch's. Without it a run
    that starts overfitting keeps the final, worse model.

    The validation loss is read from a LossHistoryCallback, which appends one entry per
    epoch in its own on_validation_epoch_end; pass this callback AFTER that one in the
    Trainer's callbacks list, so its hook has already run for the epoch (Lightning calls
    the callbacks in list order).

    The weights are copied to CPU memory, so one extra copy of the model is held.
    Call restore(model) after trainer.fit to put the best weights back.
    """
    def __init__(self, loss_history):
        super().__init__()
        self.loss_history = loss_history
        self.best_epoch = None
        self.best_loss = None
        self.best_state = None
        self._seen = 0

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        val_loss_list = self.loss_history.val_loss_list
        if len(val_loss_list) <= self._seen:  # this epoch's loss is not recorded yet
            return
        self._seen = len(val_loss_list)
        val_loss = val_loss_list[-1]
        if not math.isfinite(val_loss):  # NaN/inf must never count as an improvement
            return
        if self.best_loss is not None and val_loss >= self.best_loss:
            return
        self.best_loss = val_loss
        self.best_epoch = trainer.current_epoch
        self.best_state = {key: value.detach().to("cpu").clone()
                           for key, value in pl_module.model.state_dict().items()}

    def restore(self, model):
        """
        Loads the best epoch's weights into model. Returns True if they were restored,
        False when no epoch was recorded (no validation ran, or every loss was NaN), in
        which case model keeps the last epoch's weights.
        """
        if self.best_state is None:
            print("No best epoch recorded: keeping the weights from the last epoch", flush=True)
            return False
        model.load_state_dict({key: value.to(next(model.parameters()).device)
                               for key, value in self.best_state.items()})
        print(f"Restored the weights from epoch {self.best_epoch} "
              f"(lowest validation loss {self.best_loss:.6g})", flush=True)
        return True


class BGCTrainer:
    """
    Class for training a BGC Masked Language Model (MLM).
    Encapsulates data loading, model initialization, training, and saving.
    Refactored to use PyTorch Lightning.

    Lightning port of the original BGC_MLM_train.py pretraining script.
    """

    # Non-PFAM tokens inserted between domains by bgc_reprocessing.py
    STRUCTURAL_TOKENS = ["<gene>", "<short-gap>", "<long-gap>"]

    def __init__(self, args_dict):
        self.args_dict = args_dict
        print("Arguments:")
        for k, v in self.args_dict.items():
            print(f"{k}: {v}")

        # Seeds Python's random, NumPy and torch (CPU and CUDA) with --seed; workers=True
        # also gives each DataLoader worker its own reproducible seed (masking runs in the
        # workers). seed_everything calls torch.manual_seed(seed), so random_split gives the
        # same train/val split as before (topKPrediction.py rebuilds it that way).
        pl.seed_everything(self.args_dict["seed"], workers=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(self.args_dict.get("thread_count", 8))

        self.unknown_threshold = self.args_dict["unknown_threshold"]
        self.max_bgc_length = self.args_dict["max_bgc_length"]
        self.training_datasets_file = self.args_dict["training_datasets_file"]
        self.model_name = self.args_dict["model_name"]
        self.epochs = self.args_dict.get("epochs", 50)
        # None -> choose automatically from the CPUs available on this system
        num_workers = self.args_dict.get("num_workers")
        self.num_workers = default_num_workers() if num_workers is None else num_workers
        
        # Probability of reversing a training BGC's token order (data augmentation)
        self.reverse_prob = check_reverse_prob(
            self.args_dict.get("reverse_prob", DEFAULT_REVERSE_PROB))

        # Version 4: embed each PFAM domain from the ESM-2 encoding of its own sequence
        # instead of a learned per-PFAM row (--use_esm)
        self.use_esm = bool(self.args_dict.get("use_esm", False))
        self.domain_encoder = None
        self.domain_index = None     # (n_bgcs, max_bgc_length) int32 rows of seq_hashes, -1 = none
        self.seq_hashes = None       # unique domain sequences, in index order
        self.domain_sequences = None
        self.domain_pfam_ids = None  # PFAM token of each unique sequence (random replacement)

        self.padded_bgcs = None  # (n_bgcs, max_bgc_length) int32 token indices, set by load_data()
        self.dataset = None
        self.eval_dataset = None  # same rows, never reversed: used for the validation split
        self.train_set = None
        self.val_set = None
        self.bgc_mlm_model = None
        self.mlm = None
        self.token_list = None  # set by load_data()
        self.loss_history = None

    def init_model(self):
        if self.token_list is None:
            raise ValueError("Token list is not initialized. Run load_data() first.")

        if self.use_esm:
            if self.domain_sequences is None:
                raise ValueError("Domain sequences are not loaded. Run load_data() first.")
            # Built here rather than in load_data so the ESM checkpoint is only downloaded
            # once the data has been read without error
            self.domain_encoder = build_domain_encoder(
                self.args_dict, self.domain_sequences, self.seq_hashes)

        self.bgc_mlm_model = BGC_MLM(
            vocab_size=len(self.token_list),
            seq_len=self.max_bgc_length,
            d_model=self.args_dict["d_model"],
            n_layers=self.args_dict["n_layers"],
            heads=self.args_dict["heads"],
            dropout=self.args_dict["dropout"],
            domain_encoder=self.domain_encoder,
            projection_hidden=self.args_dict.get("projection_hidden", 0)
        )

        self.mlm = MLM(self.bgc_mlm_model, len(self.token_list))
        # Lightning moves the model to the selected device
        total = sum(p.nelement() for p in self.mlm.parameters())
        trainable = sum(p.nelement() for p in self.mlm.parameters() if p.requires_grad)
        print("Total Parameters:", total)
        if total != trainable:
            print(f"Trainable Parameters: {trainable} ({total - trainable} frozen, almost all of them "
                  "ESM's)")
        
    def load_data(self):
        """
        Load tokenized BGC regions from the SQLite database produced by
        bgc_reprocessing.py, build the vocabulary, and create train/val splits.

        Expected tables (see database_schema.md):
            TokenList(PFAM, count, prevalence)
            RegionSequences(..., tokenized_sequence)  -- tokens joined by ", "
        """
        db_path = self.training_datasets_file
        print(f"Loading data from {db_path}")

        # sqlite3.connect silently creates an empty DB if the path is wrong
        if not os.path.isfile(db_path):
            raise FileNotFoundError(f"Training database not found: {db_path}")

        try:
            with closing(sqlite3.connect(db_path)) as conn:
                # PFAM vocabulary: domains rarer than unknown_threshold become UNK
                pfam_tokens = [row[0] for row in conn.execute(
                    "SELECT PFAM FROM TokenList WHERE prevalence >= ? ORDER BY PFAM",
                    (self.unknown_threshold,)
                )]
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to load data from SQLite database {db_path}: {e}") from e

        if not pfam_tokens:
            print(f"Warning: no PFAM tokens in TokenList with prevalence >= {self.unknown_threshold}; "
                  "all domains will map to UNK.")

        # Vocabulary: special tokens, then structural tokens added by bgc_reprocessing.py
        # (not stored in TokenList), then PFAM domains
        self.token_list = (
            ["PAD", "CLS", "SEP", "MASK", "UNK"]
            + self.STRUCTURAL_TOKENS
            + [t for t in pfam_tokens if t not in self.STRUCTURAL_TOKENS]
        )

        # Version 4: the amino acid sequence of every unique domain, and the PFAM each one
        # is annotated as. The index space of seq_hashes is what domain_index addresses and
        # what the embedding cache is keyed by.
        hash_index = None
        if self.use_esm:
            require_domain_sequence_tables(db_path)
            self.seq_hashes, self.domain_sequences, hash_index = load_domain_sequences(db_path)
            lengths = [len(s) for s in self.domain_sequences]
            print(f"{len(self.seq_hashes)} unique domain sequences (length {min(lengths)}-{max(lengths)}, "
                  f"mean {sum(lengths) / len(lengths):.1f})")
            self.domain_pfam_ids = load_domain_pfam_ids(db_path, hash_index, self.token_list)

        # As in the original script: skip BGCs that do not fit in max_bgc_length with
        # CLS/SEP added, map tokens below the threshold to UNK, and pad. Stored as one
        # int32 array of token indices (see load_token_id_matrix).
        if self.use_esm:
            self.padded_bgcs, n_loaded, self.domain_index = load_token_id_matrix(
                db_path, self.token_list, self.max_bgc_length, hash_index=hash_index)
        else:
            self.padded_bgcs, n_loaded = load_token_id_matrix(
                db_path, self.token_list, self.max_bgc_length)

        print(f"Successfully loaded {n_loaded} sequences from SQLite database.")
        if n_loaded == 0:
            raise ValueError("No sequences loaded from the database. Cannot proceed without data.")
        print(str(len(self.padded_bgcs)) + " BGCs under length threshold")
        print(str(len(self.token_list)) + " tokens past count threshold")
        if len(self.padded_bgcs) == 0:
            raise ValueError(f"No BGCs fit within max_bgc_length={self.max_bgc_length}.")

        self.write_token_list()

        # Two views of the same rows: the training split is augmented by reversing the token
        # order with probability --reverse_prob, the validation split never is. random_split
        # runs on the augmented dataset exactly as before, so the split itself is unchanged
        # for a given --seed (topKPrediction.py rebuilds it that way).
        self.dataset = MLMTokenIdDataset(self.padded_bgcs, self.token_list,
                                         seq_len=self.max_bgc_length, reverse_prob=self.reverse_prob,
                                         domain_index=self.domain_index,
                                         domain_pfam_ids=self.domain_pfam_ids)
        self.eval_dataset = MLMTokenIdDataset(self.padded_bgcs, self.token_list,
                                              seq_len=self.max_bgc_length, reverse_prob=0.0,
                                              domain_index=self.domain_index,
                                              domain_pfam_ids=self.domain_pfam_ids)
        train_fraction = self.args_dict.get("train_fraction", 0.9)
        n_train = math.floor(train_fraction * len(self.dataset))
        self.train_set, self.val_set, _ = augmented_random_split(
            self.dataset, self.eval_dataset, n_train
        )
        print(f"Reversed-BGC augmentation: p={self.reverse_prob} on the training split "
              "(validation is never reversed)" if self.reverse_prob else
              "Reversed-BGC augmentation: off (--reverse_prob 0)")
        print("train len " + str(len(self.train_set)))
        print("val len " + str(len(self.val_set)))
        print("vocab size " + str(len(self.token_list)))
        print([self.token_list[i] for i in self.padded_bgcs[0]])
        if self.use_esm:
            self.report_sequence_coverage()

    def report_sequence_coverage(self):
        """
        How many of the loaded domain tokens actually have an ESM encoding.

        A domain token with no sequence falls back to its learned PFAM embedding row,
        which is trained on very little data, so a low coverage here means most of the
        benefit of the ESM encodings is being lost. bgc_reprocessing_sequences.py leaves
        seq_hash NULL when a PFAM_domain feature has neither a /translation qualifier nor
        a translatable nucleotide span, and reports the same number when it builds the
        database.
        """
        tokens = self.padded_bgcs
        specials = {self.token_list.index(t) for t in ("PAD", "CLS", "SEP", "MASK")}
        specials |= {self.token_list.index(t) for t in self.STRUCTURAL_TOKENS
                     if t in self.token_list}
        is_domain = ~np.isin(tokens, list(specials))
        n_domains = int(is_domain.sum())
        with_sequence = int(((self.domain_index >= 0) & is_domain).sum())
        percent = 100.0 * with_sequence / max(n_domains, 1)
        print(f"Domain tokens with an ESM sequence: {with_sequence} of {n_domains} ({percent:.2f}%); "
              f"the rest fall back to their learned token embedding")
        if percent < 50:
            print("Warning: fewer than half of the domain tokens have a sequence. Check that this "
                  "database was built by bgc_reprocessing_sequences.py from antiSMASH output with "
                  "/translation qualifiers (it prints the same coverage when it is built).")

    def write_token_list(self):
        """ Same file name/format as the original script, read by the downstream scripts. """
        path = "token_list_" + str(self.unknown_threshold) + "_" + str(self.max_bgc_length) + ".txt"
        with open(path, "w") as outfile:
            for t in self.token_list:
                outfile.write(t + "\n")
        print(f"Token list written to {path}")

    def write_loss_file(self, train_loss_list, val_loss_list):
        """ Same file name/format as the original script: epoch,train_loss,val_loss """
        path = "loss_file_" + os.path.basename(str(self.model_name)) + ".txt"
        with open(path, "w") as loss_outfile:
            for i in range(0, len(train_loss_list)):
                loss_outfile.write(str(i) + "," + str(train_loss_list[i]) + "," + str(val_loss_list[i]) + "\n")

    def train(self):
        if self.train_set is None or self.mlm is None:
             raise ValueError("Data or Model not initialized.")

        print(f"DataLoader workers: {self.num_workers} ({available_cpu_count()} CPUs available)")

        train_loader = DataLoader(
            self.train_set, 
            batch_size=self.args_dict["batch_size"], 
            shuffle=True, 
            pin_memory=True,
            num_workers=self.num_workers,
            collate_fn=batch_padding_collate  # pad each batch to its longest BGC
        )
        # Original validated with a fixed batch size of 64
        val_loader = DataLoader(
            self.val_set,
            batch_size=64,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=batch_padding_collate
        )

        # Initialize Lightning Module
        pl_module = MLMLightningModule(
            self.mlm,
            vocab_size=len(self.token_list),
            lr=arg_parse.PRETRAINING_LR if self.args_dict.get("lr") is None else self.args_dict["lr"],
            warmup_fraction=self.args_dict.get("warmup_fraction", arg_parse.DEFAULT_WARMUP_FRACTION),
            esm_lr=self.args_dict.get("esm_lr")
        )

        self.loss_history = LossHistoryCallback(
            write_fn=self.write_loss_file,
            write_epochs=(10, 25),
            log_freq=self.args_dict.get("log_freq", 100)
        )

        # Initialize Trainer
        trainer = pl.Trainer(
            max_epochs=self.epochs,
            accelerator="auto",
            devices=1,
            enable_checkpointing=True,
            default_root_dir=os.getcwd(),
            callbacks=[self.loss_history],
            plugins=single_process_plugins(),  # ignore Slurm --ntasks (single process)
            enable_progress_bar=False  # replaced by LossHistoryCallback's every-log_freq-batches output
        )

        print("Starting Training with PyTorch Lightning...")
        trainer.fit(pl_module, train_loader, val_loader)
        
        # Save Model State (Manual save as requested, though checkpoints exist).
        # Same state_dict keys as the original script, so downstream loaders still work.
        torch.save(self.mlm.state_dict(), self.model_name)
        print(f"Model saved to {self.model_name}")

    def save_output(self):
        """ Write the final loss file (epoch,train_loss,val_loss), as at the end of the original script. """
        if self.loss_history is None:
            raise ValueError("No training history. Run train() first.")
        self.write_loss_file(self.loss_history.train_loss_list, self.loss_history.val_loss_list)
