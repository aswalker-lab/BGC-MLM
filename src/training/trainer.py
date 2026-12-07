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
from torch.utils.data import DataLoader, random_split
import pytorch_lightning as pl

from ..models.factory import (
        pairwise_cosine_vector,
        cosine_similarity_matrix,
        cosine_distance_matrix
    )
from ..models.architecture import BGC_MLM, MLM
from ..data.wrappers import MLMTokenIdDataset


class BaseLightningModule(pl.LightningModule):
    """
    Abstract base class for all BGC Lightning modules.
    Handles optimization scheduling and common setup.
    """
    def __init__(
        self,
        model,
        lr=1e-4,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        warmup_steps=1000,
        d_model=None
    ):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = betas
        self.warmup_steps = warmup_steps
        
        # Try to infer d_model if not provided, for the scheduler
        if d_model is None:
            if hasattr(model, 'd_model'):
                self.d_model = model.d_model
            elif hasattr(model, 'bgc_mlm') and hasattr(model.bgc_mlm, 'd_model'):
                self.d_model = model.bgc_mlm.d_model
            else:
                self.d_model = 256 # Fallback default or raise error?
                print("Warning: d_model not found, using default 256 for scheduler")
        else:
            self.d_model = d_model

        self.save_hyperparameters(ignore=['model'])

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        # Initialize optimizer
        optimizer = AdamW(
            self.model.parameters(), 
            lr=self.d_model**(-0.5), # Initial LR for Custom Schedule
            betas=self.betas, 
            weight_decay=self.weight_decay
        )

        # Custom Scheduler Logic mimicking ScheduledOptim
        def lr_lambda(step):
            # step counts from 0, original code increments first then calculates
            current_step = step + 1 
            if current_step < self.warmup_steps:
                return np.power(self.warmup_steps, -1.7) * current_step
            else:
                return np.min([
                    np.power(current_step, -0.45),
                    np.power(self.warmup_steps, -0.7)
                ])

        scheduler = {
            'scheduler': torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda),
            'interval': 'step',
            'frequency': 1,
            'name': 'custom_scheduler'
        }
        return [optimizer], [scheduler]


class MLMLightningModule(BaseLightningModule):
    def __init__(self, model, vocab_size=None, **kwargs):
        super().__init__(model, **kwargs)
        self.criterion = torch.nn.NLLLoss(ignore_index=0)
        self.vocab_size = vocab_size

    def training_step(self, batch, batch_idx):
        # batch is a dict
        mask_lm_output = self.model.forward(batch["bert_input"])
        mask_loss = self.criterion(
            mask_lm_output.transpose(1, 2), batch["bert_label"]
        )
        self.log("train_loss", mask_loss, prog_bar=True)
        return mask_loss

    def validation_step(self, batch, batch_idx):
        mask_lm_output = self.model.forward(batch["bert_input"])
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
        model_output = self.model.forward(batch["bert_input"])
        loss = self.criterion(model_output, batch["classification_label"].float())
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"])
        loss = self.criterion(model_output, batch["classification_label"].float())
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def predict_step(self, batch, batch_idx):
        predictions = self.model.forward(batch["bert_input"])
        return torch.sigmoid(predictions)


class BGCRegressionLightningModule(BaseLightningModule):
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.criterion = torch.nn.MSELoss()

    def training_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"])
        loss = self.criterion(model_output, batch["regression_value"].float())
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"])
        loss = self.criterion(model_output, batch["regression_value"].float())
        self.log("val_loss", loss, prog_bar=True)
        return loss
        
    def predict_step(self, batch, batch_idx):
        return self.model.forward(batch["bert_input"])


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
        model_output = self.model.forward(batch["bert_input"])
        loss = self.loss_function(model_output, batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        model_output = self.model.forward(batch["bert_input"])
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
                "loss": loss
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

        torch.manual_seed(self.args_dict["seed"])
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
        
        self.padded_bgcs = None  # (n_bgcs, max_bgc_length) int32 token indices, set by load_data()
        self.dataset = None
        self.train_set = None
        self.val_set = None
        self.bgc_mlm_model = None
        self.mlm = None
        self.token_list = None  # set by load_data()
        self.loss_history = None

    def init_model(self):
        if self.token_list is None:
            raise ValueError("Token list is not initialized. Run load_data() first.")

        self.bgc_mlm_model = BGC_MLM(
            vocab_size=len(self.token_list),
            seq_len=self.max_bgc_length,
            d_model=self.args_dict["d_model"],
            n_layers=self.args_dict["n_layers"],
            heads=self.args_dict["heads"],
            dropout=self.args_dict["dropout"]
        )

        self.mlm = MLM(self.bgc_mlm_model, len(self.token_list))
        # Lightning moves the model to the selected device
        print("Total Parameters:", sum([p.nelement() for p in self.mlm.parameters()]))
        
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
                cursor = conn.cursor()
                # PFAM vocabulary: domains rarer than unknown_threshold become UNK
                cursor.execute(
                    "SELECT PFAM FROM TokenList WHERE prevalence >= ? ORDER BY PFAM",
                    (self.unknown_threshold,)
                )
                pfam_tokens = [row[0] for row in cursor.fetchall()]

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
                token_to_id = {t: i for i, t in enumerate(self.token_list)}
                pad_id, cls_id, sep_id, unk_id = (token_to_id[t] for t in ("PAD", "CLS", "SEP", "UNK"))
                assert pad_id == 0, "PAD must have index 0 (ignore_index of the loss, padding_idx of the embedding)"

                # Rows are converted to token indices as they are read, so the token strings
                # are never all held in memory at once.
                # As in the original script: skip BGCs that do not fit in max_bgc_length
                # with CLS/SEP added and map tokens below the threshold to UNK.
                max_body = self.max_bgc_length - 2
                n_loaded = 0
                encoded = []
                cursor.execute(
                    "SELECT tokenized_sequence FROM RegionSequences "
                    "WHERE tokenized_sequence IS NOT NULL AND tokenized_sequence != ''"
                )
                for (tokenized_seq,) in cursor:
                    # bgc_reprocessing.py joins tokens with ", " -> split on "," and strip whitespace
                    tokens = [t.strip() for t in tokenized_seq.split(",") if t.strip()]
                    if not tokens:
                        continue
                    n_loaded += 1
                    if len(tokens) > max_body:
                        continue
                    encoded.append(np.array(
                        [cls_id] + [token_to_id.get(t, unk_id) for t in tokens] + [sep_id],
                        dtype=np.int32
                    ))
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to load data from SQLite database {db_path}: {e}") from e

        print(f"Successfully loaded {n_loaded} sequences from SQLite database.")
        if n_loaded == 0:
            raise ValueError("No sequences loaded from the database. Cannot proceed without data.")
        print(str(len(encoded)) + " BGCs under length threshold")
        print(str(len(self.token_list)) + " tokens past count threshold")
        if not encoded:
            raise ValueError(f"No BGCs fit within max_bgc_length={self.max_bgc_length}.")

        self.write_token_list()

        # Pad into a single int32 array (PAD = 0). One array instead of lists of strings
        # keeps memory low and is shared by DataLoader workers without being copied.
        self.padded_bgcs = np.zeros((len(encoded), self.max_bgc_length), dtype=np.int32)
        for i, ids in enumerate(encoded):
            self.padded_bgcs[i, :len(ids)] = ids
        del encoded

        self.dataset = MLMTokenIdDataset(self.padded_bgcs, self.token_list, seq_len=self.max_bgc_length)
        train_fraction = self.args_dict.get("train_fraction", 0.9)
        n_train = math.floor(train_fraction * len(self.dataset))
        self.train_set, self.val_set = random_split(
            self.dataset, [n_train, len(self.dataset) - n_train]
        )
        print("train len " + str(len(self.train_set)))
        print("val len " + str(len(self.val_set)))
        print("vocab size " + str(len(self.token_list)))
        print([self.token_list[i] for i in self.padded_bgcs[0]])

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
            num_workers=self.num_workers
        )
        # Original validated with a fixed batch size of 64
        val_loader = DataLoader(
            self.val_set,
            batch_size=64,
            shuffle=False,
            num_workers=self.num_workers
        )

        # Initialize Lightning Module
        pl_module = MLMLightningModule(
            self.mlm, 
            vocab_size=len(self.token_list),
            d_model=self.args_dict["d_model"],
            warmup_steps=1000 # Configurable?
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
