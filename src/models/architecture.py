# -*- coding: utf-8 -*-

# adapted from https://medium.com/data-and-beyond/complete-guide-to-building-bert-model-from-sratch-3e6562228891

from sklearn.preprocessing import OneHotEncoder
import os
import numpy as np
from sklearn.compose import ColumnTransformer
import random
from pathlib import Path
import torch
import math
import torch.nn.functional as F
from torch.optim import Adam, AdamW
import tqdm
from torch.utils.data import Dataset, DataLoader

class RotaryEmbedding(torch.nn.Module):
    """
    Rotary position embedding (RoPE; Su et al. 2021, "RoFormer"), as used by LLaMA,
    ModernBERT and ESM-2. Replaces the sinusoidal positional encoding that was added to
    the token embeddings.

    Each attention head's query and key vectors are rotated by angles proportional to
    their position, pairing dimension j with dimension j + dim/2 (the "rotate half"
    layout of GPT-NeoX/LLaMA). The dot product of a rotated query at position m and a
    rotated key at position n then depends only on the offset m - n, so attention sees
    relative positions. Values are not rotated. No learned parameters; inv_freq is a
    non-persistent buffer, so it is not saved in the state_dict and moves with .to().
    """
    def __init__(self, dim, base=10000):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE needs an even attention head size; got d_model/heads = {dim}. "
                             "Choose D_MODEL and HEADS so that D_MODEL/HEADS is even.")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len, device):
        """ cos, sin of shape (seq_len, dim) for positions 0 .. seq_len - 1 """
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))  # (seq_len, dim/2)
        angles = torch.cat((freqs, freqs), dim=-1)                 # (seq_len, dim)
        return angles.cos(), angles.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x, cos, sin):
    """ x: (batch, heads, seq_len, d_k); cos, sin: (seq_len, d_k) """
    return x * cos.to(x.dtype) + rotate_half(x) * sin.to(x.dtype)


class MLMEmbedding(torch.nn.Module):
    """
    Token embedding followed by dropout. Position information is not added here: it
    comes from the rotary position embedding (RoPE) applied to queries and keys in
    every MultiHeadedAttention layer.
    """

    def __init__(self, vocab_size, embed_size, seq_len=64, dropout=0.1):
        """
        :param vocab_size: total vocab size
        :param embed_size: embedding size of token embedding
        :param seq_len: unused (kept for compatibility; RoPE needs no maximum length)
        :param dropout: dropout rate
        """
        super().__init__()
        self.embed_size = embed_size
        # (m, seq_len) --> (m, seq_len, embed_size)
        # padding_idx is not updated during training, remains as fixed pad (0)
        self.token = torch.nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, sequence):
        return self.dropout(self.token(sequence))


class MultiHeadedAttention(torch.nn.Module):

    def __init__(self, heads, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()

        assert d_model % heads == 0
        self.d_k = d_model // heads
        self.heads = heads
        self.dropout = torch.nn.Dropout(dropout)

        self.query = torch.nn.Linear(d_model, d_model)
        self.key = torch.nn.Linear(d_model, d_model)
        self.value = torch.nn.Linear(d_model, d_model)
        self.output_linear = torch.nn.Linear(d_model, d_model)
        # Rotary position embedding of each head's queries and keys
        self.rotary = RotaryEmbedding(self.d_k)

    def forward(self, query, key, value, mask):
        """
        query, key, value of shape: (batch_size, max_len, d_model)
        mask of shape: (batch_size, 1, 1, max_words)
        """
        # (batch_size, max_len, d_model)
        query = self.query(query)
        key = self.key(key)
        value = self.value(value)

        # (batch_size, max_len, d_model) --> (batch_size, max_len, h, d_k) --> (batch_size, h, max_len, d_k)
        query = query.view(query.shape[0], -1, self.heads, self.d_k).permute(0, 2, 1, 3)
        key = key.view(key.shape[0], -1, self.heads, self.d_k).permute(0, 2, 1, 3)
        value = value.view(value.shape[0], -1, self.heads, self.d_k).permute(0, 2, 1, 3)

        # Rotary position embedding: rotate queries and keys by their positions, so the
        # attention scores depend on the relative offset between positions
        cos, sin = self.rotary(query.size(2), query.device)
        query = apply_rotary(query, cos, sin)
        key = apply_rotary(key, cos, sin)

        # (batch_size, h, max_len, d_k) matmul (batch_size, h, d_k, max_len) --> (batch_size, h, max_len, max_len)
        scores = torch.matmul(query, key.permute(0, 1, 3, 2)) / math.sqrt(
            query.size(-1)
        )

        # fill 0 mask with super small number so it wont affect the softmax weight
        # (batch_size, h, max_len, max_len)
        scores = scores.masked_fill(mask == 0, -1e9)

        # (batch_size, h, max_len, max_len)
        # softmax to put attention weight for all non-pad tokens
        # max_len X max_len matrix of attention
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # (batch_size, h, max_len, max_len) matmul (batch_size, h, max_len, d_k) --> (batch_size, h, max_len, d_k)
        context = torch.matmul(weights, value)

        # (batch_size, h, max_len, d_k) --> (batch_size, max_len, h, d_k) --> (batch_size, max_len, d_model)
        context = (
            context.permute(0, 2, 1, 3)
            .contiguous()
            .view(context.shape[0], -1, self.heads * self.d_k)
        )

        # (batch_size, max_len, d_model)
        return self.output_linear(context)


class FeedForward(torch.nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, middle_dim=2048, dropout=0.1):
        super(FeedForward, self).__init__()

        self.fc1 = torch.nn.Linear(d_model, middle_dim)
        self.fc2 = torch.nn.Linear(middle_dim, d_model)
        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.GELU()

    def forward(self, x):
        out = self.activation(self.fc1(x))
        out = self.fc2(self.dropout(out))
        return out


class EncoderLayer(torch.nn.Module):
    def __init__(self, d_model=768, heads=12, feed_forward_hidden=768 * 4, dropout=0.1):
        super(EncoderLayer, self).__init__()
        # One LayerNorm per sublayer (the original shared a single LayerNorm, and so its
        # scale and shift, between the attention and feed-forward sublayers)
        self.attention_layernorm = torch.nn.LayerNorm(d_model)
        self.feed_forward_layernorm = torch.nn.LayerNorm(d_model)
        # dropout is passed on to the attention and feed-forward sublayers (the original
        # always used their default of 0.1)
        self.self_multihead = MultiHeadedAttention(heads, d_model, dropout=dropout)
        self.feed_forward = FeedForward(d_model, middle_dim=feed_forward_hidden, dropout=dropout)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, embeddings, mask):
        # embeddings: (batch_size, max_len, d_model)
        # encoder mask: (batch_size, 1, 1, max_len)
        # result: (batch_size, max_len, d_model)
        interacted = self.dropout(
            self.self_multihead(embeddings, embeddings, embeddings, mask)
        )
        # residual layer
        interacted = self.attention_layernorm(interacted + embeddings)
        # bottleneck
        feed_forward_out = self.dropout(self.feed_forward(interacted))
        encoded = self.feed_forward_layernorm(feed_forward_out + interacted)
        return encoded


class BGC_MLM(torch.nn.Module):
    """
    BGC-MLM model : Masked langauage model for BGCs
    """

    def __init__(
        self, vocab_size, seq_len=20, d_model=768, n_layers=12, heads=12, dropout=0.1,
        domain_encoder=None, projection_hidden=0
    ):
        """
        :param vocab_size: vocab_size of total words
        :param hidden: BERT model hidden size
        :param n_layers: numbers of Transformer blocks(layers)
        :param attn_heads: number of attention heads
        :param dropout: dropout rate
        :param domain_encoder: Version 4. A DomainEncoder (src.models.esm_encoder) that
            turns a domain's amino acid sequence into a vector. When given, the input
            embedding is a DomainEmbedding: a PFAM domain's vector is the projected ESM-2
            encoding of its own sequence, while the special and structural tokens keep a
            separate learned table in the same space. None keeps the Version 3
            MLMEmbedding, one learned row per token.
        :param projection_hidden: width of a hidden layer in the ESM-to-d_model
            projection (0, the default, makes it a single linear layer)
        """

        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.heads = heads

        # paper noted they used 4 * hidden_size for ff_network_hidden_size
        self.feed_forward_hidden = d_model * 4

        # embedding for BERT, sum of positional, segment, token embeddings
        # dropout is passed on (the original always used MLMEmbedding's default of 0.1)
        if domain_encoder is None:
            self.embedding = MLMEmbedding(
                vocab_size=vocab_size, seq_len=seq_len, embed_size=d_model, dropout=dropout
            )
        else:
            from .esm_encoder import DomainEmbedding
            self.embedding = DomainEmbedding(
                domain_encoder, vocab_size=vocab_size, d_model=d_model, dropout=dropout,
                projection_hidden=projection_hidden
            )
        self.uses_domain_sequences = domain_encoder is not None

        # multi-layers transformer blocks, deep network
        self.encoder_blocks = torch.nn.ModuleList(
            [
                EncoderLayer(d_model, heads, d_model * 4, dropout)
                for _ in range(n_layers)
            ]
        )

    def embed(self, x, domain_index=None):
        """
        Input embedding of the token indices x. domain_index (Version 4) names each
        position's domain sequence, -1 where it has none; it is ignored by the Version 3
        MLMEmbedding, so the same call works for both.
        """
        if self.uses_domain_sequences:
            return self.embedding(x, domain_index)
        return self.embedding(x)

    def forward(self, x, domain_index=None):
        # attention masking for padded token
        # (batch_size, 1, seq_len, seq_len)
        mask = (x > 0).unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)

        # embedding the indexed sequence to sequence of vectors
        x = self.embed(x, domain_index)

        # running over multiple transformer blocks
        for encoder in self.encoder_blocks:
            x = encoder.forward(x, mask)
        return x


class MaskedLanguageModel(torch.nn.Module):
    """
    predicting origin token from masked input sequence
    n-class classification problem, n-class = vocab_size
    """

    def __init__(self, hidden, vocab_size):
        """
        :param hidden: output size of BERT model
        :param vocab_size: total vocab size
        """
        super().__init__()
        self.linear = torch.nn.Linear(hidden, vocab_size)
        self.softmax = torch.nn.LogSoftmax(dim=-1)

    def forward(self, x):
        return self.softmax(self.linear(x))


class MLM(torch.nn.Module):
    """
    Masked Language Model
    """

    def __init__(self, bgc_mlm: BGC_MLM, vocab_size):
        """
        :param bert: BERT model which should be trained
        :param vocab_size: total vocab size for masked_lm
        """

        super().__init__()
        self.bgc_mlm = bgc_mlm
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(device)
        self.mask_lm = MaskedLanguageModel(self.bgc_mlm.d_model, vocab_size)
        self.mask_lm = torch.nn.DataParallel(self.mask_lm)
        self.mask_lm.to(device)

    def forward(self, x, domain_index=None):
        x = self.bgc_mlm(x, domain_index)
        return self.mask_lm(x)


def check_layernorm_keys(state_dict, path):
    """
    Raises a clear error for weights saved by the model with one shared LayerNorm per
    encoder layer (Version 2 and earlier: keys encoder_blocks.N.layernorm.*), which do
    not load into the current EncoderLayer (attention_layernorm / feed_forward_layernorm).
    """
    if any(".layernorm." in k for k in state_dict):
        raise ValueError(
            f"{path} was saved by the older model whose encoder layers share one LayerNorm "
            "between the attention and feed-forward sublayers (keys encoder_blocks.N.layernorm.*). "
            "The encoder layers now have a separate LayerNorm for each sublayer, so these weights "
            "do not load. Pretrain (and fine-tune) a new model with the current code.")


def masked_mean(hidden, tokens):
    """
    Mean of the encoder output over the non-PAD positions (CLS, tokens, SEP).
    hidden: (batch, seq_len, d_model); tokens: (batch, seq_len) token indices, PAD = 0.
    PAD positions are left out so the result does not depend on how far a BGC is padded
    (with batch padding that depends on the other BGCs in the batch).
    """
    mask = (tokens > 0).unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


class BGCMultiLabelClassifier(torch.nn.Module):
    def __init__(self, bgc_mlm, d_model, n_tasks, freeze=False):
        super(BGCMultiLabelClassifier, self).__init__()
        self.bgc_mlm = bgc_mlm
        if freeze:
            for param in bgc_mlm.parameters():
                param.requires_grad = False
        self.dense_layers = torch.nn.Sequential(
            torch.nn.Linear(d_model, int(d_model)), torch.nn.ReLU()
        )
        self.output = torch.nn.Sequential(torch.nn.Linear(int(d_model), n_tasks))
        self.d_model = d_model

    def forward(self, x, domain_index=None):
        x = masked_mean(self.bgc_mlm(x, domain_index), x)
        x = self.dense_layers(x)
        x = self.output(x)
        return x


class BGCRegression(torch.nn.Module):
    """
    Regression head on the BGC-MLM encoder. The model predicts standardized targets,
    z = (y - target_mean) / target_std; forward() returns z (the training loss is computed
    on z) and unscale() converts predictions back to the original units.

    target_mean and target_std (one value per target) are buffers: saved in the
    state_dict with the weights, so a saved model carries the scaling it was trained
    with, but not trained. Set them from the training split with set_target_scaling()
    before training. Defaults (mean 0, std 1) mean no scaling.
    """
    def __init__(self, bgc_mlm, d_model, n_tasks, freeze=False):
        super(BGCRegression, self).__init__()
        self.bgc_mlm = bgc_mlm
        if freeze:
            for param in bgc_mlm.parameters():
                param.requires_grad = False
        self.dense_layers = torch.nn.Sequential(
            torch.nn.Linear(d_model, int(d_model)), torch.nn.ReLU()
        )
        self.output = torch.nn.Sequential(torch.nn.Linear(int(d_model), n_tasks))
        self.d_model = d_model
        self.register_buffer("target_mean", torch.zeros(n_tasks))
        self.register_buffer("target_std", torch.ones(n_tasks))

    @torch.no_grad()
    def set_target_scaling(self, train_values):
        """
        Per-target mean and standard deviation of train_values (n_bgcs, n_tasks), the
        TRAINING split only. NaN values are ignored. A target with standard deviation 0
        (constant) or undefined gets std 1, so it is only shifted.
        """
        values = torch.as_tensor(np.asarray(train_values, dtype=np.float64))
        mean = torch.nanmean(values, dim=0)
        std = torch.sqrt(torch.nanmean((values - mean) ** 2, dim=0))  # population std, as sklearn StandardScaler
        std = torch.where(torch.isfinite(std) & (std > 0), std, torch.ones_like(std))
        mean = torch.where(torch.isfinite(mean), mean, torch.zeros_like(mean))
        self.target_mean.copy_(mean.to(self.target_mean))
        self.target_std.copy_(std.to(self.target_std))

    def scale(self, values):
        """ Original units -> standardized: (y - mean) / std """
        return (values - self.target_mean) / self.target_std

    def unscale(self, predictions):
        """ Standardized -> original units: z * std + mean """
        return predictions * self.target_std + self.target_mean

    def forward(self, x, domain_index=None):
        x = masked_mean(self.bgc_mlm(x, domain_index), x)
        x = self.dense_layers(x)
        x = self.output(x)
        return x


class BGCMetricLearning(torch.nn.Module):
    def __init__(self, bgc_mlm, d_model, d_fp, freeze=False):
        super(BGCMetricLearning, self).__init__()
        self.bgc_mlm = bgc_mlm
        self.d_model = d_model
        self.dense_layers = torch.nn.Sequential(
            torch.nn.Linear(d_model, int(d_model)), torch.nn.ReLU()
        )
        self.output = torch.nn.Sequential(torch.nn.Linear(int(d_model), d_fp))

    def forward(self, x, domain_index=None):
        x = self.bgc_mlm.embed(x, domain_index)
        x = torch.mean(x, 1)
        x = self.dense_layers(x)
        x = self.output(x)
        return x


def _hidden_block(d_model):
    """ One hidden layer of a prediction head: Linear(d_model, d_model) + ReLU (as the single-task heads). """
    return [torch.nn.Linear(d_model, d_model), torch.nn.ReLU()]


def _stack(d_model, n_hidden, n_outputs):
    """
    n_hidden hidden layers followed by the output layer: Linear(d_model, n_outputs).
    n_hidden = 0 gives the output layer alone.
    """
    layers = []
    for _ in range(n_hidden):
        layers += _hidden_block(d_model)
    layers.append(torch.nn.Linear(d_model, n_outputs))
    return torch.nn.Sequential(*layers)


class BGCMultiTask(torch.nn.Module):
    """
    Multitask head on the BGC-MLM encoder: one shared trunk, then one prediction head
    per task (run_multitask.py).

    Architecture:
        encoder (BGC_MLM) -> masked_mean -> shared hidden layers -> one head per task

    shared_hidden_layers: number of Linear(d_model, d_model) + ReLU layers shared by
    every task (0 removes the shared part, so the heads sit directly on the pooled
    encoder output).
    head_hidden_layers: number of Linear(d_model, d_model) + ReLU layers in each head,
    followed by that head's output layer (0 makes each head a single linear layer).

    task_specs: list of dicts, in output order, each with
        name       task name (for logging and metrics)
        type       "regression", "multilabel" or "multiclass"
        n_outputs  size of this task's output layer (targets, labels or classes)
    forward() returns a list of tensors, one per task, in the same order:
        regression  (batch, n_outputs) standardized predictions (see set_target_scaling)
        multilabel  (batch, n_outputs) logits, one per label
        multiclass  (batch, n_outputs) logits, one per class

    Regression targets are standardized as in BGCRegression, per task: target_mean_<k>
    and target_std_<k> are buffers, saved with the weights but not trained. Set them
    from the training split with set_target_scaling() before training.
    """
    TASK_TYPES = ("regression", "multilabel", "multiclass")

    def __init__(self, bgc_mlm, d_model, task_specs, shared_hidden_layers=1, head_hidden_layers=1, freeze=False):
        super(BGCMultiTask, self).__init__()
        if not task_specs:
            raise ValueError("task_specs is empty: at least one task is required")
        if shared_hidden_layers < 0 or head_hidden_layers < 0:
            raise ValueError("shared_hidden_layers and head_hidden_layers must be >= 0, got "
                             f"{shared_hidden_layers} and {head_hidden_layers}")
        for spec in task_specs:
            if spec["type"] not in self.TASK_TYPES:
                raise ValueError(f"Unknown task type {spec['type']!r} for task {spec['name']!r}; "
                                 f"expected one of {', '.join(self.TASK_TYPES)}")
            if spec["n_outputs"] < 1:
                raise ValueError(f"Task {spec['name']!r} has n_outputs {spec['n_outputs']}, expected >= 1")
        self.bgc_mlm = bgc_mlm
        if freeze:
            for param in bgc_mlm.parameters():
                param.requires_grad = False
        self.d_model = d_model
        self.task_specs = [dict(spec) for spec in task_specs]
        self.shared_hidden_layers = shared_hidden_layers
        self.head_hidden_layers = head_hidden_layers

        shared = []
        for _ in range(shared_hidden_layers):
            shared += _hidden_block(d_model)
        # no shared hidden layers: the heads sit on the pooled encoder output
        self.dense_layers = torch.nn.Sequential(*shared)
        self.heads = torch.nn.ModuleList(
            [_stack(d_model, head_hidden_layers, spec["n_outputs"]) for spec in self.task_specs])

        for k, spec in enumerate(self.task_specs):
            if spec["type"] == "regression":
                self.register_buffer(f"target_mean_{k}", torch.zeros(spec["n_outputs"]))
                self.register_buffer(f"target_std_{k}", torch.ones(spec["n_outputs"]))

    def target_scaling(self, task_index):
        """ (target_mean, target_std) buffers of a regression task, one value per target. """
        if self.task_specs[task_index]["type"] != "regression":
            raise ValueError(f"Task {task_index} ({self.task_specs[task_index]['name']!r}) is not a regression "
                             "task, so it has no target scaling")
        return (getattr(self, f"target_mean_{task_index}"), getattr(self, f"target_std_{task_index}"))

    @torch.no_grad()
    def set_target_scaling(self, task_index, train_values):
        """
        Per-target mean and standard deviation of train_values (n_bgcs, n_outputs) for
        regression task task_index, from the TRAINING split only. NaN (missing) values
        are ignored. A target that is constant, or has no values at all, gets std 1, so
        it is only shifted. Same rule as BGCRegression.set_target_scaling.
        """
        if self.task_specs[task_index]["type"] != "regression":
            raise ValueError(f"Task {task_index} ({self.task_specs[task_index]['name']!r}) is not a regression task")
        values = torch.as_tensor(np.asarray(train_values, dtype=np.float64))
        if values.numel() == 0:  # no training BGC has a value for this task
            return
        all_missing = torch.isnan(values).all(dim=0)
        mean = torch.nanmean(values, dim=0)
        std = torch.sqrt(torch.nanmean((values - mean) ** 2, dim=0))  # population std, as sklearn StandardScaler
        std = torch.where(torch.isfinite(std) & (std > 0) & ~all_missing, std, torch.ones_like(std))
        mean = torch.where(torch.isfinite(mean) & ~all_missing, mean, torch.zeros_like(mean))
        target_mean, target_std = self.target_scaling(task_index)
        target_mean.copy_(mean.to(target_mean))
        target_std.copy_(std.to(target_std))

    def scale(self, task_index, values):
        """ Original units -> standardized: (y - mean) / std """
        target_mean, target_std = self.target_scaling(task_index)
        return (values - target_mean) / target_std

    def unscale(self, task_index, predictions):
        """ Standardized -> original units: z * std + mean """
        target_mean, target_std = self.target_scaling(task_index)
        return predictions * target_std + target_mean

    def encode(self, x, domain_index=None):
        """ Pooled encoder output after the shared hidden layers (the shared representation). """
        return self.dense_layers(masked_mean(self.bgc_mlm(x, domain_index), x))

    def forward(self, x, domain_index=None):
        shared = self.encode(x, domain_index)
        return [head(shared) for head in self.heads]
