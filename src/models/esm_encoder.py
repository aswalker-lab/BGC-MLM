# -*- coding: utf-8 -*-
"""
ESM-2 protein language model encodings of PFAM domain sequences (Version 4).

Version 3 and earlier gave every PFAM token a learned embedding row, so a domain was
only ever an arbitrary index: two domains with near-identical sequences had unrelated
embeddings, and a domain below --unknown_threshold collapsed to UNK and carried no
information at all. Here the input embedding of a domain token is computed from the
amino acid sequence of that domain instead, by a pretrained protein language model.

The sequences are the ones bgc_reprocessing_sequences.py writes to DomainSequences,
keyed by seq_hash, with RegionDomains linking each (region_id, token_index) to its
sequence (see database_schema.md).

Two encoders, one interface
---------------------------
Both take the same input -- indices into the table of unique domain sequences -- and
return one esm_dim vector per index, so everything downstream (the projection into
d_model, the structural-token embedding, masking, the transformer, the MLM head) is
identical whichever is used:

    CachedDomainEncoder   reads precomputed vectors from the .npz written by
                          scripts/precompute_esm_embeddings.py. ESM never runs during
                          training, so this is much the fastest and allows large
                          batches, but no gradient can reach ESM.
    LiveESMDomainEncoder  runs ESM-2 in the training graph, so its weights (or adapters
                          on them) can be trained. Only the UNIQUE sequences of a batch
                          are encoded, and masked positions are never encoded at all
                          (their sequence must be hidden anyway, see DomainEmbedding),
                          which is both the leak fix and a real speedup.

Tuning strategies (--esm_tuning)
--------------------------------
    frozen      ESM fixed, only the projection into d_model is trained. Baseline.
    layer_mix   ESM fixed, but a learned softmax-weighted sum over ALL layer outputs
                replaces "take the last layer". Costs n_layers scalars. For protein LMs
                the most useful layer for a downstream task is often a middle one, and
                the final layer is partly specialized for ESM's own MLM objective, so
                this tends to recover much of what fine-tuning buys at almost no cost.
    bitfit      Only the bias terms of ESM are trained (~0.1% of its parameters).
    ia3         Learned rescaling vectors on the attention keys and values and on the
                feed-forward activation of every layer ((IA)^3). Fewer parameters than
                LoRA; usually stronger when the gradient signal is weak.
    lora        Low-rank adapters on the attention projections, via peft. peft is
                imported only for this arm, so it stays an optional dependency.
    top_n       The top --esm_trainable_layers transformer blocks are unfrozen, the
                rest stays fixed. The honest baseline the adapter arms have to beat.
    full        Every ESM parameter is trained.
Only frozen and layer_mix can run from the cache; the rest need the live encoder,
because they put ESM in the gradient path (see check_tuning_mode).

bitfit, ia3 and lora put trainable parameters in every block by default, so the
activations of the WHOLE stack have to be kept for the backward pass and they are no
cheaper in memory than full fine-tuning -- which is where the CUDA out-of-memory errors
on the larger checkpoints come from. --esm_trainable_layers N restricts all three (as it
already did top_n) to the top N blocks: with nothing trainable below block n_layers - N,
autograd stores no activations for the blocks underneath and their backward pass never
runs, so peak memory falls to about that of top_n with the same N while the adapters
still cover the layers that matter most downstream. N <= 0 keeps the old whole-stack
behaviour for these three arms.

The gradient reaching ESM here is faint -- it travels back through a mean-pool over
residues, a linear projection, the BGC transformer and a BGC-level MLM objective -- so
the cheap arms are expected to be competitive with the expensive ones. ESM should also
be given its own, much smaller learning rate than the randomly-initialized BGC
transformer (--esm_lr).
"""

import os

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

# ESM-2 checkpoints on the HuggingFace hub. n_layers is the number of transformer
# blocks; hidden_size is the per-residue embedding width (esm_dim). Any other
# HuggingFace ESM id also works: pass it to --esm_model and the sizes are read from
# the loaded model's config instead of this table.
ESM_MODELS = {
    "esm2_t6_8M":    {"hf_id": "facebook/esm2_t6_8M_UR50D",    "n_layers": 6,  "hidden_size": 320},
    "esm2_t12_35M":  {"hf_id": "facebook/esm2_t12_35M_UR50D",  "n_layers": 12, "hidden_size": 480},
    "esm2_t30_150M": {"hf_id": "facebook/esm2_t30_150M_UR50D", "n_layers": 30, "hidden_size": 640},
    "esm2_t33_650M": {"hf_id": "facebook/esm2_t33_650M_UR50D", "n_layers": 33, "hidden_size": 1280},
    "esm2_t36_3B":   {"hf_id": "facebook/esm2_t36_3B_UR50D",   "n_layers": 36, "hidden_size": 2560},
}

DEFAULT_ESM_MODEL = "esm2_t6_8M"

# --esm_tuning arms. The two that keep ESM fixed can read the precomputed cache;
# the others need ESM in the gradient path, so they force the live encoder.
TUNING_STRATEGIES = ("frozen", "layer_mix", "bitfit", "ia3", "lora", "top_n", "full")
CACHEABLE_STRATEGIES = ("frozen", "layer_mix")

# How the per-residue outputs of ESM become one vector per domain
POOLING_MODES = ("mean", "cls", "max")

ESM_MODES = ("auto", "cached", "live")

# --esm_amp: the precision the ESM forward pass runs in on CUDA. ESM dominates the cost
# of a live step, so this is the cheapest large speedup available; bf16 is preferred
# where the GPU supports it because it has fp32's exponent range and so needs no loss
# scaling, while fp16 is the fallback for older cards (pre-Ampere).
AMP_MODES = ("off", "bf16", "fp16", "auto")


def resolve_esm_model(name):
    """
    (hf_id, info) for an --esm_model value: a key of ESM_MODELS (e.g. esm2_t6_8M) or any
    HuggingFace ESM id (e.g. facebook/esm2_t6_8M_UR50D). info holds n_layers and
    hidden_size for a known checkpoint and None for both otherwise, in which case they
    are read from the model config when it is loaded.
    """
    if name in ESM_MODELS:
        info = ESM_MODELS[name]
        return info["hf_id"], {"n_layers": info["n_layers"], "hidden_size": info["hidden_size"]}
    # An unknown name is passed to HuggingFace as-is, so new checkpoints need no edit here
    return name, {"n_layers": None, "hidden_size": None}


def resolve_amp_dtype(mode):
    """
    The torch dtype for the ESM forward pass from an --esm_amp value, or None for fp32.

    "auto" picks bf16 when the GPU supports it and fp16 otherwise, and falls back to
    fp32 (None) when there is no CUDA device at all, so the same command line works on a
    CPU box. The encoder also checks for CUDA before entering autocast, because autocast
    on CPU would be a slowdown rather than a speedup.
    """
    if mode not in AMP_MODES:
        raise ValueError(f"Unknown --esm_amp {mode!r}; expected one of {', '.join(AMP_MODES)}")
    if mode == "off":
        return None
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if not torch.cuda.is_available():
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def check_tuning_mode(tuning, mode):
    """
    Validates an (--esm_tuning, --esm_mode) pair and returns the mode to actually use,
    resolving "auto".

    frozen and layer_mix keep ESM fixed, so they can run from the precomputed cache;
    auto picks "cached" for them. Every other arm trains ESM or adapters on it, which
    requires it in the gradient path, so auto picks "live" and an explicit
    --esm_mode cached is an error rather than a silently ignored setting.
    """
    if tuning not in TUNING_STRATEGIES:
        raise ValueError(f"Unknown --esm_tuning {tuning!r}; expected one of {', '.join(TUNING_STRATEGIES)}")
    if mode not in ESM_MODES:
        raise ValueError(f"Unknown --esm_mode {mode!r}; expected one of {', '.join(ESM_MODES)}")
    cacheable = tuning in CACHEABLE_STRATEGIES
    if mode == "auto":
        return "cached" if cacheable else "live"
    if mode == "cached" and not cacheable:
        raise ValueError(
            f"--esm_tuning {tuning} trains ESM (or adapters on it), so ESM has to run inside the "
            "training graph, but --esm_mode cached reads fixed precomputed vectors and no gradient "
            f"can reach ESM through them. Use --esm_mode live (or auto), or one of "
            f"{', '.join(CACHEABLE_STRATEGIES)} for a cached run.")
    return mode


# ---------------------------------------------------------------------------
# Residue pooling
# ---------------------------------------------------------------------------

def pool_residues(hidden, attention_mask, pooling="mean", skip_special=True):
    """
    One vector per sequence from ESM's per-residue outputs.

    hidden: (n_seqs, n_tokens, esm_dim); attention_mask: (n_seqs, n_tokens), 1 on real
    tokens. ESM's tokenizer wraps each sequence in <cls> ... <eos>, so with
    skip_special those two positions are dropped before pooling ("mean" over the amino
    acids only). "cls" instead returns the <cls> position, ESM's own sequence summary.

    A sequence left with no residues (an empty input) pools to zeros rather than NaN.
    """
    if pooling not in POOLING_MODES:
        raise ValueError(f"Unknown pooling {pooling!r}; expected one of {', '.join(POOLING_MODES)}")
    if pooling == "cls":
        return hidden[:, 0]

    mask = attention_mask.to(hidden.dtype).clone()
    if skip_special:
        mask[:, 0] = 0  # <cls>
        # <eos> is the last real token of each sequence
        lengths = attention_mask.sum(dim=1).long()
        last = (lengths - 1).clamp(min=0)
        mask[torch.arange(mask.size(0), device=mask.device), last] = 0
    mask = mask.unsqueeze(-1)

    if pooling == "max":
        very_small = torch.finfo(hidden.dtype).min
        pooled = hidden.masked_fill(mask == 0, very_small).max(dim=1).values
        # a sequence with no residues would be filled with -inf-ish values
        return torch.where(mask.sum(dim=1) > 0, pooled, torch.zeros_like(pooled))
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


# ---------------------------------------------------------------------------
# Learned layer mix
# ---------------------------------------------------------------------------

class LayerMix(torch.nn.Module):
    """
    Learned softmax-weighted sum over the layer outputs of a frozen encoder (the scalar
    mix of Peters et al. 2018, "Deep contextualized word representations").

    Input (n_seqs, n_layers, esm_dim) -> output (n_seqs, esm_dim):
        sum_l softmax(weights)_l * hidden_l,  scaled by a learned gamma
    The weights start equal, so training begins at the plain mean of all layers, and
    gamma starts at 1. n_layers + 1 parameters in total.

    Worth its own arm because the layer that is most useful downstream is often not the
    last: ESM's final layer is partly specialized for its own masked-LM head, while
    middle layers tend to carry more transferable structure.
    """
    def __init__(self, n_layers):
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"LayerMix needs at least one layer, got {n_layers}")
        self.n_layers = n_layers
        self.weights = torch.nn.Parameter(torch.zeros(n_layers))  # softmax -> uniform
        self.gamma = torch.nn.Parameter(torch.ones(()))

    def forward(self, layer_hidden):
        if layer_hidden.size(1) != self.n_layers:
            raise ValueError(f"LayerMix was built for {self.n_layers} layers but got "
                             f"{layer_hidden.size(1)}")
        weights = torch.softmax(self.weights, dim=0).to(layer_hidden.dtype)
        return self.gamma.to(layer_hidden.dtype) * (layer_hidden * weights.view(1, -1, 1)).sum(dim=1)

    def layer_weights(self):
        """ The current softmax weights, for logging which layers the model settled on. """
        with torch.no_grad():
            return torch.softmax(self.weights, dim=0).detach().cpu().tolist()


# ---------------------------------------------------------------------------
# (IA)^3 rescaling
# ---------------------------------------------------------------------------

class IA3Linear(torch.nn.Module):
    """
    Wraps a frozen Linear and multiplies its output by a learned per-feature vector,
    initialized to ones so the wrapped module starts unchanged ((IA)^3, Liu et al. 2022,
    "Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context
    Learning"). out_features parameters per wrapped layer.
    """
    def __init__(self, base):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.ia3_scale = torch.nn.Parameter(torch.ones(base.out_features))

    def forward(self, x):
        return self.base(x) * self.ia3_scale.to(x.dtype)


# ---------------------------------------------------------------------------
# Applying a tuning strategy to a live ESM model
# ---------------------------------------------------------------------------

def load_esm_backbone(auto_model, hf_id):
    """
    Loads an ESM checkpoint WITHOUT the pooling head.

    AutoModel builds an EsmModel with add_pooling_layer=True by default, but the ESM-2
    checkpoints carry no pooler weights, so transformers randomly initializes
    pooler.dense and prints

        Some weights of EsmModel were not initialized from the model checkpoint ...
        and are newly initialized: ['pooler.dense.bias', 'pooler.dense.weight']
        You should probably TRAIN this model on a down-stream task ...

    Nothing here reads pooler_output -- a domain vector comes from pool_residues over
    last_hidden_state -- so the pooler is dead weight in the forward pass. Left in place
    it does real damage to --esm_tuning bitfit and full, which unfreeze by name: they
    would mark the randomly initialized pooler.dense.bias trainable even though no
    gradient can reach it, which inflates the reported trainable-parameter count, hands
    the optimizer a parameter whose .grad is always None, and makes DistributedDataParallel
    raise (it treats a parameter that requires grad but never receives one as an error
    unless find_unused_parameters is set).

    add_pooling_layer=False is the clean fix and also silences the warning. A checkpoint
    whose model class does not accept that argument falls back to dropping the pooler
    afterwards, which EsmModel.forward handles (it checks "self.pooler is not None").
    """
    try:
        return auto_model.from_pretrained(hf_id, add_pooling_layer=False)
    except TypeError:
        model = auto_model.from_pretrained(hf_id)
        if getattr(model, "pooler", None) is not None:
            model.pooler = None
        return model


def _esm_encoder_module(esm_model):
    """
    The encoder stack of a HuggingFace ESM model.

    Where it sits depends on how the checkpoint was loaded: AutoModel gives an EsmModel,
    whose stack is at .encoder, while the task heads (EsmForMaskedLM and friends) wrap one
    and put it at .esm.encoder. Both are accepted so a caller can hand over either.
    """
    if hasattr(esm_model, "encoder"):
        return esm_model.encoder
    if hasattr(esm_model, "esm"):
        return esm_model.esm.encoder
    raise AttributeError(
        f"{type(esm_model).__name__} has neither .encoder nor .esm.encoder, so its transformer "
        "blocks cannot be found. --esm_tuning top_n and ia3 need them; use frozen, bitfit, lora "
        "or full with this model.")


def _esm_layers(esm_model):
    """ The transformer blocks of a HuggingFace ESM model, input layer first. """
    return _esm_encoder_module(esm_model).layer


def _set_requires_grad(module, value):
    for param in module.parameters():
        param.requires_grad = value


def _top_layer_indices(esm_model, trainable_layers):
    """
    The indices of the top --esm_trainable_layers transformer blocks, for the arms that
    can be restricted to part of the stack (bitfit, ia3, lora), together with the total
    number of blocks.

    trainable_layers <= 0 means "the whole stack", which is the behaviour these arms had
    before the restriction existed, so an existing command line is unchanged. It returns
    (None, None) rather than every index, because bitfit and lora can work on a model
    whose block list _esm_layers cannot find, and only the restricted path actually needs
    it. A positive value keeps only the top N blocks, which is what makes these arms fit
    in memory on a large checkpoint: a block below the lowest trainable parameter has
    nothing that needs a gradient, so autograd stores no activations for it and its
    backward pass never runs. With N small, the memory cost of bitfit/ia3/lora drops to
    roughly that of --esm_tuning top_n with the same N.
    """
    if trainable_layers is None or trainable_layers <= 0:
        return None, None
    n_layers = len(_esm_layers(esm_model))
    if trainable_layers > n_layers:
        raise ValueError(f"--esm_trainable_layers {trainable_layers} but this ESM model has "
                         f"only {n_layers} transformer blocks")
    return list(range(n_layers - trainable_layers, n_layers)), n_layers


def _layer_scope_note(indices, n_layers):
    """ The " (top N of M blocks)" suffix the descriptions carry when restricted. """
    if indices is None:
        return ""
    return f" (top {len(indices)} of {n_layers} blocks, {indices[0]}-{indices[-1]})"


def apply_tuning_strategy(esm_model, tuning, trainable_layers=0, lora_rank=8,
                          lora_alpha=16, lora_dropout=0.05):
    """
    Freezes or unfreezes parts of a live HuggingFace ESM model according to --esm_tuning
    and returns (model, description). The model is returned because the lora arm wraps it
    in a peft model rather than editing it in place.

    Every arm starts from "all of ESM frozen" and then opens up only what it needs, so
    the arms differ in exactly one respect and stay comparable. layer_mix adds nothing
    here: its parameters live in the LayerMix module on the encoder, not in ESM.

    --esm_trainable_layers restricts top_n, bitfit, ia3 and lora to the top N transformer
    blocks (0, the default, means the whole stack for the three adapter arms and nothing
    at all for top_n). Touching only the top of the stack is the fix for the CUDA
    out-of-memory errors these arms otherwise hit on a large checkpoint, because the
    blocks below the lowest trainable parameter then need no stored activations.
    """
    _set_requires_grad(esm_model, False)

    if tuning in ("frozen", "layer_mix"):
        return esm_model, "ESM fully frozen"

    if tuning == "full":
        _set_requires_grad(esm_model, True)
        return esm_model, "every ESM parameter trainable"

    if tuning == "top_n":
        layers = _esm_layers(esm_model)
        if trainable_layers < 0:  # -1 and below: the whole stack
            trainable_layers = len(layers)
        if trainable_layers > len(layers):
            raise ValueError(f"--esm_trainable_layers {trainable_layers} but this ESM model has "
                             f"only {len(layers)} transformer blocks")
        if trainable_layers == 0:
            return esm_model, "ESM fully frozen (--esm_trainable_layers 0)"
        for layer in layers[len(layers) - trainable_layers:]:
            _set_requires_grad(layer, True)
        # the final LayerNorm sits after the blocks and is part of their output
        final_norm = getattr(_esm_encoder_module(esm_model), "emb_layer_norm_after", None)
        if final_norm is not None:
            _set_requires_grad(final_norm, True)
        return esm_model, (f"top {trainable_layers} of {len(layers)} ESM transformer blocks "
                           "trainable (+ the final LayerNorm)")

    if tuning == "bitfit":
        indices, n_layers = _top_layer_indices(esm_model, trainable_layers)
        if indices is None:
            # The whole stack, embedding biases included. The pooling head is excluded:
            # nothing here reads pooler_output, so its bias could never receive a
            # gradient, and on an ESM-2 checkpoint it is randomly initialized anyway
            # (see load_esm_backbone, which normally removes it before we get here).
            named = ((name, param) for name, param in esm_model.named_parameters()
                     if not name.startswith("pooler.") and ".pooler." not in name)
        else:
            # only the selected blocks; everything outside them stays frozen, which is
            # what keeps the lower blocks out of the autograd graph
            layers = _esm_layers(esm_model)
            named = ((f"layer.{i}.{name}", param)
                     for i in indices for name, param in layers[i].named_parameters())
        n_biases = 0
        for name, param in named:
            if name.endswith("bias"):
                param.requires_grad = True
                n_biases += param.numel()
        if n_biases == 0:
            raise ValueError("--esm_tuning bitfit found no bias parameters in the ESM model")
        return esm_model, (f"BitFit: {n_biases} bias parameters trainable, all weights frozen"
                           + _layer_scope_note(indices, n_layers))

    if tuning == "ia3":
        indices, n_layers = _top_layer_indices(esm_model, trainable_layers)
        layers = _esm_layers(esm_model)
        n_wrapped = 0
        for i in (range(len(layers)) if indices is None else indices):
            layer = layers[i]
            attention = layer.attention.self
            attention.key = IA3Linear(attention.key)
            attention.value = IA3Linear(attention.value)
            layer.intermediate.dense = IA3Linear(layer.intermediate.dense)
            n_wrapped += 3
        # the scales were created after the global freeze, so they are already trainable
        return esm_model, (f"(IA)^3: learned rescaling on {n_wrapped} projections "
                           "(keys, values, FFN)" + _layer_scope_note(indices, n_layers))

    if tuning == "lora":
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as e:
            raise ImportError(
                "--esm_tuning lora needs the peft package (pip install peft). It is imported "
                "only for this arm, so the other --esm_tuning values do not require it."
            ) from e
        indices, n_layers = _top_layer_indices(esm_model, trainable_layers)
        extra = {}
        if indices is not None:
            # peft reads the block index out of the module path, which for ESM is
            # ...encoder.layer.<i>.attention.self.query, so the pattern is "layer"
            extra = {"layers_to_transform": indices, "layers_pattern": "layer"}
        config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["query", "key", "value"],
            # ESM is used here as a feature extractor, not for any of peft's task types
            task_type=None,
            **extra,
        )
        esm_model = get_peft_model(esm_model, config)
        return esm_model, (f"LoRA adapters (rank {lora_rank}, alpha {lora_alpha}, dropout "
                           f"{lora_dropout}) on the attention query/key/value projections"
                           + _layer_scope_note(indices, n_layers))

    raise ValueError(f"Unknown --esm_tuning {tuning!r}")


def count_trainable(module):
    """ (trainable, total) parameter counts of a module. """
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

class TokenTable:
    """
    The token ids of every unique domain sequence, in one flat array.

    table[i] is the ids of sequence i as a numpy array, so len() and torch.tensor() work
    on it exactly as they did on the plain lists this replaces. A real database holds
    ~700k sequences of ~160 residues; as Python lists of ints that is roughly a gigabyte
    of per-object overhead, against ~120 MB flat.

    The dtype is the smallest that fits the tokenizer's vocabulary, which for ESM (33
    tokens) is uint8.
    """
    def __init__(self, rows, vocab_size=None):
        lengths = np.fromiter((len(row) for row in rows), dtype=np.int64, count=len(rows))
        self.offsets = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(lengths, out=self.offsets[1:])
        flat = np.empty(int(self.offsets[-1]), dtype=np.int64)
        for row, start, end in zip(rows, self.offsets[:-1], self.offsets[1:]):
            flat[start:end] = row
        highest = int(flat.max()) if flat.size else 0
        if vocab_size is not None:
            highest = max(highest, int(vocab_size) - 1)
        self.flat = flat.astype(np.uint8 if highest < 256 else np.int32)

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.flat[self.offsets[i]:self.offsets[i + 1]]

    def nbytes(self):
        return self.flat.nbytes + self.offsets.nbytes


class DomainEncoderBase(torch.nn.Module):
    """
    Turns indices into the table of unique domain sequences into one esm_dim vector each.

    Subclasses implement encode_unique(indices) -> (len(indices), esm_dim). The indices
    are always a 1D LongTensor of DISTINCT, valid rows (no -1): DomainEmbedding does the
    deduplication and the scattering, so a subclass never has to.

    esm_dim is the width the projection into d_model expects, and n_sequences the number
    of rows the indices may address.
    """
    def __init__(self, esm_dim, n_sequences):
        super().__init__()
        self.esm_dim = esm_dim
        self.n_sequences = n_sequences

    def encode_unique(self, indices):
        raise NotImplementedError


class CachedDomainEncoder(DomainEncoderBase):
    """
    Looks up precomputed ESM vectors, written by scripts/precompute_esm_embeddings.py.

    table: (n_sequences, n_stored_layers, esm_dim) float. It is registered as a
    non-persistent buffer, so it moves to the GPU with the model but is NOT written into
    the model's state_dict: the cache can be hundreds of MB and is reproducible from the
    database, so saving a copy inside every checkpoint would be wasteful.

    With a LayerMix the stored layers are combined by learned weights; otherwise the
    cache must hold exactly one layer per sequence and that layer is returned as is.
    ESM itself never runs, so nothing here carries a gradient into ESM -- only the mix
    weights (and the projection outside this module) are trained.
    """
    def __init__(self, table, layer_mix=False, device=None):
        table = torch.as_tensor(np.asarray(table), dtype=torch.float32)
        if table.ndim == 2:  # (n_sequences, esm_dim): a single stored layer
            table = table.unsqueeze(1)
        if table.ndim != 3:
            raise ValueError(f"Embedding cache must be (n_sequences, n_layers, esm_dim) or "
                             f"(n_sequences, esm_dim), got shape {tuple(table.shape)}")
        super().__init__(esm_dim=table.shape[2], n_sequences=table.shape[0])
        n_stored = table.shape[1]
        if layer_mix:
            self.layer_mix = LayerMix(n_stored)
        else:
            if n_stored != 1:
                raise ValueError(
                    f"The embedding cache holds {n_stored} layers per sequence, but --esm_tuning is not "
                    "layer_mix, so only one layer can be used. Either run with --esm_tuning layer_mix, "
                    "or rebuild the cache with --esm_layers last.")
            self.layer_mix = None
        if device is not None:
            table = table.to(device)
        self.register_buffer("table", table, persistent=False)

    def encode_unique(self, indices):
        layers = self.table.index_select(0, indices)  # (n, n_stored_layers, esm_dim)
        if self.layer_mix is not None:
            return self.layer_mix(layers)
        return layers[:, 0]


class LiveESMDomainEncoder(DomainEncoderBase):
    """
    Runs ESM-2 inside the training graph, so its weights (or adapters on them) can be
    trained; see apply_tuning_strategy for what each --esm_tuning arm unfreezes.

    sequences: the amino acid sequence of every unique domain, in the order the indices
    address (src.data.loading.load_domain_sequences). Only the sequences a batch
    actually asks for are tokenized and encoded, and DomainEmbedding never asks for a
    masked position's sequence, so the cost scales with the distinct unmasked domains of
    the batch rather than with the vocabulary.

    When nothing in ESM is trainable the forward pass runs under torch.no_grad(), which
    makes "--esm_mode live --esm_tuning frozen" a useful correctness check against a
    cached run: the two must produce the same embeddings.
    """
    def __init__(self, sequences, model_name=DEFAULT_ESM_MODEL, tuning="frozen",
                 trainable_layers=0, pooling="mean", max_length=1024,
                 lora_rank=8, lora_alpha=16, lora_dropout=0.05, batch_size=64,
                 amp_dtype=None, sort_by_length=True):
        try:
            from transformers import AutoTokenizer, AutoModel
        except ImportError as e:
            raise ImportError(
                "The live ESM encoder needs the transformers package (pip install transformers)."
            ) from e

        # Loaded into locals first: torch.nn.Module forbids attribute assignment before
        # super().__init__(), and esm_dim is only known once the config is read
        hf_id, _ = resolve_esm_model(model_name)
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        esm_model = load_esm_backbone(AutoModel, hf_id)
        hidden_size = esm_model.config.hidden_size

        super().__init__(esm_dim=hidden_size, n_sequences=len(sequences))
        self.sequences = list(sequences)
        self.model_name = model_name
        self.hf_id = hf_id
        self.tuning = tuning
        self.pooling = pooling
        self.max_length = max_length
        self.encode_batch_size = batch_size
        self.tokenizer = tokenizer
        self.amp_dtype = amp_dtype
        self.sort_by_length = sort_by_length
        # Token ids of every sequence, built once. ESM ships only a slow pure-Python
        # tokenizer (there is no EsmTokenizerFast), so re-tokenizing the thousands of
        # sequences a batch asks for on every single step was a large, entirely wasted
        # CPU cost blocking the GPU: the ids of a sequence never change. Stored as plain
        # lists of ints and padded per chunk in _run_esm.
        self.token_ids = self._tokenize_all()
        self.pad_token_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                             else 0)

        self.esm, description = apply_tuning_strategy(
            esm_model, tuning, trainable_layers=trainable_layers,
            lora_rank=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        trainable, total = count_trainable(self.esm)
        print(f"ESM {hf_id}: {description}; {trainable} of {total} parameters trainable "
              f"({100.0 * trainable / max(total, 1):.3f}%)", flush=True)
        precision = "fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", "")
        print(f"ESM forward: {precision}, chunks of {batch_size} sequences"
              f"{', sorted by length' if sort_by_length else ''}, "
              f"{len(self.token_ids)} sequences tokenized once at startup "
              f"({self.token_ids.nbytes() / 1e6:.0f} MB of token ids)", flush=True)

        self.layer_mix = LayerMix(esm_model.config.num_hidden_layers + 1) if tuning == "layer_mix" else None
        # Nothing in ESM needs a gradient: skip building the graph through it entirely
        self.esm_frozen = trainable == 0

    def _tokenize_all(self):
        """
        Token ids of every unique domain sequence, tokenized once at construction.

        Truncation to --esm_max_length is applied here, so it costs nothing per step.
        The tokenizer is called in blocks rather than one sequence at a time only to keep
        its Python overhead down.

        The ids are returned as a TokenTable, which keeps them in ONE flat numpy array
        with an offset per sequence rather than as a list of Python int lists. A real
        database has on the order of 700k unique domain sequences at ~160 residues, where
        a list of lists costs about a gigabyte of RAM in list and int-object overhead,
        while the flat array is ~120 MB (the ESM vocabulary is far under 256 tokens, so
        each id fits in a uint8) and slices faster.
        """
        rows = []
        block = 1024
        for start in range(0, len(self.sequences), block):
            encoded = self.tokenizer(
                self.sequences[start:start + block],
                padding=False, truncation=True, max_length=self.max_length)
            rows.extend(encoded["input_ids"])
        return TokenTable(rows, vocab_size=len(self.tokenizer))

    def _run_esm(self, rows):
        """
        Pooled ESM output of a list of token-id rows, in the order given.

        The rows are padded here to the longest in this chunk, which is why encode_unique
        groups sequences of similar length together.

        When nothing inside ESM is trainable its forward pass runs under torch.no_grad(),
        which saves building a graph through it. The pooling and the layer mix are
        deliberately left OUTSIDE that block: the mix weights are trainable even when ESM
        is frozen (that is the whole of --esm_tuning layer_mix), and running them inside
        no_grad would silently detach them and train nothing. Hidden states coming out of
        a no_grad block are plain leaves, so the mix applied afterwards still gets its
        gradient.

        The ESM forward also runs under autocast when --esm_amp asked for it. ESM is by
        far the heaviest part of a live step, and bf16/fp16 roughly halves both its time
        and its activation memory. The pooling and the mix stay in fp32, outside the
        autocast block, because a mean over residues in low precision is where the error
        would actually show.
        """
        device = next(self.parameters()).device
        width = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            input_ids[i, :len(row)] = torch.as_tensor(np.asarray(row, dtype=np.int64))
            attention_mask[i, :len(row)] = 1
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        want_layers = self.layer_mix is not None

        def forward():
            if self.amp_dtype is not None and device.type == "cuda":
                with torch.autocast("cuda", dtype=self.amp_dtype):
                    return self.esm(input_ids=input_ids, attention_mask=attention_mask,
                                    output_hidden_states=want_layers)
            return self.esm(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=want_layers)

        if self.esm_frozen:
            with torch.no_grad():
                output = forward()
        else:
            output = forward()

        if want_layers:
            # hidden_states is the embedding output followed by every layer's output
            layers = torch.stack([
                pool_residues(hidden.float(), attention_mask, self.pooling)
                for hidden in output.hidden_states], dim=1)
            return self.layer_mix(layers)
        return pool_residues(output.last_hidden_state.float(), attention_mask, self.pooling)

    def encode_unique(self, indices):
        order = [int(i) for i in indices.detach().cpu()]
        if not order:
            device = next(self.parameters()).device
            return torch.zeros((0, self.esm_dim), device=device)
        rows = [self.token_ids[i] for i in order]

        # A long sequence in a chunk pads every other sequence in it up to its length, so
        # the encoding is done in fixed-size chunks rather than all at once. The indices
        # arrive sorted by sequence id, which is unrelated to length, so a single long
        # domain used to inflate a whole chunk of short ones. Sorting by length first
        # puts similar lengths together and cuts the padded tokens ESM is asked to
        # process -- typically a large fraction of them, at no cost in accuracy, since
        # each sequence is padded and pooled independently. The results are scattered
        # back into the requested order before returning, which encode_unique's contract
        # requires.
        if self.sort_by_length and len(rows) > self.encode_batch_size:
            positions = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        else:
            positions = list(range(len(rows)))

        pooled = torch.cat([
            self._run_esm([rows[i] for i in positions[start:start + self.encode_batch_size]])
            for start in range(0, len(positions), self.encode_batch_size)], dim=0)

        if positions != list(range(len(rows))):
            inverse = torch.empty(len(positions), dtype=torch.long, device=pooled.device)
            inverse[torch.tensor(positions, device=pooled.device)] = torch.arange(
                len(positions), device=pooled.device)
            pooled = pooled.index_select(0, inverse)
        return pooled


# ---------------------------------------------------------------------------
# The embedding layer that replaces MLMEmbedding
# ---------------------------------------------------------------------------

# domain_index value meaning "this position has no domain sequence": a special token
# (PAD/CLS/SEP/MASK/UNK), a structural token, a domain whose sequence is unknown, or a
# position whose sequence has been hidden by masking.
NO_SEQUENCE = -1


class DomainEmbedding(torch.nn.Module):
    """
    Input embedding of the BGC transformer in Version 4, replacing MLMEmbedding's single
    learned token table.

    Each position gets its vector from one of two sources, chosen by domain_index:

        domain_index >= 0   a PFAM domain with a known sequence:
                            projection(encoder(sequence)) -- an ESM-2 encoding
        domain_index == -1  everything else: the special tokens PAD/CLS/SEP/MASK/UNK, the
                            structural tokens <gene>/<short-gap>/<long-gap>, a domain
                            whose sequence is missing from the database, and any position
                            whose sequence was hidden by masking. These come from
                            token_embedding, a small learned table over the vocabulary.

    The structural tokens therefore keep their own learned embedding -- a separate
    "embedding model" from ESM -- but it is trained into the same d_model space as the
    projected sequences and goes through the same LayerNorm, so a structural token and a
    domain are directly comparable to the attention layers.

    Masking and the leak
    --------------------
    The MLM target is the PFAM identity of a masked token. The ESM encoding of that same
    domain's sequence determines its PFAM almost exactly, so leaving the sequence in
    place at a masked position would let the model read off the answer instead of
    inferring it from the rest of the cluster, and the MLM loss would fall without
    anything being learned about BGCs. The dataset therefore sets domain_index to -1
    wherever it writes MASK (see MLMTokenIdDataset.maskSequence), and this module simply
    honours that: a masked position falls back to the learned MASK embedding and its
    sequence is never even read. Because only the sequences a batch asks for are
    encoded, the live encoder also does strictly less work for it.

    Position information is not added here; it comes from the rotary position embedding
    (RoPE) applied to queries and keys in every attention layer.
    """
    def __init__(self, encoder, vocab_size, d_model, dropout=0.1, projection_hidden=0):
        super().__init__()
        self.encoder = encoder
        self.embed_size = d_model
        self.vocab_size = vocab_size
        # Learned embeddings for the special and structural tokens (and, as a fallback,
        # for a domain whose sequence the database does not have). PAD is fixed at zero.
        self.token_embedding = torch.nn.Embedding(vocab_size, d_model, padding_idx=0)
        if projection_hidden:
            self.projection = torch.nn.Sequential(
                torch.nn.Linear(encoder.esm_dim, projection_hidden),
                torch.nn.GELU(),
                torch.nn.Linear(projection_hidden, d_model),
            )
        else:
            self.projection = torch.nn.Linear(encoder.esm_dim, d_model)
        # Puts the projected sequences and the learned token embeddings on one scale
        self.layernorm = torch.nn.LayerNorm(d_model)
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, tokens, domain_index=None):
        """
        tokens: (batch, seq_len) token indices.
        domain_index: (batch, seq_len) rows of the unique-sequence table, -1 where the
            position has no sequence. None means "no position has a sequence", which
            makes this module behave like the Version 3 learned-embedding layer; it is
            what the fine-tuning scripts pass before their datasets are updated.
        """
        embedded = self.token_embedding(tokens)

        if domain_index is not None:
            has_sequence = domain_index >= 0
            if bool(has_sequence.any()):
                wanted = domain_index[has_sequence]
                # One ESM call per DISTINCT sequence in the batch: a domain family that
                # occurs in many of the batch's clusters is encoded once
                unique, inverse = torch.unique(wanted, return_inverse=True)
                encoded = self.encoder.encode_unique(unique.to(torch.long))
                projected = self.projection(encoded.to(self.projection_dtype()))
                embedded = embedded.clone()
                embedded[has_sequence] = projected[inverse].to(embedded.dtype)

        return self.dropout(self.layernorm(embedded))

    def projection_dtype(self):
        first = self.projection[0] if isinstance(self.projection, torch.nn.Sequential) else self.projection
        return first.weight.dtype

    def esm_parameters(self):
        """
        The parameters of the ESM model itself, for giving them their own (much smaller)
        learning rate; empty for the cached encoder. The projection, the token
        embeddings and the LayerMix are NOT included: they are new, randomly initialized
        parameters and belong at the main learning rate.
        """
        if not isinstance(self.encoder, LiveESMDomainEncoder):
            return []
        mix_ids = set()
        if self.encoder.layer_mix is not None:
            mix_ids = {id(p) for p in self.encoder.layer_mix.parameters()}
        return [p for p in self.encoder.esm.parameters() if p.requires_grad and id(p) not in mix_ids]


# ---------------------------------------------------------------------------
# Embedding cache file
# ---------------------------------------------------------------------------

CACHE_VERSION = 1


def save_embedding_cache(path, seq_hashes, embeddings, model_name, pooling, layers):
    """
    Writes the precomputed domain embeddings read by CachedDomainEncoder.

    seq_hashes: the seq_hash of every row, in order (the order load_domain_sequences
    returns, so the indices in the dataset address the same rows).
    embeddings: (n_sequences, n_layers, esm_dim) float32; stored as float16, which
    halves the file and is well inside the precision a learned projection needs.
    layers: the ESM layer index of each stored layer (0 is the embedding output).
    """
    np.savez_compressed(
        path,
        version=np.array(CACHE_VERSION),
        embeddings=np.asarray(embeddings, dtype=np.float16),
        seq_hashes=np.asarray(seq_hashes, dtype=object),
        model_name=np.array(str(model_name)),
        pooling=np.array(str(pooling)),
        layers=np.asarray(layers, dtype=np.int32),
    )


def load_embedding_cache(path, seq_hashes=None):
    """
    Reads an embedding cache written by save_embedding_cache.

    When seq_hashes is given (the order the database produced, from
    load_domain_sequences) the cache is checked against it and, if it holds the same
    sequences in a different order, reordered to match. A cache missing any of them is an
    error: a domain would otherwise silently lose its sequence.

    Returns (embeddings (n_sequences, n_layers, esm_dim) float32, metadata dict).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"ESM embedding cache not found: {path}. Build it with "
            "scripts/precompute_esm_embeddings.py, or run with --esm_mode live.")
    with np.load(path, allow_pickle=True) as cache:
        embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        cached_hashes = [str(h) for h in cache["seq_hashes"]]
        metadata = {
            "version": int(cache["version"]),
            "model_name": str(cache["model_name"]),
            "pooling": str(cache["pooling"]),
            "layers": [int(layer) for layer in cache["layers"]],
        }
    if embeddings.ndim == 2:
        embeddings = embeddings[:, None, :]
    if len(cached_hashes) != embeddings.shape[0]:
        raise ValueError(f"{path}: {len(cached_hashes)} seq_hashes but {embeddings.shape[0]} embedding rows")

    if seq_hashes is not None and list(seq_hashes) != cached_hashes:
        position = {h: i for i, h in enumerate(cached_hashes)}
        missing = [h for h in seq_hashes if h not in position]
        if missing:
            raise ValueError(
                f"{path} is missing embeddings for {len(missing)} of the {len(seq_hashes)} domain "
                f"sequences in the database (first: {missing[0]}). It was probably built from a "
                "different database; rebuild it with scripts/precompute_esm_embeddings.py.")
        embeddings = embeddings[[position[h] for h in seq_hashes]]
        metadata["reordered"] = True

    return embeddings, metadata


def build_domain_encoder(args, sequences, seq_hashes, cache_path=None):
    """
    The DomainEncoder a run should use, from the resolved --esm_* settings.

    args is a dict with the keys esm_model, esm_tuning, esm_mode, esm_trainable_layers,
    esm_pooling, esm_cache, esm_max_length, esm_encode_batch_size and the LoRA settings
    (see src.utils.arg_parse). The mode is resolved and validated by check_tuning_mode,
    so an arm that trains ESM can never be paired with the fixed cache.
    """
    tuning = args.get("esm_tuning", "frozen")
    mode = check_tuning_mode(tuning, args.get("esm_mode", "auto"))

    if mode == "cached":
        path = cache_path or args.get("esm_cache")
        if not path:
            raise ValueError("--esm_mode cached needs --esm_cache <file>, the .npz written by "
                             "scripts/precompute_esm_embeddings.py")
        embeddings, metadata = load_embedding_cache(path, seq_hashes)
        print(f"ESM embedding cache {path}: {embeddings.shape[0]} sequences, "
              f"{embeddings.shape[1]} layer(s) of width {embeddings.shape[2]}, "
              f"model {metadata['model_name']}, pooling {metadata['pooling']}", flush=True)
        if metadata["model_name"] != args.get("esm_model", DEFAULT_ESM_MODEL):
            print(f"Warning: the cache was built with --esm_model {metadata['model_name']} but this run "
                  f"was given {args.get('esm_model')}. The cached vectors are used as they are.", flush=True)
        return CachedDomainEncoder(embeddings, layer_mix=(tuning == "layer_mix"))

    return LiveESMDomainEncoder(
        sequences,
        model_name=args.get("esm_model", DEFAULT_ESM_MODEL),
        tuning=tuning,
        trainable_layers=args.get("esm_trainable_layers", 0),
        pooling=args.get("esm_pooling", "mean"),
        max_length=args.get("esm_max_length", 1024),
        lora_rank=args.get("lora_rank", 8),
        lora_alpha=args.get("lora_alpha", 16),
        lora_dropout=args.get("lora_dropout", 0.05),
        batch_size=args.get("esm_encode_batch_size", 64),
        amp_dtype=resolve_amp_dtype(args.get("esm_amp", "off")),
        sort_by_length=not args.get("esm_no_length_sort", False),
    )
