"""
Central script for all CLI argument parsing
"""

import argparse
import sys


# Central argument definitions (do not use arguments that contain '-')
ARGUMENT_MAP = {
    # Core Transformer model arguments
    "model_name":           {"type": str, "help": "Name of the model"},
    "unknown_threshold":    {"type": int, "help": "Threshold for unknown tokens"},
    "max_bgc_length":       {"type": int, "help": "Maximum BGC length"},
    "d_model":              {"type": int, "help": "Dimension of model (e.g. 512, 128)"},
    "n_layers":             {"type": int, "help": "Number of layers (e.g. 6)"},
    "heads":                {"type": int, "help": "Number of attention heads (e.g. 8)"},
    "dropout":              {"type": float, "help": "Dropout rate (e.g. 0.1)"},
    "batch_size":           {"type": int, "help": "Batch size"},
    "data_set":             {"type": str, "help": "Path to dataset file with features (SQLite database from bgc_reprocessing.py for the database-based scripts)"},
    "training_datasets_file": {"type": str, "help": "Path to SQLite database created by bgc_reprocessing.py"},
    
    # Inference/Similarity arguments
    "model_param_file":     {"help": "Path to model parameter file"},
    "infile":               {"type": str, "help": "List of BGC ids for which to calculate similarity"},
    "token_path":           {"type": str, "help": "Path to directory with tokens"},
    "outfile":              {"type": str, "help": "Outfile name for ranking"},
    "smiles":               {"type": str, "help": "Smiles for molecule to search for"},
    
    # Metric/Regression task arguments
    "fp_file":              {"type": str, "help": "File containing fingerprints for BGC"},
    "regression_file":      {"type": str, "help": "File containing classifications/regression values for BGC"},
    "classification_file":  {"type": str, "help": "File containing classifications for BGCs"},
    "task_file":            {"type": str, "help": "CSV listing the fine-tuning tasks: columns label_file,task_type (regression, multilabel or multiclass), optionally task_name, weight and use_pos_weights"},
    "comparison_set":       {"type": str, "help": "File with molecule fp links to rank"},
    "output_index":         {"type": int, "help": "Output index"},
    
    # Visualization arguments
    "gbk":                  {"help": "Input GenBank file"},
    "acc":                  {"help": "BGC-MLM accuracy file"},
    "score":                {"help": "BGC-MLM score file"},
    
    # Optional arguments
    "seed":                 {"type": int, "default": 0, "help": "Random seed"},
    "thread_count":         {"type": int, "default": 8, "help": "Number of CPU threads for torch"},
    "num_workers":          {"type": int, "default": None, "help": "DataLoader worker processes (default: automatic, up to 4)"},
    "eval_split":           {"type": str, "default": "all", "choices": ["all", "val", "train"],
                             "help": "BGCs to evaluate: all, or the val/train split made by run_pretraining.py"},
    "token_list_file":      {"type": str, "default": None, "help": "Token list file (default: token_list_<unknown_threshold>_<max_bgc_length>.txt)"},
    "max_bgcs":             {"type": int, "default": None, "help": "Evaluate a random subset of this many BGCs"},
    "log_freq":             {"type": int, "default": 100, "help": "Print training loss every N batches"},
    "model_output":         {"type": str, "help": "Output name for classifier"},
    "epochs":               {"type": int, "default": 50, "help": "Number of epochs"},
    "train_fraction":       {"type": float, "default": 0.9, "help": "Fraction to use for training"},
    "fp_size":              {"type": int, "default": 8192, "help": "Fingerprint size"},
    "loss_type":            {"type": str, "default": "correlation", "help": "Loss type"},
    "freeze":               {"type": int, "default": 1, "help": "Layers to freeze"},
    "fp_type":              {"type": str, "default": "morgan", "help": "Fingerprint type"},
    "num_tasks":            {"type": int, "default": 40, "help": "Number of tasks being predicted"},
    "output":               {"help": "Output HTML file", "default": "bgc_visualization.html"},
    "evaluate_only":        {"action": "store_true", "help": "Skip training and run evaluation"},
    "from_scratch":         {"action": "store_true", "help": "Train from scratch instead of loading pretrained"},
    "use_pos_weights":      {"type": int, "default": 1, "help": "If 0, set all positive-class weights to 1 (original default: 1 = use weights). For run_multitask.py this is the default for every classification task, which the use_pos_weights column of the task file can override per task"},
    "write_metrics":        {"type": int, "default": 1, "help": "If 0, do not compute metrics after training"},
    "bgc_list":             {"type": str, "default": None, "help": "Optional file with one BGC ID per line; only these BGCs are used"},
    "lr":                   {"type": float, "default": None,
                             "help": "Peak learning rate, reached at the end of warmup (then cosine decay to 0). "
                                     "Default: 5e-4 for pretraining; for fine-tuning 1e-3 with --freeze 1 "
                                     "(head only), 5e-5 with --freeze 0, 1e-4 with --from_scratch"},
    "warmup_fraction":      {"type": float, "default": 0.06,
                             "help": "Fraction of all training steps used for linear learning-rate warmup (default 0.06)"},
    "shared_hidden_layers": {"type": int, "default": 1,
                             "help": "Multitask: hidden layers (Linear + ReLU) shared by every task, between the "
                                     "encoder and the per-task heads (default 1; 0 removes the shared part so each "
                                     "head sits directly on the pooled encoder output)"},
    "head_hidden_layers":   {"type": int, "default": 1,
                             "help": "Multitask: hidden layers (Linear + ReLU) in each task's prediction head, "
                                     "before that head's output layer (default 1; 0 makes each head a single "
                                     "linear layer)"},
    "save_best":            {"type": int, "default": 1,
                             "help": "If 1 (default), end training on the weights from the epoch with "
                                     "the lowest (total) validation loss instead of the last epoch's; 0 keeps the "
                                     "last epoch (the behaviour before this flag). The metrics and predictions "
                                     "files are written from the weights that are kept"},
    "reverse_prob":         {"type": float, "default": 0.5,
                             "help": "Probability of reversing a training BGC's token order (data augmentation: "
                                     "a BGC read in either direction makes the same product; the structural "
                                     "tokens <gene>/<short-gap>/<long-gap> describe symmetric relations between "
                                     "neighbouring domains, so only the span between CLS and SEP is reversed). "
                                     "Default 0.5; 0 disables the augmentation. Validation and test are never "
                                     "reversed"},
    "eval_minimal_output":  {"type": int, "default": 1, "help": "With --evaluate_only: if 1 (default), only append to the summary metrics file(s) (no plots, per-run metrics or prediction CSVs); 0 writes them all"},

    # ESM protein language model embeddings (Version 4). --use_esm turns them on; without
    # it a run keeps the Version 3 learned token embeddings, one row per PFAM.
    "use_esm":              {"action": "store_true",
                             "help": "Embed each PFAM domain from the ESM-2 encoding of its own amino "
                                     "acid sequence instead of a learned per-PFAM row. Needs a database "
                                     "from bgc_reprocessing_sequences.py (DomainSequences/RegionDomains)"},
    "esm_model":            {"type": str, "default": "esm2_t6_8M",
                             "help": "ESM checkpoint: esm2_t6_8M (default), esm2_t12_35M, esm2_t30_150M, "
                                     "esm2_t33_650M, esm2_t36_3B, or any HuggingFace ESM id"},
    "esm_tuning":           {"type": str, "default": "frozen",
                             "choices": ["frozen", "layer_mix", "bitfit", "ia3", "lora", "top_n", "full"],
                             "help": "How much of ESM is trained: frozen (only the projection into "
                                     "d_model), layer_mix (frozen, plus learned softmax weights over all "
                                     "layer outputs), bitfit (bias terms only), ia3 (learned rescaling of "
                                     "keys/values/FFN), lora (low-rank adapters, needs peft), top_n (the "
                                     "top --esm_trainable_layers blocks), full (everything). bitfit, ia3 "
                                     "and lora can also be limited to the top --esm_trainable_layers "
                                     "blocks to cut memory. frozen and "
                                     "layer_mix can read the precomputed cache; the rest run ESM in the "
                                     "training graph"},
    "esm_mode":             {"type": str, "default": "auto", "choices": ["auto", "cached", "live"],
                             "help": "cached reads precomputed vectors from --esm_cache (fast, ESM never "
                                     "runs); live runs ESM in the training graph. auto (default) picks "
                                     "cached for --esm_tuning frozen/layer_mix and live otherwise. "
                                     "--esm_mode live --esm_tuning frozen checks the two agree"},
    "esm_cache":            {"type": str, "default": None,
                             "help": "The .npz written by scripts/precompute_esm_embeddings.py, used by "
                                     "--esm_mode cached"},
    "esm_trainable_layers": {"type": int, "default": 0,
                             "help": "How many of ESM's top transformer blocks the tuning touches. With "
                                     "--esm_tuning top_n: how many to unfreeze (0 freezes all, -1 "
                                     "unfreezes the whole stack). With bitfit/ia3/lora: restricts the "
                                     "adapters to the top N blocks, which cuts peak memory because the "
                                     "blocks below store no activations for the backward pass (0, the "
                                     "default, adapts the whole stack)"},
    "esm_pooling":          {"type": str, "default": "mean", "choices": ["mean", "cls", "max"],
                             "help": "How ESM's per-residue outputs become one vector per domain: mean "
                                     "(default, over the amino acids only), cls or max"},
    "esm_max_length":       {"type": int, "default": 1024,
                             "help": "Domain sequences longer than this are truncated (default 1024)"},
    "esm_encode_batch_size": {"type": int, "default": 64,
                             "help": "Unique sequences encoded per ESM forward pass in --esm_mode live "
                                     "(default 64)"},
    "esm_lr":               {"type": float, "default": None,
                             "help": "Peak learning rate for ESM's own parameters, which are pretrained "
                                     "and need a much smaller rate than the randomly initialized BGC "
                                     "transformer. Default: --lr / 10. The projection, the token "
                                     "embeddings and the layer-mix weights stay at --lr"},
    "projection_hidden":    {"type": int, "default": 0,
                             "help": "Width of a hidden layer in the ESM-to-d_model projection (0, the "
                                     "default, makes it a single linear layer)"},
    "esm_amp":              {"type": str, "default": "off", "choices": ["off", "bf16", "fp16", "auto"],
                             "help": "Precision of the ESM forward pass on CUDA. ESM dominates the cost "
                                     "of a live step, so bf16/fp16 roughly halves both step time and "
                                     "activation memory; pooling and the layer mix stay in fp32. auto "
                                     "picks bf16 where the GPU supports it, else fp16. Default off (fp32)"},
    "esm_no_length_sort":   {"action": "store_true",
                             "help": "Disable sorting the domain sequences of a batch by length before "
                                     "chunking them for ESM. Sorting (the default) puts similar lengths "
                                     "in a chunk so a single long domain no longer pads a whole chunk of "
                                     "short ones; results are returned in the requested order either way"},
    "lora_rank":            {"type": int, "default": 8, "help": "With --esm_tuning lora: adapter rank (default 8)"},
    "lora_alpha":           {"type": int, "default": 16, "help": "With --esm_tuning lora: adapter alpha (default 16)"},
    "lora_dropout":         {"type": float, "default": 0.05, "help": "With --esm_tuning lora: adapter dropout (default 0.05)"},

}

# Arguments shared by every script that can build an ESM domain encoder (Version 4)
ESM_ARGS = [
    "--use_esm",
    "--esm_model",
    "--esm_tuning",
    "--esm_mode",
    "--esm_cache",
    "--esm_trainable_layers",
    "--esm_pooling",
    "--esm_max_length",
    "--esm_encode_batch_size",
    "--esm_amp",
    "--esm_no_length_sort",
    "--esm_lr",
    "--projection_hidden",
    "--lora_rank",
    "--lora_alpha",
    "--lora_dropout",
]

# Script to arguments mapping, adding '--' makes argument optional
SCRIPT_ARGS_MAP = {
    "classify_cluster": [  # antismash as well
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "classification_file",
    ],
    "fp_rank_metrics": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "comparison_set",
        "token_path",
        "--seed",
    ],
    "metric_task": [  # and metricTaskFromScratch
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "fp_file",
        "token_path",
        "--seed",
        "--model_output",
        "--epochs",
        "--train_fraction",
        "--fp_size",
        "--loss_type",
    ],
    "predict_sequence": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
    ],
    "regression_task": [    # and regressionTaskScratch, regressionTaskTest
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "regression_file",
        "token_path",
        "--seed",
        "--model_output",   # Unused by regressionTaskScratch
        "--freeze",         # Unused by regressionTaskScratch
    ],
    "top_k_prediction": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "--eval_split",
        "--seed",
        "--train_fraction",
        "--token_list_file",
        "--max_bgcs",
    ],
    "bcg_mlm_train": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
    ],
    "classification_task_test": [  # same arguments as TaskTestOverallMetrics
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "classification_file",
        "token_path",
        "--seed",
    ],
    "classification_task": [    # and classificationTaskFromScratch
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "classification_file",
        "token_path",
        "--seed",
        "--model_output",
        "--freeze",  # freeze is unused in classificationTaskFromScratch
        "--epochs",
        "--use_pos_weights",
        "--write_metrics",
        "--train_fraction",
    ],
    "embedding_similarity": [
        "model_name",
        "model_param_file",
        "infile",
        "token_path",
        "outfile",
        "--seed",
        "--fp_size",
    ],
    "fp_rank_genome": [
        "model_name",
        "model_param_file",
        "smiles",
        "token_path",
        "outfile",
        "--seed",
        "--fp_type",
        "--fp_size",
    ],
    "predicted_fps_similarity": [
        "model_name",
        "model_param_file",
        "infile",
        "token_path",
        "outfile",
        "--seed",
        "--fp_type",
        "--fp_size",
    ],
    "regression_mask_effect": [
        "model_name",
        "model_param_file",
        "data_set",
        "token_path",
        "output_index",
        "--seed",
        "--num_tasks",
    ],
    "visualize_sequence": [
        "gbk",
        "acc",
        "score",
        "--output",
    ],
    "run_pretraining": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "training_datasets_file",
        "--seed",
        "--thread_count",
        "--log_freq",
        "--num_workers",
        "--epochs",
        "--train_fraction",
        "--reverse_prob",
        "--lr",
        "--warmup_fraction",
    ] + ESM_ARGS,
    "run_classification": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",             # SQLite database from bgc_reprocessing.py
        "classification_file",
        "--seed",
        "--model_output",       # Used for saving (default "classification")
        "--freeze",
        "--epochs",
        "--use_pos_weights",
        "--write_metrics",
        "--train_fraction",
        "--reverse_prob",
        "--bgc_list",
        "--token_list_file",
        "--num_workers",
        "--log_freq",
        "--save_best",
        "--evaluate_only",
        "--eval_minimal_output",
        "--from_scratch",
        "--lr",
        "--warmup_fraction",
    ],
    "run_multitask": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",             # SQLite database from bgc_reprocessing.py
        "task_file",            # CSV of label files and their task types
        "--seed",
        "--model_output",       # Used for saving (default "multitask")
        "--freeze",
        "--epochs",
        "--use_pos_weights",
        "--write_metrics",
        "--train_fraction",
        "--bgc_list",
        "--token_list_file",
        "--num_workers",
        "--log_freq",
        "--reverse_prob",
        "--shared_hidden_layers",
        "--head_hidden_layers",
        "--save_best",
        "--evaluate_only",
        "--eval_minimal_output",
        "--from_scratch",
        "--lr",
        "--warmup_fraction",
    ],
    "run_regression": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",             # SQLite database from bgc_reprocessing.py
        "regression_file",
        "--seed",
        "--model_output",       # Used for saving (default "regression")
        "--freeze",
        "--epochs",             # default 400 (SCRIPT_DEFAULTS), as regressionTask.py
        "--train_fraction",
        "--reverse_prob",
        "--bgc_list",
        "--token_list_file",
        "--num_workers",
        "--log_freq",
        "--save_best",
        "--evaluate_only",
        "--eval_minimal_output",
        "--from_scratch",
        "--lr",
        "--warmup_fraction",
    ],
    "run_metric_learning": [
        "model_name",
        "unknown_threshold",
        "max_bgc_length",
        "d_model",
        "n_layers",
        "heads",
        "dropout",
        "batch_size",
        "data_set",
        "fp_file",
        "token_path",
        "--seed",
        "--model_output",
        "--epochs",
        "--train_fraction",
        "--fp_size",
        "--loss_type",
        "--evaluate_only",
        "--from_scratch",
    ],
}


# Default peak learning rates (--lr not given). See finetune_lr.
PRETRAINING_LR = 5e-4         # about the original schedule's peak for d_model 256
FINETUNE_FROZEN_LR = 1e-3     # --freeze 1: only the small head is trained
FINETUNE_FULL_LR = 5e-5       # --freeze 0: the pretrained encoder is updated too
FROM_SCRATCH_LR = 1e-4        # --from_scratch: random encoder, small labeled dataset
DEFAULT_WARMUP_FRACTION = ARGUMENT_MAP["warmup_fraction"]["default"]

# Per-script defaults that differ from ARGUMENT_MAP
SCRIPT_DEFAULTS = {
    "run_regression": {"epochs": 400},
    "run_multitask": {"epochs": 400},  # regression tasks need the longer schedule of run_regression  # regressionTask.py trained for 400 epochs
    "run_pretraining": {"lr": PRETRAINING_LR},
}


def finetune_lr(args):
    """
    Peak learning rate for run_regression.py / run_classification.py: --lr if given,
    otherwise a default for how the model is trained:
        --freeze 1 (default)   FINETUNE_FROZEN_LR  only the head trains; a higher rate is safe
        --freeze 0             FINETUNE_FULL_LR    low, so the pretrained encoder is not overwritten
        --from_scratch         FROM_SCRATCH_LR     whole model from random weights
    """
    if args.lr is not None:
        return args.lr
    if getattr(args, "from_scratch", False):
        return FROM_SCRATCH_LR
    return FINETUNE_FROZEN_LR if getattr(args, "freeze", 1) != 0 else FINETUNE_FULL_LR


def check_from_scratch_freeze(args):
    """
    Fine-tuning scripts: --from_scratch trains a randomly initialized encoder, which
    must not be frozen (the original *FromScratch.py scripts used freeze=False).
    --freeze defaults to 1, so --from_scratch must be given with --freeze 0.
    Raises ValueError before any data or model is loaded. Not checked with
    --evaluate_only, which does no training.
    """
    if getattr(args, "from_scratch", False) and not getattr(args, "evaluate_only", False) \
            and getattr(args, "freeze", 0) != 0:
        raise ValueError(
            f"--from_scratch with --freeze {args.freeze}: the randomly initialized encoder would be "
            "frozen and never trained. Run with --from_scratch --freeze 0.")


def parse_args(script_name, args_list=None, debug=False) -> argparse.Namespace:
    """
    Parses arguments for a specific script.

    Args:
        script_name (str): Identifier for the script (e.g., 'classify_cluster', 'metric_task').
        args_list (list): Optional list of arguments to parse (default: sys.argv).
        debug (bool): sets output to verbose

    Returns:
        Namespace: Parsed arguments.
    """
    # Normalize script name to lowercase
    script_name = script_name.lower()

    if script_name not in SCRIPT_ARGS_MAP:
        raise ValueError(f"Unknown script name: {script_name}")

    parser = argparse.ArgumentParser(description=f"Argument parser for {script_name}")

    # Get the list of arguments for this script
    args_for_script = SCRIPT_ARGS_MAP[script_name]

    for arg_name in args_for_script:
        if arg_name.startswith("-"):
            arg_config = ARGUMENT_MAP[arg_name.replace("-", "")].copy()
            arg_config["required"] = False
            parser.add_argument(arg_name, **arg_config)
        else:
            # Check if it's actually optional (has defaults or is flagged with --)
            arg_config = ARGUMENT_MAP[arg_name]
            if "default" in arg_config:
                arg_config["required"] = False
            parser.add_argument(arg_name, **arg_config)

    if script_name in SCRIPT_DEFAULTS:
        parser.set_defaults(**SCRIPT_DEFAULTS[script_name])

    if debug:
        parser.print_help()

    args = parser.parse_args(args_list) if args_list is not None else parser.parse_args()
    # Checked here so a bad value stops the script before any data is loaded
    if getattr(args, "lr", None) is not None and args.lr <= 0:
        parser.error(f"--lr must be > 0, got {args.lr}")
    if hasattr(args, "warmup_fraction") and not 0 <= args.warmup_fraction < 1:
        parser.error(f"--warmup_fraction must be >= 0 and < 1, got {args.warmup_fraction}")
    if hasattr(args, "reverse_prob") and not 0 <= args.reverse_prob <= 1:
        parser.error(f"--reverse_prob must be >= 0 and <= 1, got {args.reverse_prob}")
    for layers_arg in ("shared_hidden_layers", "head_hidden_layers"):
        if getattr(args, layers_arg, 0) < 0:
            parser.error(f"--{layers_arg} must be >= 0, got {getattr(args, layers_arg)}")
    _check_esm_args(args, parser)
    return args


def _check_esm_args(args, parser):
    """
    Validates the Version 4 ESM settings, before any data is loaded or any checkpoint is
    downloaded. The combination of --esm_tuning and --esm_mode is checked by
    src.models.esm_encoder.check_tuning_mode, which also resolves "auto"; it is imported
    here rather than at module level so arg_parse keeps working without torch installed.
    """
    if not getattr(args, "use_esm", False):
        # The other --esm_* values are inert without --use_esm; warn rather than fail, so
        # a run that forgot the flag is not silently a Version 3 run
        if getattr(args, "esm_cache", None) is not None:
            print("Warning: --esm_cache was given without --use_esm, so the ESM embeddings are NOT "
                  "used and the run keeps the learned per-PFAM token embeddings.")
        return

    if getattr(args, "esm_lr", None) is not None and args.esm_lr <= 0:
        parser.error(f"--esm_lr must be > 0, got {args.esm_lr}")
    if getattr(args, "projection_hidden", 0) < 0:
        parser.error(f"--projection_hidden must be >= 0, got {args.projection_hidden}")
    if getattr(args, "esm_max_length", 1) < 3:
        parser.error(f"--esm_max_length must be at least 3 (<cls>, one residue, <eos>), "
                     f"got {args.esm_max_length}")
    if getattr(args, "esm_encode_batch_size", 1) < 1:
        parser.error(f"--esm_encode_batch_size must be >= 1, got {args.esm_encode_batch_size}")
    if getattr(args, "lora_rank", 1) < 1:
        parser.error(f"--lora_rank must be >= 1, got {args.lora_rank}")
    if getattr(args, "esm_amp", "off") != "off" and getattr(args, "esm_mode", "auto") == "cached":
        print("Warning: --esm_amp only affects the live ESM forward pass, and this run reads "
              "precomputed vectors, so it does nothing here.")

    try:
        from ..models.esm_encoder import check_tuning_mode
    except ImportError:
        return  # torch is not installed; the run itself will fail with a clearer message
    try:
        mode = check_tuning_mode(args.esm_tuning, args.esm_mode)
    except ValueError as e:
        parser.error(str(e))
    if mode == "cached" and not getattr(args, "esm_cache", None):
        parser.error(
            f"--esm_tuning {args.esm_tuning} runs from precomputed vectors, so it needs --esm_cache "
            "<file>: build one with scripts/precompute_esm_embeddings.py, or pass --esm_mode live to "
            "run ESM during training instead.")
    if args.esm_tuning == "top_n" and args.esm_trainable_layers == 0:
        print("Warning: --esm_tuning top_n with --esm_trainable_layers 0 leaves every ESM block frozen, "
              "which is the same as --esm_tuning frozen but without the embedding cache.")


if __name__ == "__main__":
    print("Running Test")
    for key in SCRIPT_ARGS_MAP.keys():
        try:
            print(f"Script: {key}")
            parse_args(key, debug=True)
        except:
            continue