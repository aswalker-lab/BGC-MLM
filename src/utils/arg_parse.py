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
    
}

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
    ],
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
    return args


if __name__ == "__main__":
    print("Running Test")
    for key in SCRIPT_ARGS_MAP.keys():
        try:
            print(f"Script: {key}")
            parse_args(key, debug=True)
        except:
            continue