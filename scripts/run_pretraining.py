# -*- coding: utf-8 -*-
"""
run_pretraining.py

Masked language model pretraining for BGC-MLM (PyTorch Lightning port of the
original BGC_MLM_train.py). Reads tokenized BGC regions from the SQLite
database created by bgc_reprocessing.py.

Usage:
    python scripts/run_pretraining.py <MODEL_NAME> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> \
        <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> \
        [--seed 0] [--thread_count 8] [--epochs 50] [--train_fraction 0.9] \
        [--log_freq 100] [--num_workers N] [--lr 5e-4] [--warmup_fraction 0.06]

Outputs (written to the current directory unless MODEL_NAME includes a path):
    <MODEL_NAME>                                    model state_dict
    token_list_<UNKNOWN_THRESHOLD>_<MAX_BGC_LENGTH>.txt   vocabulary, one token per line
    loss_file_<MODEL_NAME>.txt                      epoch,train_loss,val_loss
    lightning_logs/                                 Lightning checkpoints and logs
"""
import os
import sys

# Make the repository root importable so the `src` package resolves
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import arg_parse
from src.training.trainer import BGCTrainer


def main(argv=None):
    args = arg_parse.parse_args("run_pretraining", argv)

    bgc_trainer = BGCTrainer(vars(args))
    bgc_trainer.load_data()
    bgc_trainer.init_model()
    bgc_trainer.train()
    bgc_trainer.save_output()


if __name__ == "__main__":
    # The __main__ guard is required: DataLoader workers re-import this module on Windows
    main()
