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
        [--reverse_prob 0.5] [--log_freq 100] [--num_workers N] [--lr 5e-4] [--warmup_fraction 0.06] \
        [--use_esm [--esm_model esm2_t6_8M] [--esm_tuning frozen] [--esm_cache <file>] ...]

--use_esm (Version 4) embeds each PFAM domain from the ESM-2 encoding of its own amino
acid sequence instead of a learned per-PFAM row, so related domains get related
embeddings and a domain below --unknown_threshold is no longer information-free. It needs
a database from bgc_reprocessing_sequences.py, which writes the DomainSequences and
RegionDomains tables. The masked positions' sequences are hidden along with their tokens,
so the model cannot read a masked PFAM off its own ESM encoding (see Version4_updates.txt).

    --esm_tuning frozen | layer_mix are read from a cache built once by
        scripts/precompute_esm_embeddings.py and passed as --esm_cache; ESM never runs
        during training.
    --esm_tuning bitfit | ia3 | lora | top_n | full run ESM inside the training graph and
        train it, or adapters on it. --esm_lr gives it its own smaller learning rate
        (default --lr / 10).
Without --use_esm the run is identical to Version 3.

--reverse_prob is data augmentation: with that probability a training BGC's token order is
reversed (a BGC read in either direction makes the same product). Only the span between
CLS and SEP is reversed, so CLS/SEP/PAD stay in place; the structural tokens
<gene>/<short-gap>/<long-gap> describe symmetric relations between neighbouring domains
and need no rewriting. The validation split is never reversed. Pass 0 to disable it.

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
