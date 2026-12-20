# BGC-MLM
masked language foundation model for biosynthetic gene clusters

# Functionalities
- Centralized parsing for CLI arguments
- Generic dataset creation for classification, regression, and metric learning tasks
- Flexible generic code for architecture, training, and evaluation

# Setup and Usage
### Environment Setup
Using the pip-tools package (which can be installed with pip install pip-tools) in a virtual environment run:
 ```console
 pip-compile --output-file=requirements.txt requirements.in
 pip install -r requirements.txt
 ```

### Training
Use scripts from the `scripts/` directory to train the model with settings and inputs desired.

#### Pretraining with a masked language task
Masked pretraining (PyTorch Lightning) reads the SQLite database created by `bgc_reprocessing.py` (see Dataset Creation below):
```console
python scripts/run_pretraining.py <OUTPUT_NAME> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE>
```
Optional arguments: `--seed` (default 0), `--thread_count` (default 8), `--epochs` (default 50), `--train_fraction` (default 0.9), `--log_freq` (print the training loss every N batches, default 100), `--num_workers` (DataLoader worker processes; by default one per available CPU, up to 4).
- PFAM domains found in fewer than `<UNKNOWN_THRESHOLD>` regions (the `prevalence` column of the `TokenList` table) are replaced with `UNK`.
- BGCs with more than `<MAX_BGC_LENGTH> - 2` tokens are skipped.
- Outputs: the model weights (`<OUTPUT_NAME>`), the vocabulary (`token_list_<UNKNOWN_THRESHOLD>_<MAX_BGC_LENGTH>.txt`), per-epoch losses (`loss_file_<OUTPUT_NAME>.txt`, format `epoch,train_loss,val_loss`) and Lightning checkpoints/logs (`lightning_logs/`).

#### Evaluating a pretrained model (top-K accuracy and pseudo-perplexity)
Run from the repository root, in the directory containing the `token_list_<UNKNOWN_THRESHOLD>_<MAX_BGC_LENGTH>.txt` written by pretraining (or pass `--token_list_file`):
```console
python topKPrediction.py <MODEL_FILE> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> --eval_split val
```
Each token of each BGC is masked in turn and predicted from the rest of the BGC.
- `--eval_split`: `all` (default, every BGC in the database), or `val`/`train` to evaluate the validation/training split made by `run_pretraining.py`. This needs the same database, `--seed` and `--train_fraction`. `all` on the pretraining database includes BGCs the model was trained on.
- `--max_bgcs N`: evaluate a random subset of N BGCs.
- Outputs, written next to `<MODEL_FILE>`: `_topK_accuracy.csv` and `_accuracy_by_position.csv` (original formats), `_pseudo_perplexity.csv` (pseudo-perplexity overall and for PFAM tokens only, plus token-level accuracy) and `_metrics_by_position.csv`.

#### Fine-tuning: multilabel classification
Fine-tunes a classifier on top of a pretrained model (reproduces `classificationTask.py` from the original repo). Run from the directory containing the pretraining `token_list_<UNKNOWN_THRESHOLD>_<MAX_BGC_LENGTH>.txt` (or pass `--token_list_file`):
```console
python scripts/run_classification.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <CLASSIFICATION_LABELS_FILE>
```
- `<DATABASE_FILE>`: SQLite database made by `bgc_reprocessing.py` from the labeled BGCs' GenBank files.
- `<CLASSIFICATION_LABELS_FILE>`: CSV with header `bgc_id,<class1>,<class2>,...` and 0/1 labels. `bgc_id` is matched to the database by locus/region (e.g. MIBiG IDs such as `BGC0000002` match locus `BGC0000002.1`). The script prints how many IDs were matched and not found.
- Options: `--freeze 0` (fine-tune the encoder too; default frozen), `--epochs` (50), `--use_pos_weights 0` (no class weighting), `--write_metrics 0`, `--train_fraction` (0.9), `--model_output` (default `classification`), `--bgc_list FILE` (only use the BGC IDs listed), `--from_scratch --freeze 0` (random initialization, no pretrained weights; `--from_scratch` without `--freeze 0` stops with an error, because the random encoder would be frozen), `--evaluate_only` (`<PRETRAINED_MODEL>` is then a trained classifier; covers `classificationTaskTest.py` and `classificationTaskTestOverallMetrics.py`).
- Outputs (training): classifier weights `<PRETRAINED_MODEL>_<model_output>`, `classification_loss_file.txt` and per-class train/val metrics `<PRETRAINED_MODEL>_<model_output>_metrics.csv`.
- Outputs (`--evaluate_only`), each created if missing and appended to otherwise, so results accumulate across runs: one line per class in `<DATABASE>_<CLASSIFICATION_LABELS_FILE>_classification.txt` (`model_name,accuracy,balanced_accuracy,precision,recall,ROC_AUC,PRC_AUC`; classes with fewer than 2 positive BGCs are skipped) and one line per run in `<DATABASE>_<CLASSIFICATION_LABELS_FILE>_classification_overall.txt` (micro/macro/sample F1, precision, recall and Jaccard, Hamming loss, average precision and AUROC; average precision is computed from the predicted probabilities, unlike the original, which used the 0/1 predictions). By default (`--eval_minimal_output 1`) nothing else is written; with `--eval_minimal_output 0` also `<MODEL>_<DATABASE>_metrics.csv`.

#### Fine-tuning: regression
Fine-tunes a regression head on top of a pretrained model (reproduces `regressionTask.py` from the original repo; `--from_scratch` and `--evaluate_only` cover `regressionTaksFromScratch.py` and `regressionTaskTest.py`). Run from the directory containing the pretraining `token_list_<UNKNOWN_THRESHOLD>_<MAX_BGC_LENGTH>.txt` (or pass `--token_list_file`):
```console
python scripts/run_regression.py <PRETRAINED_MODEL> <UNKNOWN_THRESHOLD> <MAX_BGC_LENGTH> <D_MODEL> <N_LAYERS> <HEADS> <DROPOUT> <BATCH_SIZE> <DATABASE_FILE> <REGRESSION_VALUES_FILE>
```
- `<DATABASE_FILE>`: SQLite database made by `bgc_reprocessing.py` (see "Databases for fine-tuning BGCs" below).
- `<REGRESSION_VALUES_FILE>`: CSV with header `bgc_id,<target1>,<target2>,...` and numeric values. `bgc_id` is matched to the database as for classification.
- Options: `--freeze 0` (fine-tune the encoder too; default frozen), `--epochs` (default 400, as the original), `--train_fraction` (0.9), `--model_output` (default `regression`), `--bgc_list FILE`, `--from_scratch --freeze 0` (random initialization, as `regressionTaksFromScratch.py`; `--from_scratch` without `--freeze 0` stops with an error), `--evaluate_only` (`<PRETRAINED_MODEL>` is then a trained regression model).
- Outputs (training): model weights `<PRETRAINED_MODEL>_<model_output>`, `regression_loss_file.txt`, a true-vs-predicted plot per target `<target>.png` (train blue, validation orange), per-target train/val MSE, MAE and Pearson's r in `<PRETRAINED_MODEL>_<model_output>_metrics.csv`, and per-BGC values in `..._predictions.csv`.
- Outputs (`--evaluate_only`): a summary line per target appended to `<DATABASE>_<REGRESSION_VALUES_FILE>_regression.txt` (`model_name,MAE,MSE,pearsons_r`). By default (`--eval_minimal_output 1`) nothing else is written; with `--eval_minimal_output 0` also plots `<target>_<DATABASE>.png` and `<MODEL>_<DATABASE>_metrics.csv` / `_predictions.csv`.

### Testing
Run tests using pytest:
 ```console
 python -m pytest tests/ -v --tb=short
 ```

### Dataset Creation
To create SQLite3 database run
```console
python bgc_reprocessing.py --input *INPUT_FILE* --output *OUTPUT_FILE*
```

For convenience there is a slurm script provided --> scripts/bgc_database_creation.slurm

Change the paths for INPUT_FILE, OUTPUT_FILE, and VENV_SOURCE to the respective paths so that the script can access the correct data and modify the header with email, log file, and resources as desired.
- For the input file use a text file where each line is the path to a gbk file. These files must have the terms "genomic" for full genome files containing metadata for species, taxon, source, and strain; or "region" for files with the region specific PFAM domains.
- For the output file give the name and path where you want the new database to be created.
- For the Venv give the path to the virtual environment created for the project.

#### Removing redundant BGCs
```console
python dereplicate_bgcs.py --input <DATABASE> --output <NEW_DATABASE> [--priority complete_first|count_first]
```
- BGCs are redundant if their token sequences are identical, or identical when one is reversed. One copy of each is kept.
- Copies are kept per genome: genomes are ranked, and each keeps only the BGCs not already kept from a higher-ranked genome, so the kept BGCs come from as few genomes as possible. Ranking (`complete_first`, default): complete > not_determined > contigs (`assembly_status`), then more BGCs first, then accession. `count_first` puts the BGC count first.
- Writes `<NEW_DATABASE>` (kept BGCs with their original ids, GenomicMetadata of the genomes that keep at least one BGC, TokenList copied unchanged), `<NEW_DATABASE>.kept_bgcs.tsv` (`bgc`, `genome_accession`) and `<NEW_DATABASE>.unused_genomes.txt` (genomes with no kept BGC). Requires a database with `assembly_status` (current `bgc_reprocessing.py`).

#### Databases for fine-tuning BGCs (e.g. MIBiG)
Fine-tuning BGCs must be processed in `finetune` mode, with the pretraining database as reference:
```console
python bgc_reprocessing.py --mode finetune --reference_db <PRETRAINING_DATABASE> --input <FILE_WITH_GBK_PATHS> --output <OUTPUT_DATABASE>
```
- Every file in the input list is one BGC (antiSMASH-annotated GenBank, any file name, e.g. `BGC0000032.gbk`). The file name without extension is stored as the BGC ID (`locus` column) and must match the `bgc_id` values of the label files. Only list BGC files, not whole-genome files. Train and test BGCs can go in the same database; the label files select which BGCs are used.
- Overlapping PFAM domains are resolved using the PFAM prevalence of the pretraining database, and its `TokenList` is copied into the new database, so BGCs are tokenized exactly as for pretraining. The default (`pretrain`) mode only reads files with "region" in their name and would produce an empty database from MIBiG files.
- `UNK` is not assigned by this script. It is applied when training/evaluating, from the pretraining `token_list_*.txt` file.
- Files that cannot be read or have no PFAM domains are listed in `<OUTPUT_DATABASE>.skipped.txt`. The script also prints the token-length distribution and how many BGCs fit common `max_bgc_length` values. BGCs longer than the pretrained model's `max_bgc_length - 2` are skipped during fine-tuning.
- The output database must not already exist.
