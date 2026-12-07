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
