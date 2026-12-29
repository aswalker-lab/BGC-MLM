# -*- coding: utf-8 -*-

import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import sqlite3
from contextlib import closing


def _token_encoder(token_list, max_bgc_length):
    """
    Returns encode(tokenized_seq) -> (n_tokens, int32 array or None), the encoding
    used for pretraining (as in the original scripts):
        CLS + tokens + SEP; tokens not in token_list -> UNK
        None if len(tokens) + 2 > max_bgc_length (BGC skipped) or there are no tokens
    """
    token_to_id = {t: i for i, t in enumerate(token_list)}
    pad_id, cls_id, sep_id, unk_id = (token_to_id[t] for t in ("PAD", "CLS", "SEP", "UNK"))
    assert pad_id == 0, "PAD must have index 0 (ignore_index of the loss, padding_idx of the embedding)"
    max_body = max_bgc_length - 2

    def encode(tokenized_seq):
        # bgc_reprocessing.py joins tokens with ", " -> split on "," and strip whitespace
        tokens = [t.strip() for t in tokenized_seq.split(",") if t.strip()]
        if not tokens or len(tokens) > max_body:
            return len(tokens), None
        return len(tokens), np.array(
            [cls_id] + [token_to_id.get(t, unk_id) for t in tokens] + [sep_id], dtype=np.int32)
    return encode


def _pad(encoded, max_bgc_length):
    """ One int32 array (PAD = 0) instead of lists of strings: low memory, and shared by
    DataLoader workers without being copied. """
    padded_bgcs = np.zeros((len(encoded), max_bgc_length), dtype=np.int32)
    for i, ids in enumerate(encoded):
        padded_bgcs[i, :len(ids)] = ids
    return padded_bgcs


def load_token_id_matrix(db_path, token_list, max_bgc_length, hash_index=None):
    """
    Reads RegionSequences.tokenized_sequence from a database created by
    bgc_reprocessing.py and encodes each BGC as token indices (as in the
    original BGC_MLM_train.py / topKPrediction.py):
        CLS + tokens + SEP, padded with PAD to max_bgc_length
        tokens not in token_list -> UNK
        BGCs with len(tokens) + 2 > max_bgc_length are skipped
    Rows are encoded as they are read, so the token strings are never all in
    memory at once.

    Args:
        db_path (str): Path to the SQLite database.
        token_list (list): Vocabulary; must contain PAD (index 0), CLS, SEP, UNK.
        max_bgc_length (int): Sequence length including CLS/SEP.
        hash_index (dict or None): seq_hash -> row index from load_domain_sequences. When
            given, a matching matrix of domain-sequence indices is built alongside the
            tokens (Version 4, the ESM encodings); the database must then have the
            RegionDomains table. None keeps the Version 3 behaviour.

    Returns:
        padded_bgcs (np.ndarray): int32 array (n_bgcs, max_bgc_length).
        n_loaded (int): Number of non-empty sequences read (before the length filter).
        domain_index (np.ndarray or None): int32 (n_bgcs, max_bgc_length) with the row of
            each position's domain sequence and NO_SEQUENCE (-1) elsewhere; None when
            hash_index is None. Only returned in that case -- see the two-value unpacking
            kept for Version 3 callers below.
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    encode = _token_encoder(token_list, max_bgc_length)
    with_domains = hash_index is not None
    if with_domains:
        require_domain_sequence_tables(db_path)

    n_loaded = 0
    encoded, domain_rows = [], []
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            # The domain rows are matched to regions by a merge join on region id: both
            # sides are read in ascending id as single ordered streams, so neither table
            # is ever held in memory whole.
            domain_stream = _region_domain_rows(conn) if with_domains else iter(())
            pending = next(domain_stream, None)

            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, tokenized_sequence FROM RegionSequences "
                "WHERE tokenized_sequence IS NOT NULL AND tokenized_sequence != '' ORDER BY id"
            )
            for row_id, tokenized_seq in cursor:
                domains = {}
                if with_domains:
                    while pending is not None and pending[0] < row_id:
                        pending = next(domain_stream, None)  # a region that was filtered out
                    if pending is not None and pending[0] == row_id:
                        domains = pending[1]
                        pending = next(domain_stream, None)

                n_tokens, ids = encode(tokenized_seq)
                if n_tokens == 0:
                    continue
                n_loaded += 1
                if ids is None:
                    continue
                encoded.append(ids)
                if with_domains:
                    domain_rows.append(_domain_index_row(domains, hash_index, n_tokens, max_bgc_length))
    except sqlite3.Error as e:
        raise RuntimeError(f"Failed to load data from SQLite database {db_path}: {e}") from e

    padded_bgcs = _pad(encoded, max_bgc_length)
    if not with_domains:
        return padded_bgcs, n_loaded
    domain_index = (np.stack(domain_rows) if domain_rows
                    else np.full((0, max_bgc_length), NO_SEQUENCE, dtype=np.int32))
    return padded_bgcs, n_loaded, domain_index


# ---------------------------------------------------------------------------
# Domain sequences for the ESM encodings (Version 4)
# ---------------------------------------------------------------------------

# A token position with no domain sequence: a special or structural token, a domain the
# database has no sequence for, or (after masking) a position whose sequence is hidden.
NO_SEQUENCE = -1


def has_domain_sequence_tables(db_path):
    """
    True when the database has the DomainSequences and RegionDomains tables, i.e. it was
    built by bgc_reprocessing_sequences.py rather than bgc_reprocessing.py. The ESM
    encodings need both.
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
    return {"DomainSequences", "RegionDomains"} <= tables


def require_domain_sequence_tables(db_path):
    """ has_domain_sequence_tables, with an error that says how to fix it. """
    if not has_domain_sequence_tables(db_path):
        raise ValueError(
            f"{db_path} has no DomainSequences/RegionDomains tables, so the amino acid sequence of "
            "each PFAM domain is not available and the ESM encodings cannot be built. This database "
            "was made by bgc_reprocessing.py; rebuild it with bgc_reprocessing_sequences.py, which "
            "writes the same tables plus the domain sequences (see database_schema.md).")


def load_domain_sequences(db_path):
    """
    Reads DomainSequences: the amino acid sequence of every unique PFAM domain in the
    database, deduplicated by hash (bgc_reprocessing_sequences.py).

    The row order defines the index space used everywhere else: the domain_index arrays
    returned by load_token_id_matrix point into it, the live ESM encoder takes a sequence
    from it, and the embedding cache stores its rows in the same order. Ordering by
    seq_hash makes that mapping deterministic, so a cache built on one run matches the
    next one.

    Returns:
        seq_hashes (list): seq_hash of each row, in index order
        sequences (list): the amino acid sequence of each row
        hash_index (dict): seq_hash -> row index
    """
    require_domain_sequence_tables(db_path)
    seq_hashes, sequences = [], []
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            for seq_hash, sequence in conn.execute(
                "SELECT seq_hash, sequence FROM DomainSequences "
                "WHERE sequence IS NOT NULL AND sequence != '' ORDER BY seq_hash"
            ):
                seq_hashes.append(seq_hash)
                sequences.append(sequence)
    except sqlite3.Error as e:
        raise RuntimeError(f"Failed to read DomainSequences from {db_path}: {e}") from e

    if not seq_hashes:
        raise ValueError(f"{db_path} has no domain sequences in DomainSequences.")
    return seq_hashes, sequences, {h: i for i, h in enumerate(seq_hashes)}


def load_domain_pfam_ids(db_path, hash_index, token_list):
    """
    The PFAM token index that goes with each unique domain sequence, for the random
    replacement branch of MLM masking.

    When masking replaces a token with a random one, the replacement has to be a
    well-formed domain: both its PFAM token and its sequence embedding, and the two must
    agree. This gives the dataset a pool of real (sequence, PFAM) pairs to draw from, so
    a random replacement is a genuine "a different domain sits here" rather than a PFAM
    token with no sequence (a combination the model otherwise never sees).

    A sequence annotated as more than one PFAM across regions (possible, though rare)
    takes its most frequent annotation.

    Returns:
        pfam_ids (np.ndarray): int32, one PFAM token index per row of hash_index; the
            index of UNK for a sequence whose PFAM is below the vocabulary threshold.
    """
    require_domain_sequence_tables(db_path)
    token_to_id = {t: i for i, t in enumerate(token_list)}
    unk_id = token_to_id["UNK"]

    counts = {}
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            for seq_hash, pfam, n in conn.execute(
                "SELECT seq_hash, pfam, COUNT(*) FROM RegionDomains "
                "WHERE seq_hash IS NOT NULL GROUP BY seq_hash, pfam"
            ):
                index = hash_index.get(seq_hash)
                if index is None:
                    continue
                best = counts.get(index)
                if best is None or n > best[1]:
                    counts[index] = (token_to_id.get(pfam, unk_id), n)
    except sqlite3.Error as e:
        raise RuntimeError(f"Failed to read RegionDomains from {db_path}: {e}") from e

    pfam_ids = np.full(len(hash_index), unk_id, dtype=np.int32)
    for index, (token_id, _) in counts.items():
        pfam_ids[index] = token_id
    return pfam_ids


def _region_domain_rows(conn):
    """
    Yields (region_id, {token_index: seq_hash}) for every region that has domain rows,
    in ascending region_id, reading RegionDomains as one ordered stream.

    Grouping while streaming keeps only one region's domains in memory at a time, so a
    database with millions of domain rows does not have to be read into a dict first.
    """
    current_id, current = None, {}
    for region_id, token_index, seq_hash in conn.execute(
        "SELECT region_id, token_index, seq_hash FROM RegionDomains "
        "WHERE seq_hash IS NOT NULL ORDER BY region_id, token_index"
    ):
        if region_id != current_id:
            if current_id is not None:
                yield current_id, current
            current_id, current = region_id, {}
        current[token_index] = seq_hash
    if current_id is not None:
        yield current_id, current


def _domain_index_row(domains, hash_index, n_tokens, max_bgc_length):
    """
    The domain_index row for one BGC: NO_SEQUENCE everywhere except at the positions of
    domain tokens whose sequence the database has.

    domains maps token_index (the position in tokenized_sequence.split(", ")) to
    seq_hash. The encoded row is CLS + tokens + SEP, so token_index i sits at position
    i + 1. Positions past the BGC's SEP stay NO_SEQUENCE, as do the structural tokens
    <gene>/<short-gap>/<long-gap>, which have no RegionDomains row at all.
    """
    row = np.full(max_bgc_length, NO_SEQUENCE, dtype=np.int32)
    for token_index, seq_hash in domains.items():
        if not 0 <= token_index < n_tokens:
            continue  # a row that does not line up with this region's tokens
        index = hash_index.get(seq_hash)
        if index is not None:
            row[token_index + 1] = index
    return row


def bgc_name_candidates(row_id, refseq_assembly, locus, region):
    """
    Names a RegionSequences row can be referred to by in a label file, most specific
    first. For a row with locus "BGC0000002.1", region 1 these are:
        BGC0000002.1.region001, BGC0000002.1_region001, BGC0000002.region001,
        BGC0000002_region001, BGC0000002.1, BGC0000002, <row id>
    and the same with refseq_assembly in place of locus (skipped when it is "UNKNOWN" or
    starts with it, e.g. "UNKNOWN:<directory>" for genomes without an assembly accession).
    The version suffix (".1") is dropped so MIBiG IDs such as "BGC0000002" match.
    """
    bases = []
    for b in (locus, refseq_assembly):
        if b and not b.startswith("UNKNOWN"):
            bases.append(b)
            head, _, tail = b.rpartition(".")
            if head and tail.isdigit():
                bases.append(head)
    names = []
    if region is not None:
        for b in bases:
            names += [f"{b}.region{int(region):03d}", f"{b}_region{int(region):03d}"]
    names += bases
    names.append(str(row_id))
    return names


def load_labeled_token_id_matrix(db_path, token_list, max_bgc_length, labels, allowed_names=None,
                                 hash_index=None):
    """
    Loads the BGCs that have labels (classification/regression tasks), encoded exactly
    as for pretraining (see load_token_id_matrix).

    The original scripts matched label-file IDs to token file names. Here each database
    row is matched to the first of bgc_name_candidates(...) that is a key of `labels`
    (and of `allowed_names`, if given, like the original FILE_WITH_BGC_LIST). Rows are
    read in id order; each label ID is used once (the first matching row), as the
    original used one token file per ID.

    Args:
        labels (dict): bgc_id -> label list (from parse_classification_file etc.)
        allowed_names (set or None): restrict to these bgc_ids.
        hash_index (dict or None): seq_hash -> row index from load_domain_sequences. When
            given, a matching matrix of domain-sequence indices is returned as a fourth
            value (Version 4, the ESM encodings); None keeps the Version 3 behaviour and
            the three-value return.

    Returns:
        padded_bgcs (np.ndarray): int32 (n_bgcs, max_bgc_length)
        bgc_names (list): label ID of each row of padded_bgcs
        stats (dict): matched / too_long / duplicate_matches / unmatched_labels counts
        domain_index (np.ndarray): int32 (n_bgcs, max_bgc_length), only when hash_index
            is given
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    encode = _token_encoder(token_list, max_bgc_length)
    wanted = set(labels) if allowed_names is None else set(labels) & set(allowed_names)
    with_domains = hash_index is not None
    if with_domains:
        require_domain_sequence_tables(db_path)

    used = set()
    encoded, bgc_names, domain_rows = [], [], []
    stats = {"matched": 0, "too_long": 0, "duplicate_matches": 0}
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            # Merge join on region id, as in load_token_id_matrix; most regions are
            # skipped here (only labeled ones are kept), so the domain stream is simply
            # advanced past them.
            domain_stream = _region_domain_rows(conn) if with_domains else iter(())
            pending = next(domain_stream, None)

            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, refseq_assembly, locus, region, tokenized_sequence FROM RegionSequences "
                "WHERE tokenized_sequence IS NOT NULL AND tokenized_sequence != '' ORDER BY id"
            )
            for row_id, refseq, locus, region, tokenized_seq in cursor:
                domains = {}
                if with_domains:
                    while pending is not None and pending[0] < row_id:
                        pending = next(domain_stream, None)
                    if pending is not None and pending[0] == row_id:
                        domains = pending[1]
                        pending = next(domain_stream, None)

                name = next((n for n in bgc_name_candidates(row_id, refseq, locus, region) if n in wanted), None)
                if name is None:
                    continue
                if name in used:
                    stats["duplicate_matches"] += 1
                    continue
                n_tokens, ids = encode(tokenized_seq)
                if n_tokens == 0:
                    continue
                used.add(name)
                stats["matched"] += 1
                if ids is None:
                    stats["too_long"] += 1
                    continue
                encoded.append(ids)
                bgc_names.append(name)
                if with_domains:
                    domain_rows.append(_domain_index_row(domains, hash_index, n_tokens, max_bgc_length))
    except sqlite3.Error as e:
        raise RuntimeError(f"Failed to load data from SQLite database {db_path}: {e}") from e

    stats["unmatched_labels"] = len(wanted - used)
    padded_bgcs = _pad(encoded, max_bgc_length)
    if not with_domains:
        return padded_bgcs, bgc_names, stats
    domain_index = (np.stack(domain_rows) if domain_rows
                    else np.full((0, max_bgc_length), NO_SEQUENCE, dtype=np.int32))
    return padded_bgcs, bgc_names, stats, domain_index


def load_token_list(db_path, unknown_threshold):
    """
    Loads the token list from the SQLite database filtering by prevalence threshold.
    """
    token_list = []
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Query tokens that meet or exceed the unknown_threshold
        cursor.execute("SELECT PFAM FROM TokenList WHERE prevalence >= ?", (unknown_threshold,))
        
        for row in cursor.fetchall():
            token_list.append(row[0])
            
        conn.close()
    except Exception as e:
        print(f"Warning: Failed to load tokens from {db_path} - {e}")
        
    return token_list

def parse_classification_file(classification_file_path):
    """
    Parses the BGC classification CSV file.
    Returns:
        classification_types (list): List of class names or indices.
        classification_counts (dict): Count of positives for each class.
        bgc_classifications (dict): Mapping of bgc_name -> list of int labels.
        total_count (int): Total count of positive labels.
    """
    classification_types = []
    classification_counts = {}
    bgc_classifications = {}
    total_count = 0
    
    with open(classification_file_path, 'r') as classification_file:
        for line in classification_file:
            split_line = line.replace("\n","").split(",")
            if "bgc_id" in line:
                for t in split_line[1:len(split_line)]:
                   if t not in classification_types:
                       classification_types.append(t)
                       classification_counts[t] = 0
            else:
                bgc_name = split_line[0]
                if len(classification_types) == 0:
                    #if no header then number classifications
                    for i in range(1,len(split_line)):
                        classification_types.append(i-1)    
                        classification_counts[i-1] = 0
                if bgc_name in bgc_classifications:
                    continue
                bgc_classifications[bgc_name] = []
                i = 0
                for val in split_line[1:len(split_line)]:
                    bgc_classifications[bgc_name].append(int(val))
                    if int(val) == 1:
                        classification_counts[classification_types[i]] += 1
                        total_count += 1
                    i += 1
    return classification_types, classification_counts, bgc_classifications, total_count

def parse_regression_file(regression_file_path):
    """
    Parses the regression value CSV file.
    Returns:
        regression_types (list): List of regression target names.
        bgc_values (dict): Mapping of bgc_name -> list of float values.
    """
    regression_types = []
    bgc_values = {}
    
    with open(regression_file_path, 'r') as regression_file:
        for line in regression_file:
            split_line = line.replace("\n","").split(",")
            if "bgc_id" in line:
                for t in split_line[1:len(split_line)]:
                   if t not in regression_types:
                       regression_types.append(t)
            else:
                bgc_name = split_line[0]
                if bgc_name in bgc_values:
                    continue
                bgc_values[bgc_name] = []
                for val in split_line[1:len(split_line)]:
                    bgc_values[bgc_name].append(float(val))
    return regression_types, bgc_values

def parse_fp_file(fp_file_path):
    """
    Parses the fingerprint (metric learning) CSV file.
    Returns:
        classification_types (list): List of FP indices/names (often just headers).
        fps (dict): Mapping of bgc_name -> list of int (fingerprint bits).
    """
    classification_types = []
    fps = {}
    
    with open(fp_file_path, 'r') as fp_file:
        for line in fp_file:
            split_line = line.replace("\n","").split(",")
            if "bgc_id" in line:
                for t in split_line[1:len(split_line)]:
                   if t not in classification_types:
                       classification_types.append(t)
            else:
                bgc_name = split_line[0]
                if len(classification_types) == 0:
                    #if no header then number classifications
                    for i in range(1,len(split_line)):
                        classification_types.append(i-1)    
                if bgc_name in fps:
                    continue
                fps[bgc_name] = []
                for val in split_line[1:len(split_line)]:
                    fps[bgc_name].append(int(val))
    return classification_types, fps

def load_bgc_tokens(db_path, token_list, max_bgc_length, known_bgcs=None):
    """
    Loads BGC tokens from SQLite db.
    Args:
        db_path (str): Path to the SQLite database.
        token_list (list): Valid tokens list.
        max_bgc_length (int): Max length.
        known_bgcs (dict/set): Optional set of BGC names to filter by (e.g. only those with labels).
                               Matches against refseq_assembly or locus.
    
    Returns:
        bgc_tokens (list): List of token lists.
        bgc_names (list): List of BGC names corresponding to tokens.
    """
    bgc_tokens = []
    bgc_names = []
    
    token_set = set(token_list)  # O(1) lookups
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT id, refseq_assembly, locus, region, tokenized_sequence FROM RegionSequences")
        
        for row in cursor.fetchall():
            row_id, refseq, locus, region, tokenized_seq = row
            
            # Form possible matching names
            possible_names = [str(row_id), refseq, locus, f"{refseq}_region{region:03d}", f"{locus}_region{region:03d}"]
            
            bgc_name = None
            if known_bgcs is not None:
                for name in possible_names:
                    if name in known_bgcs:
                        bgc_name = name
                        break
                if bgc_name is None:
                    continue # Skip if not found
            else:
                # Default to a descriptive BGC name if no filter provided
                bgc_name = f"{refseq}_{locus}_region{region}"

            if not tokenized_seq:
                continue

            # Tokenized sequence in DB is a comma separated string
            split_line = [t.strip() for t in tokenized_seq.split(",")]
            
            if len(split_line) == 0:
                continue
            
            # +2 for CLS and SEP tokens
            if len(split_line) + 2 > max_bgc_length:
                continue
                
            bgc_token = ["CLS"]
            for t in split_line:
                if t in token_set:
                    bgc_token.append(t)
                else:
                    bgc_token.append("UNK")
            bgc_token.append("SEP")
            
            # Vectorized padding logic avoiding loop
            pad_length = max_bgc_length - len(bgc_token)
            if pad_length > 0:
                bgc_token.extend(["PAD"] * pad_length)
                   
            bgc_names.append(bgc_name)           
            bgc_tokens.append(bgc_token)
            
        conn.close()
    except Exception as e:
        print(f"Warning: Failed to load sequence data from {db_path} - {e}")
        
    print(str(len(bgc_tokens)) + " BGCs under length threshold")
    return bgc_tokens, bgc_names


# ---------------------------------------------------------------------------
# Multitask fine-tuning (run_multitask.py)
# ---------------------------------------------------------------------------

# Values that mean "no label for this BGC" in a multitask label file
MISSING_VALUES = {"", "na", "n/a", "nan", "none", "null", "-", "?", "missing"}

TASK_TYPES = ("regression", "multilabel", "multiclass")


def _is_missing(value):
    return value.strip().lower() in MISSING_VALUES


# Accepted in the use_pos_weights column of the task spec file
TRUE_VALUES = {"1", "true", "yes", "y", "t", "on"}
FALSE_VALUES = {"0", "false", "no", "n", "f", "off"}


def _parse_use_pos_weights(value, spec_file_path, line_number, task_type, task_name):
    """
    The use_pos_weights column of one task: True, False, or None for "follow the
    --use_pos_weights command-line flag" (blank, or the column left out).
    """
    if value == "":
        return None
    key = value.strip().lower()
    if key in TRUE_VALUES:
        parsed = True
    elif key in FALSE_VALUES:
        parsed = False
    else:
        raise ValueError(f"{spec_file_path} line {line_number}: use_pos_weights {value!r} is not 1 or 0 "
                         f"(also accepted: {', '.join(sorted(TRUE_VALUES | FALSE_VALUES))})")
    if task_type == "regression":
        print(f"Warning: {spec_file_path} line {line_number}: use_pos_weights is set on the regression task "
              f"{task_name!r}, where it does nothing; it only applies to multilabel and multiclass tasks.")
        return None
    return parsed


def _parse_head_lr_scale(value, spec_file_path, line_number):
    """
    The head_lr_scale column of one task: a multiplier on the learning rate of that
    task's head only (1.0 when blank or the column is left out). Below 1 trains the head
    more slowly, which delays the epoch at which it starts overfitting.
    """
    if value == "":
        return 1.0
    try:
        scale = float(value)
    except ValueError:
        raise ValueError(f"{spec_file_path} line {line_number}: head_lr_scale {value!r} is not a number")
    if not scale > 0:
        raise ValueError(f"{spec_file_path} line {line_number}: head_lr_scale must be > 0, got {scale} "
                         "(0 would freeze the head; drop the task instead)")
    return scale


# Accepted in the eval_metrics column of the task spec file, mapped to the stored value
EVAL_METRICS_VALUES = {
    "per_class": "per_class", "per-class": "per_class", "class": "per_class",
    "classes": "per_class", "by_class": "per_class", "individual": "per_class",
    "averaged": "averaged", "average": "averaged", "avg": "averaged", "overall": "averaged",
    "both": "both", "all": "both",
}


def _parse_eval_metrics(value, spec_file_path, line_number, task_type, task_name):
    """
    The eval_metrics column of one task: how --evaluate_only reports a classification
    task, "per_class" (default), "averaged" or "both". Regression tasks have no classes
    to average over, so a value there is ignored with a warning.
    """
    if value == "":
        return "per_class"
    key = value.strip().lower().replace(" ", "_")
    if key not in EVAL_METRICS_VALUES:
        raise ValueError(f"{spec_file_path} line {line_number}: eval_metrics {value!r} is not one of "
                         f"per_class, averaged, both (also accepted: "
                         f"{', '.join(sorted(EVAL_METRICS_VALUES))})")
    parsed = EVAL_METRICS_VALUES[key]
    if task_type == "regression":
        print(f"Warning: {spec_file_path} line {line_number}: eval_metrics is set on the regression task "
              f"{task_name!r}, where it does nothing; it only applies to multilabel and multiclass tasks.")
        return "per_class"
    return parsed


def parse_multitask_spec(spec_file_path):
    """
    Parses the task spec CSV of run_multitask.py: one row per task, pointing at a label
    file and saying what kind of task it holds.

    Required columns (header, in any order): label_file, task_type
        label_file  path to the label CSV (absolute, relative to the working directory,
                    or relative to the spec file's own directory)
        task_type   regression, multilabel or multiclass
    Optional columns:
        task_name   name used in logs, metrics and saved outputs (default: the label
                    file name without its extension)
        weight      weight of this task's loss in the total loss (default 1.0)
        use_pos_weights  1 or 0: whether this classification task weights its classes by
                    how rare they are, as --use_pos_weights does in run_classification.py.
                    Blank (or the column left out) means "follow --use_pos_weights", so
                    the command line sets the default and this column overrides it per
                    task. Only used by multilabel and multiclass tasks; a value on a
                    regression task is ignored with a warning.
        head_lr_scale  multiplier on the learning rate of this task's head, 1.0 by
                    default. Below 1 the head learns more slowly, so it reaches its best
                    validation loss later; use it on a task that starts overfitting well
                    before the others. It applies to that head's own layers only, never
                    to the shared trunk or the encoder, so it does not slow the other
                    tasks down. A task's loss weight is a poor substitute: AdamW
                    normalizes by the gradient size, so scaling a task's loss leaves the
                    speed of its own head roughly unchanged and only shifts that task's
                    pull on the shared trunk.
        eval_metrics  how --evaluate_only reports a classification task:
                    per_class (default) one row per label or class, as now
                    averaged     micro- and macro-averaged metrics over the task's
                                 classes, the same set run_classification.py writes
                    both         both of the above
                    Ignored (with a warning) on a regression task, which has no classes
                    to average over. It does not affect the metrics written at the end of
                    a training run, which stay per-class.
    Column aliases: file/path/labels for label_file, type/task for task_type,
    name for task_name, loss_weight for weight, class_weights/use_class_weights/
    pos_weights for use_pos_weights, lr_scale/head_lr/head_learning_rate_scale for
    head_lr_scale, metrics/metric_mode/eval_metric_mode for eval_metrics.

    Returns:
        tasks (list): one dict per task with keys label_file, task_type, task_name,
                      weight, use_pos_weights (True, False or None for "follow the
                      command line"), head_lr_scale, eval_metrics
    """
    aliases = {"file": "label_file", "path": "label_file", "labels": "label_file",
               "type": "task_type", "task": "task_type", "name": "task_name",
               "loss_weight": "weight", "class_weights": "use_pos_weights",
               "use_class_weights": "use_pos_weights", "pos_weights": "use_pos_weights",
               "class_weighting": "use_pos_weights", "lr_scale": "head_lr_scale",
               "head_lr": "head_lr_scale", "head_learning_rate_scale": "head_lr_scale",
               "metrics": "eval_metrics", "metric_mode": "eval_metrics",
               "eval_metric_mode": "eval_metrics"}
    if not os.path.isfile(spec_file_path):
        raise FileNotFoundError(f"Task spec file not found: {spec_file_path}")
    spec_dir = os.path.dirname(os.path.abspath(spec_file_path))

    tasks = []
    with open(spec_file_path, newline="") as spec_file:
        reader = csv.DictReader(spec_file)
        if reader.fieldnames is None:
            raise ValueError(f"{spec_file_path} is empty; expected a header with label_file,task_type")
        columns = {}
        for field in reader.fieldnames:
            key = (field or "").strip().lower().replace(" ", "_")
            columns[field] = aliases.get(key, key)
        if "label_file" not in columns.values() or "task_type" not in columns.values():
            raise ValueError(f"{spec_file_path} must have a label_file column and a task_type column "
                             f"(found: {', '.join(str(f) for f in reader.fieldnames)})")
        for line_number, row in enumerate(reader, start=2):
            values = {columns[field]: (value or "").strip() for field, value in row.items() if field in columns}
            label_file = values.get("label_file", "")
            if not label_file:  # blank line
                continue
            task_type = values.get("task_type", "").lower()
            if task_type not in TASK_TYPES:
                raise ValueError(f"{spec_file_path} line {line_number}: task_type {task_type!r} is not one of "
                                 f"{', '.join(TASK_TYPES)}")
            if not os.path.isfile(label_file):
                in_spec_dir = os.path.join(spec_dir, label_file)
                if not os.path.isfile(in_spec_dir):
                    raise FileNotFoundError(f"{spec_file_path} line {line_number}: label file not found: "
                                            f"{label_file} (also looked in {spec_dir})")
                label_file = in_spec_dir
            weight = values.get("weight", "")
            try:
                weight = 1.0 if weight == "" else float(weight)
            except ValueError:
                raise ValueError(f"{spec_file_path} line {line_number}: weight {weight!r} is not a number")
            if weight < 0:
                raise ValueError(f"{spec_file_path} line {line_number}: weight must be >= 0, got {weight}")
            task_name = values.get("task_name", "") or os.path.splitext(os.path.basename(label_file))[0]
            use_pos_weights = _parse_use_pos_weights(
                values.get("use_pos_weights", ""), spec_file_path, line_number, task_type, task_name)
            head_lr_scale = _parse_head_lr_scale(
                values.get("head_lr_scale", ""), spec_file_path, line_number)
            eval_metrics = _parse_eval_metrics(
                values.get("eval_metrics", ""), spec_file_path, line_number, task_type, task_name)
            tasks.append({"label_file": label_file, "task_type": task_type,
                          "task_name": task_name, "weight": weight,
                          "use_pos_weights": use_pos_weights,
                          "head_lr_scale": head_lr_scale,
                          "eval_metrics": eval_metrics})

    if not tasks:
        raise ValueError(f"{spec_file_path} lists no tasks")
    names = [task["task_name"] for task in tasks]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{spec_file_path}: task names must be unique, repeated: {', '.join(duplicates)}")
    return tasks


def _read_label_rows(label_file_path):
    """
    Reads a label CSV: returns (output_names, rows) where rows is a list of
    (bgc_id, [value strings]). A header line is recognized by its first field being
    bgc_id (as the single-task label files); without one the columns are numbered from
    0 and every line is data. The first row of a repeated bgc_id wins, as
    parse_classification_file.
    """
    with open(label_file_path, newline="") as label_file:
        lines = [line.replace("\n", "").replace("\r", "") for line in label_file]
    lines = [line for line in lines if line.strip() != ""]
    if not lines:
        raise ValueError(f"{label_file_path} is empty")

    output_names, rows, seen = None, [], set()
    for line in lines:
        split_line = line.split(",")
        if output_names is None and split_line[0].strip().lower() == "bgc_id":
            output_names = [name.strip() for name in split_line[1:]]
            continue
        bgc_name = split_line[0].strip()
        if bgc_name in seen:
            continue
        seen.add(bgc_name)
        rows.append((bgc_name, [value.strip() for value in split_line[1:]]))

    if not rows:
        raise ValueError(f"{label_file_path} has a header but no labeled BGCs")
    n_columns = len(rows[0][1])
    if output_names is None:
        output_names = [str(i) for i in range(n_columns)]
    for bgc_name, values in rows:
        if len(values) != len(output_names):
            raise ValueError(f"{label_file_path}: {bgc_name} has {len(values)} values but the file has "
                             f"{len(output_names)} columns")
    if n_columns == 0:
        raise ValueError(f"{label_file_path} has no value columns (expected bgc_id,<value>,...)")
    return output_names, rows


def parse_multitask_label_file(label_file_path, task_type):
    """
    Parses one label file of a multitask run. Missing values (see MISSING_VALUES, e.g. an
    empty field or NA) are kept as NaN for regression and multilabel, and as -1 for
    multiclass, so the loss can skip them; a BGC that is not in the file at all has no
    label for the task.

    regression: bgc_id,<target>,... float values.
    multilabel: bgc_id,<label>,... 0/1 values, one per label.
    multiclass: either bgc_id,<class> with one column holding the class of each BGC (the
        classes are the distinct values, sorted), or bgc_id,<class1>,... one-hot columns
        (the class is the column equal to 1; a row of all zeros is missing).

    Returns:
        output_names (list): targets (regression), labels (multilabel) or classes (multiclass)
        bgc_values (dict): bgc_id -> list of float values (regression, multilabel), or
                           bgc_id -> int class index, -1 when missing (multiclass)
    """
    if task_type not in TASK_TYPES:
        raise ValueError(f"Unknown task type {task_type!r}; expected one of {', '.join(TASK_TYPES)}")
    output_names, rows = _read_label_rows(label_file_path)

    if task_type == "regression":
        bgc_values = {}
        for bgc_name, values in rows:
            parsed = []
            for name, value in zip(output_names, values):
                if _is_missing(value):
                    parsed.append(float("nan"))
                    continue
                try:
                    parsed.append(float(value))
                except ValueError:
                    raise ValueError(f"{label_file_path}: {bgc_name} has value {value!r} for target {name}, "
                                     "which is not a number")
            bgc_values[bgc_name] = parsed
        return output_names, bgc_values

    if task_type == "multilabel":
        bgc_values = {}
        for bgc_name, values in rows:
            parsed = []
            for name, value in zip(output_names, values):
                if _is_missing(value):
                    parsed.append(float("nan"))
                    continue
                try:
                    label = float(value)
                except ValueError:
                    raise ValueError(f"{label_file_path}: {bgc_name} has value {value!r} for label {name}, "
                                     "expected 0 or 1")
                if label not in (0.0, 1.0):
                    raise ValueError(f"{label_file_path}: {bgc_name} has value {value!r} for label {name}, "
                                     "expected 0 or 1")
                parsed.append(label)
            bgc_values[bgc_name] = parsed
        return output_names, bgc_values

    # multiclass
    if len(output_names) == 1:  # one column holding the class of each BGC
        classes = sorted({values[0] for _, values in rows if not _is_missing(values[0])})
        if not classes:
            raise ValueError(f"{label_file_path}: no BGC has a class")
        index_of = {class_name: i for i, class_name in enumerate(classes)}
        bgc_values = {bgc_name: (-1 if _is_missing(values[0]) else index_of[values[0]])
                      for bgc_name, values in rows}
        return classes, bgc_values

    bgc_values = {}  # one-hot columns
    for bgc_name, values in rows:
        positives = []
        for i, (name, value) in enumerate(zip(output_names, values)):
            if _is_missing(value):
                continue
            try:
                label = float(value)
            except ValueError:
                raise ValueError(f"{label_file_path}: {bgc_name} has value {value!r} for class {name}, "
                                 "expected 0 or 1 (one-hot) in a multiclass file with more than one column")
            if label not in (0.0, 1.0):
                raise ValueError(f"{label_file_path}: {bgc_name} has value {value!r} for class {name}, "
                                 "expected 0 or 1 (one-hot) in a multiclass file with more than one column")
            if label == 1.0:
                positives.append(i)
        if len(positives) > 1:
            raise ValueError(f"{label_file_path}: {bgc_name} is 1 for {len(positives)} classes "
                             f"({', '.join(output_names[i] for i in positives)}); a multiclass task allows one "
                             "class per BGC (use task_type multilabel for more than one)")
        bgc_values[bgc_name] = positives[0] if positives else -1  # all zeros: no class, treated as missing
    return output_names, bgc_values


def load_multitask_labels(tasks, allowed_names=None):
    """
    Reads every task's label file (parse_multitask_spec output) and merges them on bgc_id.

    A BGC that appears in any label file is kept; the tasks whose files do not list it
    have no label for it, and the loss and metrics skip those tasks for that BGC.

    Returns:
        task_labels (list): one dict per task, in task order, with keys
            output_names, bgc_values (as parse_multitask_label_file)
        all_names (dict): bgc_id -> None for every labeled BGC, in first-seen order
                          (a dict so it can be passed to load_labeled_token_id_matrix)
    """
    task_labels, all_names = [], {}
    for task in tasks:
        output_names, bgc_values = parse_multitask_label_file(task["label_file"], task["task_type"])
        if allowed_names is not None:
            bgc_values = {name: value for name, value in bgc_values.items() if name in allowed_names}
        task_labels.append({"output_names": output_names, "bgc_values": bgc_values})
        for name in bgc_values:
            all_names.setdefault(name, None)
    if not all_names:
        raise ValueError("No labeled BGCs in any of the label files"
                         + (" after filtering with --bgc_list" if allowed_names is not None else ""))
    return task_labels, all_names


def multitask_arrays(task, task_label, bgc_names):
    """
    Target and mask arrays for one task, for the BGCs in bgc_names (the rows of the
    token matrix, in order).

    Missing values are stored as 0 in the target array and 0 in the mask, so no NaN ever
    reaches the loss (NaN in a masked-out element still poisons the gradient through
    torch.where). The mask says which elements have a label; the raw array keeps NaN for
    the regression scaling, which ignores missing values.

    Returns:
        targets (np.ndarray): (n_bgcs, n_outputs) float32 for regression and multilabel,
                              (n_bgcs,) int64 class indices for multiclass
        mask (np.ndarray): (n_bgcs, n_outputs) float32 for regression and multilabel,
                           (n_bgcs,) float32 for multiclass; 1 where a label is present
        raw (np.ndarray or None): (n_bgcs, n_outputs) float64 with NaN for missing,
                                  for regression tasks (target scaling); None otherwise
    """
    bgc_values = task_label["bgc_values"]
    n_outputs = len(task_label["output_names"])

    if task["task_type"] == "multiclass":
        targets = np.zeros(len(bgc_names), dtype=np.int64)
        mask = np.zeros(len(bgc_names), dtype=np.float32)
        for i, name in enumerate(bgc_names):
            class_index = bgc_values.get(name, -1)
            if class_index >= 0:
                targets[i] = class_index
                mask[i] = 1.0
        return targets, mask, None

    raw = np.full((len(bgc_names), n_outputs), np.nan, dtype=np.float64)
    for i, name in enumerate(bgc_names):
        if name in bgc_values:
            raw[i] = bgc_values[name]
    mask = np.isfinite(raw).astype(np.float32)
    targets = np.nan_to_num(raw, nan=0.0).astype(np.float32)
    return targets, mask, (raw if task["task_type"] == "regression" else None)
