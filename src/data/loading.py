# -*- coding: utf-8 -*-

import os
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


def load_token_id_matrix(db_path, token_list, max_bgc_length):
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

    Returns:
        padded_bgcs (np.ndarray): int32 array (n_bgcs, max_bgc_length).
        n_loaded (int): Number of non-empty sequences read (before the length filter).
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    encode = _token_encoder(token_list, max_bgc_length)

    n_loaded = 0
    encoded = []
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            cursor = conn.execute(
                "SELECT tokenized_sequence FROM RegionSequences "
                "WHERE tokenized_sequence IS NOT NULL AND tokenized_sequence != ''"
            )
            for (tokenized_seq,) in cursor:
                n_tokens, ids = encode(tokenized_seq)
                if n_tokens == 0:
                    continue
                n_loaded += 1
                if ids is not None:
                    encoded.append(ids)
    except sqlite3.Error as e:
        raise RuntimeError(f"Failed to load data from SQLite database {db_path}: {e}") from e

    return _pad(encoded, max_bgc_length), n_loaded


def bgc_name_candidates(row_id, refseq_assembly, locus, region):
    """
    Names a RegionSequences row can be referred to by in a label file, most specific
    first. For a row with locus "BGC0000002.1", region 1 these are:
        BGC0000002.1.region001, BGC0000002.1_region001, BGC0000002.region001,
        BGC0000002_region001, BGC0000002.1, BGC0000002, <row id>
    and the same with refseq_assembly in place of locus (skipped when "UNKNOWN").
    The version suffix (".1") is dropped so MIBiG IDs such as "BGC0000002" match.
    """
    bases = []
    for b in (locus, refseq_assembly):
        if b and b != "UNKNOWN":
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


def load_labeled_token_id_matrix(db_path, token_list, max_bgc_length, labels, allowed_names=None):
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

    Returns:
        padded_bgcs (np.ndarray): int32 (n_bgcs, max_bgc_length)
        bgc_names (list): label ID of each row of padded_bgcs
        stats (dict): matched / too_long / duplicate_matches / unmatched_labels counts
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    encode = _token_encoder(token_list, max_bgc_length)
    wanted = set(labels) if allowed_names is None else set(labels) & set(allowed_names)

    used = set()
    encoded, bgc_names = [], []
    stats = {"matched": 0, "too_long": 0, "duplicate_matches": 0}
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            cursor = conn.execute(
                "SELECT id, refseq_assembly, locus, region, tokenized_sequence FROM RegionSequences "
                "WHERE tokenized_sequence IS NOT NULL AND tokenized_sequence != '' ORDER BY id"
            )
            for row_id, refseq, locus, region, tokenized_seq in cursor:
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
    except sqlite3.Error as e:
        raise RuntimeError(f"Failed to load data from SQLite database {db_path}: {e}") from e

    stats["unmatched_labels"] = len(wanted - used)
    return _pad(encoded, max_bgc_length), bgc_names, stats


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
