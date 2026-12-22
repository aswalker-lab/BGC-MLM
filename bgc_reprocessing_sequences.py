"""
bgc_reprocessing_sequences.py

Same pipeline as bgc_reprocessing.py (identical tokenization, overlap resolution,
metadata and TokenList), plus the amino acid sequence of every PFAM domain that
survives overlap resolution and becomes a token.

Schema added on top of bgc_reprocessing.py's (TokenList, GenomicMetadata,
RegionSequences are unchanged, so existing loaders keep working):

    DomainSequences(seq_hash PRIMARY KEY, sequence, length)
        one row per *unique* amino acid sequence, so a protein language model
        only has to encode each distinct domain sequence once.

    RegionDomains(region_id, token_index, pfam, seq_hash, gene, start, end, strand)
        one row per domain token. region_id -> RegionSequences.id and
        token_index is the 0-based position of that token in
        RegionSequences.tokenized_sequence.split(", "), so every PFAM token in
        a tokenized sequence maps to exactly one row here, and from there to
        its sequence in DomainSequences. <gene>/<short-gap>/<long-gap> tokens
        have no row (their indices are simply absent).

Linking tokens to sequences for a region:

    SELECT rd.token_index, rd.pfam, ds.sequence
    FROM RegionDomains rd LEFT JOIN DomainSequences ds USING (seq_hash)
    WHERE rd.region_id = ? ORDER BY rd.token_index;

--fasta writes every unique sequence to a FASTA file (header = seq_hash) ready
to be fed to a protein language model; embeddings can then be keyed by seq_hash.
"""

import os
import re
import sqlite3
import time
import hashlib
from datetime import timedelta
import multiprocessing as mp
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from Bio import SeqIO
import argparse
from tqdm import tqdm
import sys

# Parse command line arguments
parser = argparse.ArgumentParser(
    description="Process BGC GenBank files into tokens plus PFAM domain amino acid sequences.",
    epilog="Modes: 'pretrain' (default) reads antiSMASH output directories (region files whose names contain "
           "'region', plus a 'genomic' file per directory for metadata) and computes PFAM prevalence from the input. "
           "'finetune' treats every input file as one BGC (any file name, e.g. MIBiG BGC0000001.gbk), stores the "
           "file name without extension as the BGC ID (locus column), and takes PFAM prevalence from --reference_db "
           "(the pretraining database), so overlapping domains are resolved exactly as for pretraining.")
parser.add_argument("-i", "--input", default="gbk_file_paths.txt", help="Input text file containing paths")
parser.add_argument("-o", "--output", default="bgc_embeddings.db", help="Output SQLite database name")
parser.add_argument("--mode", choices=["pretrain", "finetune"], default="pretrain",
                    help="pretrain (default) or finetune (see below)")
parser.add_argument("--reference_db", default=None,
                    help="finetune mode: pretraining database whose TokenList prevalence is used (required)")
parser.add_argument("--fasta", default=None,
                    help="also write every unique domain sequence to this FASTA file (header = seq_hash)")
args = parser.parse_args()

# --- CONFIGURATION ---
FILE_PATHS_TXT = args.input
DATABASE_NAME = args.output
MODE = args.mode
REFERENCE_DB = args.reference_db
FASTA_OUT = args.fasta
SHORT_GAP_THRESHOLD = 50   # Base pairs
LONG_GAP_THRESHOLD = 500   # Base pairs
OVERLAP_FRACTION = 0.5     # 50% overlap

# --- PASS 1: FAST PREVALENCE COUNTING ---
def pass1_worker(path: str) -> Dict[str, int]:
    """ Reads a single file and returns a dict of PFAM counts. """
    if "region" not in os.path.basename(path):
        return None

    pfam_regex = re.compile(r'(PF\d{5})')
    counts = {}

    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                for pfam in pfam_regex.findall(line):
                    counts[pfam] = counts.get(pfam, 0) + 1
        return counts
    except Exception:
        return None

def calculate_global_prevalence(file_paths: List[str]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Rapidly scans only region files using regex to count global PFAM prevalence and total counts.
    Bypassing Biopython here saves hours/days of compute time.
    Uses multiprocessing.
    """
    print("Starting Pass 1: Calculating global PFAM prevalence and counts...")
    prevalence = {}
    counts = {}

    with mp.Pool(processes=max(1, mp.cpu_count() - 1)) as pool:
        # Added tqdm for Pass 1. mininterval=15 ensures Slurm logs are updated roughly 4 times a minute
        for result in tqdm(pool.imap_unordered(pass1_worker, file_paths, chunksize=100),
                           total=len(file_paths),
                           desc="Pass 1 (Regex)",
                           mininterval=15.0,
                           ascii=True,
                           file=sys.stdout):
            if result:
                for pfam, count in result.items():
                    counts[pfam] = counts.get(pfam, 0) + count
                    prevalence[pfam] = prevalence.get(pfam, 0) + 1

    print(f"Pass 1 Complete. Found {len(prevalence)} unique PFAMs.")
    return prevalence, counts

# --- PASS 2: WORKER LOGIC ---
def resolve_overlap(feat1: Dict, feat2: Dict, prevalence: Dict[str, int]) -> Dict:
    """
    Resolves overlaps between two domains based on user-defined prevalence rules.
    Returns the domain that should be kept.
    """
    pfam1, pfam2 = feat1['pfam'], feat2['pfam']
    prev1, prev2 = prevalence.get(pfam1, 0), prevalence.get(pfam2, 0)

    # Rule 1: < 1000 excluded if other is much higher (assumed >= 1000)
    if prev1 < 1000 and prev2 >= 1000: return feat2
    if prev2 < 1000 and prev1 >= 1000: return feat1

    # Rule 2: Encompassing
    len1 = feat1['end'] - feat1['start']
    len2 = feat2['end'] - feat2['start']

    f1_encompasses = (feat1['start'] <= feat2['start'] and feat1['end'] >= feat2['end'])
    f2_encompasses = (feat2['start'] <= feat1['start'] and feat2['end'] >= feat1['end'])

    if f1_encompasses:
        return feat2 if prev2 >= 2000 else feat1
    if f2_encompasses:
        return feat1 if prev1 >= 2000 else feat2

    # Fallback: keep the larger domain, or higher prevalence if same size
    if len1 != len2:
        return feat1 if len1 > len2 else feat2
    return feat1 if prev1 >= prev2 else feat2

# --- DOMAIN AMINO ACID SEQUENCES ---
AA_CLEAN_RE = re.compile(r'[^A-Za-z*]')

def sequence_hash(sequence: str) -> str:
    """ Stable key for a sequence: first 16 bytes of its SHA-256, as hex. """
    return hashlib.sha256(sequence.encode('ascii')).hexdigest()[:32]

def domain_translation(feat, record) -> Optional[str]:
    """
    Amino acid sequence of one PFAM_domain feature.
    antiSMASH writes a /translation qualifier on PFAM_domain features; that is used
    when present. Otherwise the feature is extracted from the record's nucleotide
    sequence (strand aware) and translated. Returns None if neither works.
    """
    for key in ('translation', 'aSDomain_translation'):
        for value in feat.qualifiers.get(key, []):
            seq = AA_CLEAN_RE.sub('', value).upper().rstrip('*')
            if seq:
                return seq
    try:
        nt = feat.extract(record.seq)
        if len(nt) < 3:
            return None
        # trim to a whole number of codons so Biopython does not warn on every domain
        nt = nt[:len(nt) - (len(nt) % 3)]
        seq = str(nt.translate()).upper().rstrip('*')
        return seq or None
    except Exception:
        return None

def tokenize_record(record, prevalence: Dict[str, int],
                    with_sequences: bool = True) -> Tuple[List[str], List[str], List[Dict]]:
    """
    Tokenizes one antiSMASH-annotated GenBank record (used by both modes):
    PFAM domains from db_xref qualifiers, sorted by position, overlapping domains
    (> OVERLAP_FRACTION of the shorter one) resolved with resolve_overlap using
    `prevalence`, then <gene>/<short-gap>/<long-gap> tokens between domains.

    Returns (tokens, bgc_products, domains).
      tokens    -- as in bgc_reprocessing.py; empty if the record has no PFAM domains
      domains   -- one dict per kept domain, in token order, with 'token_index'
                   (its position in `tokens`), 'pfam', 'gene', 'start', 'end',
                   'strand' and 'sequence' (None if no translation was available)
    """
    raw_domains = []
    bgc_products = []

    # Extract domains
    for feat in record.features:
        pfam_id = None

        if feat.type == "cand_cluster" and bgc_products == []:
            bgc_products = feat.qualifiers.get('product', ['ERR'])
            continue

        # Search for PFAM ID in qualifiers using regex for robustness
        for db_xref in feat.qualifiers.get('db_xref', []):
            match = re.search(r'(PF\d{5})', db_xref)
            if match:
                pfam_id = match.group(1)
                break

        if pfam_id:
            locus_tag = feat.qualifiers.get('locus_tag', [None])[0]
            raw_domains.append({
                'pfam': pfam_id,
                'start': int(feat.location.start),
                'end': int(feat.location.end),
                'gene': locus_tag,
                'strand': feat.location.strand,
                'sequence': domain_translation(feat, record) if with_sequences else None
            })

    if not raw_domains:
        return [], bgc_products, []

    # Sort strictly by genomic coordinate
    raw_domains.sort(key=lambda x: x['start'])

    # 3. Resolve Overlaps
    resolved_domains = []
    for current in raw_domains:
        if not resolved_domains:
            resolved_domains.append(current)
            continue

        prev = resolved_domains[-1]
        overlap = max(0, min(prev['end'], current['end']) - max(prev['start'], current['start']))

        if overlap > 0:
            shorter_len = min(prev['end'] - prev['start'], current['end'] - current['start'])
            if shorter_len > 0 and (overlap / shorter_len) > OVERLAP_FRACTION:
                # Resolve and replace the last accepted domain with the winner
                winner = resolve_overlap(prev, current, prevalence)
                resolved_domains[-1] = winner
                continue

        resolved_domains.append(current)

    # 4. Tokenize with Gaps and Genes
    tokens = []
    domains = []
    last_gene = None
    last_end = 0

    for d in resolved_domains:
        if last_gene is not None:
            if d['gene'] != last_gene:
                tokens.append("<gene>")
            else:
                gap = d['start'] - last_end
                if gap > LONG_GAP_THRESHOLD:
                    tokens.append("<long-gap>")
                elif gap > SHORT_GAP_THRESHOLD:
                    tokens.append("<short-gap>")

        domains.append(dict(d, token_index=len(tokens)))
        tokens.append(d['pfam'])
        last_gene = d['gene']
        last_end = d['end']
    return tokens, bgc_products, domains

# --- GENOME METADATA FROM GENBANK HEADERS ---
# Assembly accession, e.g. GCF_013410065.1 (in DBLINK or in the antiSMASH output directory name)
ASSEMBLY_RE = re.compile(r'(GC[AF]_\d{9}\.\d+)')
# WGS contig accessions: 4-letter prefix + 2-digit version + 6+ digit contig number
# (e.g. NZ_FHGO02000014) or 6-letter prefix + 2-digit version + 7+ digit contig number
WGS_ACCESSION_RE = re.compile(r'^(?:NZ_)?(?:[A-Z]{4}\d{8,}|[A-Z]{6}\d{9,})(?:\.\d+)?$')
# antiSMASH shortens record names longer than 16 characters to e.g. "c00001_NZ_JACC..";
# only WGS-style accessions are that long, and the 4-letter WGS prefix is still visible
TRUNCATED_WGS_NAME_RE = re.compile(r'^c\d+_(?:NZ_)?[A-Z]{4}')
# Accessions for complete replicons: RefSeq NC_, GenBank/DDBJ CP and AP (and their NZ_ copies)
COMPLETE_ACCESSION_RE = re.compile(r'^(?:NC_|NZ_CP|CP|NZ_AP|AP)\d{6}(?:\.\d+)?$')
COMPLETE_DEFINITION_RE = re.compile(r'complete (?:genome|sequence|chromosome)', re.IGNORECASE)
DRAFT_DEFINITION_RE = re.compile(
    r'whole genome shotgun|\bWGS\b|contig|scaffold|draft|NODE_\d|unplaced|unlocalized|partial',
    re.IGNORECASE)
COMPLETENESS_FULL_RE = re.compile(r'COMPLETENESS:\s*full\s+length', re.IGNORECASE)
COMPLETENESS_INCOMPLETE_RE = re.compile(r'COMPLETENESS:\s*incomplete', re.IGNORECASE)
# Words in a DEFINITION that end a strain name ("... strain NSP M-1 chromosome, complete genome")
STRAIN_STOP_RE = re.compile(
    r'^(?:chromosome|plasmid|contig|scaffold|genome|complete|whole|unplaced|unlocalized|'
    r'node|map|genomic|dna|sequence|draft|partial)', re.IGNORECASE)

def strain_from_definition(definition: str) -> str:
    """ Strain name after 'strain' or 'str.' in a DEFINITION line, or UNKNOWN. """
    match = re.search(r'\b(?:strain|str\.)\s+([^,]+)', definition or "")
    if not match:
        return "UNKNOWN"
    words = []
    for word in match.group(1).split():
        if STRAIN_STOP_RE.match(word):
            break
        words.append(word)
    return " ".join(words).rstrip(".") or "UNKNOWN"

def record_completeness_signals(record) -> Tuple[List[str], List[str]]:
    """
    Checks one GenBank record (a region file or the genomic file) for evidence that it
    is a complete replicon or a contig/scaffold of a draft assembly.
    Returns (complete_signals, contig_signals), lists of signal names.
    """
    complete, contig = [], []
    definition = record.description or ""
    comment = record.annotations.get('comment', "") or ""
    accessions = {record.id, record.name}
    accessions.update(record.annotations.get('accessions', []))
    accessions.discard(None)

    if COMPLETE_DEFINITION_RE.search(definition):
        complete.append("definition_complete")
    if DRAFT_DEFINITION_RE.search(definition):
        contig.append("definition_contig")
    if COMPLETENESS_FULL_RE.search(comment):
        complete.append("completeness_full_length")
    if COMPLETENESS_INCOMPLETE_RE.search(comment):
        contig.append("completeness_incomplete")
    if any(COMPLETE_ACCESSION_RE.match(a) for a in accessions):
        complete.append("complete_accession")
    if any(WGS_ACCESSION_RE.match(a) for a in accessions):
        contig.append("wgs_contig_accession")
    elif any(TRUNCATED_WGS_NAME_RE.match(a) for a in accessions):
        contig.append("truncated_wgs_name")
    return complete, contig

def genome_assembly_status(record_signals: List[Tuple[List[str], List[str]]]) -> Tuple[str, str]:
    """
    Combines the signals of all records of a genome into (assembly_status, assembly_evidence).
    Each record is 'complete' (only complete signals), 'contigs' (only contig signals) or
    undetermined (no signals, or conflicting ones). The genome is:
      contigs        if any record is 'contigs'
      complete       if every record is 'complete'
      not_determined otherwise (no records, or some records undetermined)
    """
    statuses = []
    signal_counts = {}
    for complete, contig in record_signals:
        for s in complete + contig:
            signal_counts[s] = signal_counts.get(s, 0) + 1
        if complete and not contig:
            statuses.append("complete")
        elif contig and not complete:
            statuses.append("contigs")
        else:
            statuses.append("undetermined")

    if "contigs" in statuses:
        status = "contigs"
    elif statuses and all(s == "complete" for s in statuses):
        status = "complete"
    else:
        status = "not_determined"
    evidence = (f"records={len(statuses)}; complete={statuses.count('complete')}; "
                f"contigs={statuses.count('contigs')}; undetermined={statuses.count('undetermined')}; "
                "signals: " + (", ".join(f"{s}({n})" for s, n in sorted(signal_counts.items())) or "none"))
    return status, evidence

def fill_metadata_from_record(genomic_data: Dict, record):
    """ Fills fields of genomic_data that are still UNKNOWN from a GenBank record's header. """
    if genomic_data['refseq'] == "UNKNOWN":
        for xref in record.dbxrefs:
            match = ASSEMBLY_RE.search(xref) if "Assembly:" in xref else None
            if match:
                genomic_data['refseq'] = match.group(1)
    if genomic_data['taxon'] == "UNKNOWN" and record.annotations.get('taxonomy'):
        genomic_data['taxon'] = "; ".join(record.annotations['taxonomy'])
    if genomic_data['source'] == "UNKNOWN" and record.annotations.get('source'):
        genomic_data['source'] = record.annotations['source']
    if genomic_data['strain'] == "UNKNOWN":
        for feat in record.features:
            if feat.type == "source" and 'strain' in feat.qualifiers:
                genomic_data['strain'] = feat.qualifiers['strain'][0]
                break
        else:
            genomic_data['strain'] = strain_from_definition(record.description)

def domain_rows(domains: List[Dict]) -> List[Dict]:
    """
    Turns tokenize_record's domains into rows ready for RegionDomains, hashing each
    sequence so identical sequences share one DomainSequences row.
    """
    rows = []
    for d in domains:
        seq = d.get('sequence')
        rows.append({
            'token_index': d['token_index'],
            'pfam': d['pfam'],
            'gene': d['gene'],
            'start': d['start'],
            'end': d['end'],
            'strand': d['strand'],
            'sequence': seq,
            'seq_hash': sequence_hash(seq) if seq else None,
        })
    return rows

def process_directory(directory: str, files: List[str], prevalence: Dict[str, int]) -> Tuple[Dict, List[Dict]]:
    """
    Worker function to process all files in a single terminal directory (one genome).
    Genome metadata comes from the genomic file if there is one; fields it does not give
    are filled from the region files' headers (ORGANISM lineage, SOURCE, DEFINITION),
    and the assembly accession from the directory name as a last resort.
    """
    genomic_file = next((f for f in files if "genomic" in os.path.basename(f) and "region" not in os.path.basename(f)), None)
    region_files = [f for f in files if "region" in os.path.basename(f)]

    genomic_data = {"refseq": "UNKNOWN", "taxon": "UNKNOWN", "source": "UNKNOWN", "strain": "UNKNOWN"}
    record_signals = []

    # 1. Parse Genomic File for Metadata
    if genomic_file:
        try:
            record = next(SeqIO.parse(genomic_file, "genbank"))
            fill_metadata_from_record(genomic_data, record)
            record_signals.append(record_completeness_signals(record))
        except Exception as e:
            # Replaced print with pass or logging to prevent log file spam during multiprocessing
            pass # Fail gracefully, fall back to the region files / UNKNOWN

    parsed_regions = []

    # 2. Parse Region Files (header metadata from every readable file, tokens only if it has PFAMs)
    for r_file in region_files:
        try:
            record = SeqIO.read(r_file, "genbank")
            fill_metadata_from_record(genomic_data, record)
            record_signals.append(record_completeness_signals(record))
            tokens, bgc_products, domains = tokenize_record(record, prevalence)
            if not tokens:
                continue

            region_id = 0
            match = re.search(r'region(\d{3})', os.path.basename(r_file))
            if match:
                region_id = match.group(1)

            parsed_regions.append({
                "locus": record.name,
                "tokenized": ", ".join(tokens),
                "region": int(region_id),
                "bgc_products": ", ".join(bgc_products),
                "domains": domain_rows(domains),
            })

        except Exception as e:
            continue

    # 3. Assembly accession from the directory name (e.g. .../GCF_013410065.1_ASM1341006v1_genomic/)
    if genomic_data['refseq'] == "UNKNOWN":
        found = ASSEMBLY_RE.findall(directory)
        # Otherwise a key unique to this directory, so genomes without an accession do not
        # collide on one "UNKNOWN" row in GenomicMetadata (refseq_assembly is its primary key)
        genomic_data['refseq'] = found[-1] if found else f"UNKNOWN:{directory}"

    genomic_data['assembly_status'], genomic_data['assembly_evidence'] = genome_assembly_status(record_signals)
    region_data_list = [dict(reg, refseq=genomic_data['refseq']) for reg in parsed_regions]
    return genomic_data, region_data_list

def worker_process(directory: str, files: List[str], prevalence: Dict[str, int], queue: mp.Queue):
    """ Worker entry point: processes a directory and puts results in the DB queue. """
    genomic_data, region_data_list = process_directory(directory, files, prevalence)
    queue.put(("GENOMIC", genomic_data))
    for reg in region_data_list:
        queue.put(("REGION", reg))

def worker_process_wrapper(args_tuple):
    """
    Wrapper function required to unpack arguments for pool.imap_unordered
    which is necessary for dynamic tqdm updates.
    """
    return worker_process(*args_tuple)

# --- DATABASE SCHEMA ---
def create_tables(cursor):
    """ The bgc_reprocessing.py schema plus the two domain sequence tables. """
    cursor.execute('''CREATE TABLE IF NOT EXISTS TokenList
                     (PFAM TEXT PRIMARY KEY, count INTEGER, prevalence INTEGER)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS GenomicMetadata
                     (refseq_assembly TEXT PRIMARY KEY, taxon TEXT, source TEXT, strain TEXT,
                      assembly_status TEXT, assembly_evidence TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS RegionSequences
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, refseq_assembly TEXT, locus TEXT,
                      region INTEGER, bgc_products TEXT, tokenized_sequence TEXT)''')
    # One row per unique amino acid sequence: a protein language model encodes each once.
    cursor.execute('''CREATE TABLE IF NOT EXISTS DomainSequences
                     (seq_hash TEXT PRIMARY KEY, sequence TEXT, length INTEGER)''')
    # One row per domain token. (region_id, token_index) identifies the token in
    # RegionSequences.tokenized_sequence.split(", ").
    cursor.execute('''CREATE TABLE IF NOT EXISTS RegionDomains
                     (region_id INTEGER, token_index INTEGER, pfam TEXT, seq_hash TEXT,
                      gene TEXT, start INTEGER, end INTEGER, strand INTEGER,
                      PRIMARY KEY (region_id, token_index))''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_regiondomains_hash ON RegionDomains (seq_hash)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_regiondomains_pfam ON RegionDomains (pfam)')

DOMAIN_SEQ_SQL = "INSERT OR IGNORE INTO DomainSequences (seq_hash, sequence, length) VALUES (?, ?, ?)"
REGION_DOMAIN_SQL = ("INSERT OR REPLACE INTO RegionDomains "
                     "(region_id, token_index, pfam, seq_hash, gene, start, end, strand) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
REGION_SQL = ("INSERT INTO RegionSequences (refseq_assembly, locus, region, bgc_products, tokenized_sequence) "
              "VALUES (?, ?, ?, ?, ?)")
GENOMIC_SQL = ("INSERT OR IGNORE INTO GenomicMetadata "
               "(refseq_assembly, taxon, source, strain, assembly_status, assembly_evidence) "
               "VALUES (?, ?, ?, ?, ?, ?)")

def insert_region(cursor, data: Dict) -> int:
    """
    Inserts one region and its domains, linked by RegionSequences.id.
    Regions are inserted one at a time (not with executemany) because the domain rows
    need the id SQLite assigns to the region.
    """
    cursor.execute(REGION_SQL, (data['refseq'], data['locus'], data['region'],
                                data['bgc_products'], data['tokenized']))
    region_id = cursor.lastrowid
    domains = data.get('domains') or []
    seq_rows = [(d['seq_hash'], d['sequence'], len(d['sequence']))
                for d in domains if d['seq_hash']]
    if seq_rows:
        cursor.executemany(DOMAIN_SEQ_SQL, seq_rows)
    cursor.executemany(REGION_DOMAIN_SQL,
                       [(region_id, d['token_index'], d['pfam'], d['seq_hash'],
                         d['gene'], d['start'], d['end'], d['strand']) for d in domains])
    return region_id

# --- DATABASE WRITER THREAD ---
def database_writer(queue: mp.Queue):
    """ Runs in a separate process, strictly pulling from the queue to avoid SQLite locks. """
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()
    create_tables(cursor)
    conn.commit()

    batch_size = 1000
    genomic_batch = []
    regions_since_commit = 0

    while True:
        msg = queue.get()
        if msg == "DONE":
            break

        m_type, data = msg
        if m_type == "GENOMIC":
            genomic_batch.append((data['refseq'], data['taxon'], data['source'], data['strain'],
                                  data['assembly_status'], data['assembly_evidence']))
        elif m_type == "REGION":
            insert_region(cursor, data)
            regions_since_commit += 1

        if regions_since_commit >= batch_size:
            cursor.executemany(GENOMIC_SQL, genomic_batch)
            conn.commit()
            genomic_batch.clear()
            regions_since_commit = 0

    # Final commit - Separated so genomic data commits even if regions are empty
    if genomic_batch:
        cursor.executemany(GENOMIC_SQL, genomic_batch)
    conn.commit()
    conn.close()

# --- UNIQUE SEQUENCE FASTA (input for a protein language model) ---
def write_fasta(database: str, fasta_path: str):
    """ Writes every unique domain sequence as >seq_hash, ready for a PLM. """
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn, \
            open(fasta_path, "w") as out:
        n = 0
        for seq_hash, sequence in conn.execute(
                "SELECT seq_hash, sequence FROM DomainSequences ORDER BY length"):
            out.write(f">{seq_hash}\n")
            for i in range(0, len(sequence), 60):
                out.write(sequence[i:i + 60] + "\n")
            n += 1
    print(f"Wrote {n} unique domain sequences to {fasta_path}")

def report_sequence_coverage(database: str):
    """ How many domain tokens got a sequence, and how many unique sequences there are. """
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn:
        total = conn.execute("SELECT COUNT(*) FROM RegionDomains").fetchone()[0]
        with_seq = conn.execute("SELECT COUNT(*) FROM RegionDomains WHERE seq_hash IS NOT NULL").fetchone()[0]
        unique = conn.execute("SELECT COUNT(*) FROM DomainSequences").fetchone()[0]
        lengths = conn.execute("SELECT MIN(length), AVG(length), MAX(length) FROM DomainSequences").fetchone()
    print(f"Domain tokens: {total} | with an amino acid sequence: {with_seq} "
          f"({(100.0 * with_seq / total if total else 0):.1f}%) | unique sequences: {unique}")
    if unique and lengths[0] is not None:
        print(f"Sequence length: min {lengths[0]}, mean {lengths[1]:.0f}, max {lengths[2]} residues")
    if total and with_seq < total:
        print("NOTE: domains without a sequence have seq_hash NULL in RegionDomains "
              "(no /translation qualifier and no usable nucleotide sequence in the record).")

# --- FINETUNE MODE ---
_FT_PREVALENCE = None

def _finetune_init(prevalence: Dict[str, int]):
    """ Pool initializer: share the reference prevalence with every worker once. """
    global _FT_PREVALENCE
    _FT_PREVALENCE = prevalence

def finetune_worker(path: str) -> Dict:
    """
    One input file = one BGC (any file name). Returns a dict with status
    "ok" (and the region data), "no_domains" or "error" (with the message), so that
    skipped files are reported instead of silently ignored.
    """
    bgc_id = os.path.splitext(os.path.basename(path))[0]
    try:
        record = SeqIO.read(path, "genbank")
        tokens, bgc_products, domains = tokenize_record(record, _FT_PREVALENCE)
    except Exception as e:
        return {"status": "error", "path": path, "message": f"{type(e).__name__}: {e}"}
    if not tokens:
        return {"status": "no_domains", "path": path, "message": "no PFAM domains with a PFxxxxx db_xref"}
    match = re.search(r'region(\d{3})', os.path.basename(path))
    return {"status": "ok", "path": path, "data": {
        "locus": bgc_id,
        "refseq": "UNKNOWN",
        "tokenized": ", ".join(tokens),
        "region": int(match.group(1)) if match else 0,
        "bgc_products": ", ".join(bgc_products),
        "record_name": record.name,
        "domains": domain_rows(domains),
    }}

def run_finetune():
    """
    Builds a database of fine-tuning BGCs with the same schema as pretraining.
    Differences from pretraining mode:
      - every input file is one BGC, whatever its name (pretraining mode only reads
        files containing "region" and would silently skip e.g. MIBiG BGC0000001.gbk)
      - locus = file name without extension (the BGC ID used in label files)
      - PFAM prevalence for overlap resolution comes from --reference_db, and its
        TokenList is copied into the output, so the counts are the pretraining counts
        (UNK is decided at training time from the pretraining token list file)
      - no genome metadata (refseq_assembly = "UNKNOWN", GenomicMetadata left empty)
      - skipped files are counted and listed in <output>.skipped.txt
    """
    starttime = time.perf_counter()
    if not REFERENCE_DB or not os.path.isfile(REFERENCE_DB):
        sys.exit("finetune mode needs --reference_db <pretraining database> (file not found: "
                 f"{REFERENCE_DB})")
    if os.path.exists(DATABASE_NAME):
        sys.exit(f"{DATABASE_NAME} already exists. Delete it or choose another --output "
                 "(rows would otherwise be appended to the existing database).")

    with sqlite3.connect(f"file:{REFERENCE_DB}?mode=ro", uri=True) as ref:
        token_data = ref.execute("SELECT PFAM, count, prevalence FROM TokenList").fetchall()
    if not token_data:
        sys.exit(f"TokenList in {REFERENCE_DB} is empty; is it the pretraining database?")
    prevalence = {pfam: prev for pfam, _, prev in token_data}
    print(f"Loaded prevalence of {len(prevalence)} PFAMs from {REFERENCE_DB}")

    with open(FILE_PATHS_TXT, 'r') as f:
        all_files = [line.strip() for line in f if line.strip()]
    print(f"Processing {len(all_files)} files (one BGC per file)...")

    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()
    create_tables(cursor)
    cursor.executemany("INSERT INTO TokenList (PFAM, count, prevalence) VALUES (?, ?, ?)", token_data)

    results = []
    with mp.Pool(processes=max(1, mp.cpu_count() - 1), initializer=_finetune_init, initargs=(prevalence,)) as pool:
        # imap (ordered) keeps database ids in input-file order
        for result in tqdm(pool.imap(finetune_worker, all_files, chunksize=20), total=len(all_files),
                           desc="Finetune BGCs", mininterval=15.0, ascii=True, file=sys.stdout):
            results.append(result)

    ok = [r["data"] for r in results if r["status"] == "ok"]
    for d in ok:
        insert_region(cursor, d)
    conn.commit()
    conn.close()

    # ---- report
    skipped = [r for r in results if r["status"] != "ok"]
    ids = [d["locus"] for d in ok]
    duplicate_ids = sorted({i for i in ids if ids.count(i) > 1}) if len(ids) != len(set(ids)) else []
    name_differs = [(d["locus"], d["record_name"]) for d in ok
                    if d["record_name"].split(".")[0] != d["locus"].split(".")[0]]
    unknown_pfams = sorted({t for d in ok for t in d["tokenized"].split(", ")
                            if t.startswith("PF") and t not in prevalence})
    print(f"BGCs written: {len(ok)} | no PFAM domains: {sum(r['status'] == 'no_domains' for r in results)} | "
          f"read errors: {sum(r['status'] == 'error' for r in results)}")
    if skipped:
        report = DATABASE_NAME + ".skipped.txt"
        with open(report, "w") as f:
            for r in skipped:
                f.write(f"{r['path']}\t{r['status']}\t{r['message']}\n")
        print(f"Skipped files listed in {report}")
    if duplicate_ids:
        print(f"WARNING: {len(duplicate_ids)} BGC IDs (file names) occur more than once, e.g. {duplicate_ids[:5]}")
    if name_differs:
        print(f"Note: {len(name_differs)} files have a GenBank record name different from the file name "
              f"(file name is used as the ID), e.g. {name_differs[:3]}")
    if unknown_pfams:
        print(f"Note: {len(unknown_pfams)} PFAMs are not in the reference TokenList (prevalence 0 for overlap "
              f"resolution; they will become UNK in training), e.g. {unknown_pfams[:5]}")
    if ok:
        # Models only accept BGCs with len(tokens) + 2 <= max_bgc_length (CLS/SEP); longer ones are skipped
        lengths = sorted(len(d["tokenized"].split(", ")) for d in ok)
        pct = lambda q: lengths[min(len(lengths) - 1, int(q * len(lengths)))]
        print(f"Tokens per BGC: median {pct(0.5)}, 90th percentile {pct(0.9)}, max {lengths[-1]}")
        print("BGCs usable with max_bgc_length = " + ", ".join(
            f"{m}: {sum(n + 2 <= m for n in lengths)}" for m in (100, 200, 300, 400, 512, 1024)))
    report_sequence_coverage(DATABASE_NAME)
    if FASTA_OUT:
        write_fasta(DATABASE_NAME, FASTA_OUT)
    print(f"\nPipeline Complete. Data saved to {DATABASE_NAME} ----- Time taken {timedelta(seconds=time.perf_counter()-starttime)}")


# --- MAIN EXECUTION ---
def run_pretrain():
    starttime = time.perf_counter()
    with open(FILE_PATHS_TXT, 'r') as f:
        all_files = [line.strip() for line in f if line.strip()]

    # Group files by their parent directory
    dir_to_files = {}
    for filepath in all_files:
        parent = os.path.dirname(filepath)
        if parent not in dir_to_files:
            dir_to_files[parent] = []
        dir_to_files[parent].append(filepath)

    # Pass 1: Global Prevalence and Counts
    prevalence_dict, counts_dict = calculate_global_prevalence(all_files)

    # Write TokenList to database
    print("Writing TokenList to database...")
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()
    create_tables(cursor)
    token_data = [(pfam, counts_dict[pfam], prevalence_dict[pfam]) for pfam in prevalence_dict]
    cursor.executemany("INSERT OR REPLACE INTO TokenList (PFAM, count, prevalence) VALUES (?, ?, ?)", token_data)
    conn.commit()
    conn.close()

    # Pass 2: Multiprocessing Setup
    manager = mp.Manager()
    db_queue = manager.Queue()

    # Start the DB writer thread
    writer_process = mp.Process(target=database_writer, args=(db_queue,))
    writer_process.start()

    # Dispatch workers
    print(f"\nStarting Pass 2: Processing {len(dir_to_files)} directories across {mp.cpu_count()} cores...")

    # Package arguments for the wrapper
    worker_args = [(directory, files, prevalence_dict, db_queue) for directory, files in dir_to_files.items()]

    with mp.Pool(processes=mp.cpu_count() - 1) as pool:
        # Use imap_unordered to allow tqdm to update as tasks finish.
        # mininterval=15.0 and ascii=True prevent massive, distorted Slurm log files.
        for _ in tqdm(pool.imap_unordered(worker_process_wrapper, worker_args),
                      total=len(worker_args),
                      desc="Pass 2 (Biopython)",
                      mininterval=15.0,
                      ascii=True,
                      file=sys.stdout):
            pass

    # Shutdown DB writer
    db_queue.put("DONE")
    writer_process.join()
    report_sequence_coverage(DATABASE_NAME)
    if FASTA_OUT:
        write_fasta(DATABASE_NAME, FASTA_OUT)
    print(f"\nPipeline Complete. Data saved to {DATABASE_NAME} ----- Time taken {timedelta(seconds=time.perf_counter()-starttime)}")


if __name__ == '__main__':
    if MODE == "finetune":
        run_finetune()
    else:
        run_pretrain()
