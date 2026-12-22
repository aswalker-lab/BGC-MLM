```sql
CREATE TABLE TokenList (
    PFAM TEXT PRIMARY KEY,
    count INTEGER,
    prevalence INTEGER
);

CREATE TABLE GenomicMetadata (
    refseq_assembly TEXT PRIMARY KEY, 
    taxon TEXT, 
    source TEXT, 
    strain TEXT,
    assembly_status TEXT,     -- complete | contigs | not_determined
    assembly_evidence TEXT    -- record counts and signals behind assembly_status
);

CREATE TABLE RegionSequences (
    id INTEGER PRIMARY KEY AUTOINCREMENT, 
    refseq_assembly TEXT, 
    locus TEXT, 
    region INTEGER, 
    bgc_products TEXT, 
    tokenized_sequence TEXT
);
```

## Domain sequence tables (bgc_reprocessing_sequences.py only)

`bgc_reprocessing_sequences.py` writes everything above unchanged and adds the amino
acid sequence of every PFAM domain that became a token:

```sql
CREATE TABLE DomainSequences (
    seq_hash TEXT PRIMARY KEY,   -- first 128 bits of the sequence's SHA-256, as hex
    sequence TEXT,               -- amino acid sequence, one row per *unique* sequence
    length INTEGER
);

CREATE TABLE RegionDomains (
    region_id INTEGER,           -- RegionSequences.id
    token_index INTEGER,         -- position in tokenized_sequence.split(", ")
    pfam TEXT,                   -- equals tokenized_sequence.split(", ")[token_index]
    seq_hash TEXT,               -- DomainSequences.seq_hash; NULL if no translation
    gene TEXT,                   -- locus_tag of the gene the domain sits in
    start INTEGER,               -- domain coordinates on the region record
    end INTEGER,
    strand INTEGER,
    PRIMARY KEY (region_id, token_index)
);
```

One `RegionDomains` row per PFAM token; the `<gene>`, `<short-gap>` and `<long-gap>`
token indices have no row. Sequences are deduplicated by hash, so a protein language
model only encodes each distinct sequence once and its embeddings can be keyed by
`seq_hash`.

```sql
-- tokens of one region, with the sequence of each domain token
SELECT rd.token_index, rd.pfam, ds.sequence
FROM RegionDomains rd LEFT JOIN DomainSequences ds USING (seq_hash)
WHERE rd.region_id = ? ORDER BY rd.token_index;
```

`--fasta <file>` writes every unique sequence as `>seq_hash`, ready to feed to the model.
