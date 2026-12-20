"""
Removes redundant BGCs from a database created by bgc_reprocessing.py (pretrain mode).

Two BGCs are redundant if their token sequences are identical, or identical after
reversing the order of one of them (the same cluster read from the other strand).

Which copy is kept is decided per genome, so that the kept BGCs come from as few genomes
as possible: genomes are ranked, and the highest-ranked genome keeps all of its BGCs; each
following genome keeps only the BGCs not already kept from a higher-ranked genome (or
earlier in the same genome). If genomes A and B share all their BGCs, all are kept from
the higher-ranked one and none from the other.

Genome ranking (--priority):
  With --reference, genomes that have BGCs in the reference database come before all other
  genomes; the order below then applies within each of the two groups.
  complete_first (default): assembly_status complete > not_determined > contigs, then
                  more BGCs first
  count_first:    more BGCs first, then complete > not_determined > contigs
  Remaining ties: refseq_assembly in alphabetical order (so the result is reproducible).
  "BGCs" = the genome's rows in RegionSequences, duplicates within the genome included.
  Within a genome, BGCs are visited in database id order.

Reference database (--reference, optional): only used to rank genomes (see above) and,
after dereplication, to count the kept BGCs whose sequence also occurs in the reference.
BGCs are never removed because they occur in the reference; without --reference the
script runs as before.

Outputs:
  <output>                        new database with the same tables: RegionSequences
                                  with the kept BGCs only (original ids kept),
                                  GenomicMetadata with the genomes that keep at least one
                                  BGC, TokenList copied unchanged
  <output>.kept_bgcs.tsv          kept BGCs: bgc (locus.regionNNN, as the antiSMASH file
                                  name), genome_accession
  <output>.unused_genomes.txt     accessions of genomes in the input GenomicMetadata with
                                  no BGC in the new database, one per line

Usage:
  python dereplicate_bgcs.py --input <DATABASE> --output <NEW_DATABASE> [--reference <DATABASE>]
"""
import argparse
import hashlib
import os
import sqlite3
import sys
import time
from datetime import timedelta

STATUS_RANK = {"complete": 0, "not_determined": 1, "contigs": 2}  # lower = preferred


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", required=True, help="Database from bgc_reprocessing.py")
    parser.add_argument("-o", "--output", required=True, help="New dereplicated database (must not exist)")
    parser.add_argument("--priority", choices=["complete_first", "count_first"], default="complete_first",
                        help="Genome ranking: assembly completeness before BGC count (default) or after")
    parser.add_argument("-r", "--reference", default=None,
                        help="Optional database (with a RegionSequences table) whose genomes are ranked first; "
                             "kept BGCs matching its sequences are counted but not removed")
    parser.add_argument("--kept_list", default=None, help="Default: <output>.kept_bgcs.tsv")
    parser.add_argument("--unused_genomes", default=None, help="Default: <output>.unused_genomes.txt")
    return parser.parse_args()


def sequence_key(tokenized_sequence):
    """
    Returns (key, orientation). key is the same for a token sequence and its reverse:
    a digest of the lexicographically smaller of the two. orientation is 0 for a
    palindromic sequence, 1 if the sequence itself is the smaller one, 2 if its reverse is.
    Tokens are split as in src/data/loading.py (comma-separated, whitespace stripped).
    """
    tokens = [t.strip() for t in tokenized_sequence.split(",") if t.strip()]
    forward = ",".join(tokens)
    reverse = ",".join(reversed(tokens))
    if forward == reverse:
        orientation, canonical = 0, forward
    elif forward < reverse:
        orientation, canonical = 1, forward
    else:
        orientation, canonical = 2, reverse
    return hashlib.sha1(canonical.encode("utf-8")).digest(), orientation


def bgc_name(locus, region):
    """ locus.regionNNN, as in antiSMASH region file names (locus alone if region is 0/NULL). """
    return f"{locus}.region{int(region):03d}" if region else str(locus)


def main():
    args = parse_args()
    kept_list = args.kept_list or args.output + ".kept_bgcs.tsv"
    unused_list = args.unused_genomes or args.output + ".unused_genomes.txt"
    starttime = time.perf_counter()

    if not os.path.isfile(args.input):
        sys.exit(f"Input database not found: {args.input}")
    if args.reference and not os.path.isfile(args.reference):
        sys.exit(f"Reference database not found: {args.reference}")
    for path in (args.output, kept_list, unused_list):
        if os.path.exists(path):
            sys.exit(f"{path} already exists. Delete it or choose another name.")

    src = sqlite3.connect(f"file:{args.input}?mode=ro", uri=True)
    tables = dict(src.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'").fetchall())
    for t in ("TokenList", "GenomicMetadata", "RegionSequences"):
        if t not in tables:
            sys.exit(f"Table {t} not found in {args.input}; is it a database from bgc_reprocessing.py?")
    genome_columns = [r[1] for r in src.execute("PRAGMA table_info(GenomicMetadata)")]
    if "assembly_status" not in genome_columns:
        sys.exit(f"GenomicMetadata in {args.input} has no assembly_status column; rebuild the database "
                 "with the current bgc_reprocessing.py.")

    # ---- read genomes and BGCs (sequences are reduced to digests to save memory)
    status = dict(src.execute("SELECT refseq_assembly, assembly_status FROM GenomicMetadata"))
    bgcs_by_genome = {}
    n_bgcs = 0
    print(f"Reading BGCs from {args.input} ...")
    for row_id, genome, locus, region, seq in src.execute(
            "SELECT id, refseq_assembly, locus, region, tokenized_sequence FROM RegionSequences ORDER BY id"):
        key, orientation = sequence_key(seq or "")
        bgcs_by_genome.setdefault(genome, []).append((row_id, locus, region, key, orientation))
        n_bgcs += 1
    no_metadata = [g for g in bgcs_by_genome if g not in status]
    if no_metadata:
        print(f"Warning: {len(no_metadata)} genomes have BGCs but no GenomicMetadata row "
              f"(ranked as not_determined), e.g. {no_metadata[:3]}")

    # ---- read the reference: its genomes and sequence keys (key -> set of orientations)
    reference_genomes = set()
    reference_keys = {}
    if args.reference:
        ref = sqlite3.connect(f"file:{args.reference}?mode=ro", uri=True)
        ref_tables = {r[0] for r in ref.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "RegionSequences" not in ref_tables:
            sys.exit(f"Table RegionSequences not found in {args.reference}")
        print(f"Reading reference BGCs from {args.reference} ...")
        n_ref_bgcs = 0
        for genome, seq in ref.execute("SELECT refseq_assembly, tokenized_sequence FROM RegionSequences"):
            key, orientation = sequence_key(seq or "")
            reference_keys.setdefault(key, set()).add(orientation)
            reference_genomes.add(genome)
            n_ref_bgcs += 1
        ref.close()

    # ---- rank genomes (reference genomes first, if a reference was given)
    def rank(genome):
        s = STATUS_RANK.get(status.get(genome, "not_determined"), STATUS_RANK["not_determined"])
        n = -len(bgcs_by_genome[genome])
        r = 0 if genome in reference_genomes else 1
        return (r, s, n, genome) if args.priority == "complete_first" else (r, n, s, genome)
    ranked = sorted(bgcs_by_genome, key=rank)

    # ---- greedy selection
    representative = {}  # sequence key -> orientation of the kept copy
    kept = []            # (row_id, locus, region, genome)
    ref_same = ref_reverse = 0  # kept BGCs whose sequence is in the reference (as is / only reversed)
    n_exact = n_reverse = 0
    for genome in ranked:
        for row_id, locus, region, key, orientation in bgcs_by_genome[genome]:
            if key in representative:
                rep = representative[key]
                if orientation and rep and orientation != rep:
                    n_reverse += 1
                else:
                    n_exact += 1
                continue
            representative[key] = orientation
            kept.append((row_id, locus, region, genome))
            if key in reference_keys:
                if orientation in reference_keys[key]:
                    ref_same += 1
                else:
                    ref_reverse += 1
    used_genomes = {g for _, _, _, g in kept}

    # ---- write the new database
    print(f"Writing {args.output} ...")
    dst = sqlite3.connect(args.output)
    for t in ("TokenList", "GenomicMetadata", "RegionSequences"):
        dst.execute(tables[t])
    dst.execute("CREATE TEMP TABLE kept_ids (id INTEGER PRIMARY KEY)")
    dst.executemany("INSERT INTO kept_ids (id) VALUES (?)", ((r[0],) for r in kept))
    dst.execute("CREATE TEMP TABLE used_genomes (refseq_assembly TEXT PRIMARY KEY)")
    dst.executemany("INSERT INTO used_genomes (refseq_assembly) VALUES (?)", ((g,) for g in used_genomes))
    dst.commit()
    src.close()
    dst.execute("ATTACH DATABASE ? AS src", (args.input,))
    dst.execute("INSERT INTO main.TokenList SELECT * FROM src.TokenList")
    dst.execute("INSERT INTO main.GenomicMetadata SELECT g.* FROM src.GenomicMetadata g "
                "JOIN used_genomes u ON g.refseq_assembly = u.refseq_assembly")
    dst.execute("INSERT INTO main.RegionSequences SELECT r.* FROM src.RegionSequences r "
                "JOIN kept_ids k ON r.id = k.id ORDER BY r.id")
    dst.commit()
    dst.execute("DETACH DATABASE src")
    n_written = dst.execute("SELECT COUNT(*) FROM RegionSequences").fetchone()[0]
    dst.close()
    if n_written != len(kept):
        sys.exit(f"Error: {n_written} BGCs written but {len(kept)} selected")

    # ---- text files
    with open(kept_list, "w", encoding="utf-8") as f:
        f.write("bgc\tgenome_accession\n")
        for row_id, locus, region, genome in sorted(kept):
            f.write(f"{bgc_name(locus, region)}\t{genome}\n")
    all_genomes = set(status) | set(bgcs_by_genome)
    unused = sorted(all_genomes - used_genomes)
    with open(unused_list, "w", encoding="utf-8") as f:
        for genome in unused:
            f.write(f"{genome}\n")

    # ---- report
    def by_status(genomes):
        counts = {}
        for g in genomes:
            s = status.get(g, "no metadata")
            counts[s] = counts.get(s, 0) + 1
        return ", ".join(f"{s}: {n}" for s, n in sorted(counts.items()))
    print(f"\nBGCs: {n_bgcs} in input, {len(kept)} kept, {n_bgcs - len(kept)} removed "
          f"({n_exact} exact matches, {n_reverse} matches only in reverse order)")
    print(f"Genomes: {len(all_genomes)} in input, {len(used_genomes)} used ({by_status(used_genomes)}), "
          f"{len(unused)} unused ({by_status(unused)})")
    no_bgcs = sum(1 for g in status if g not in bgcs_by_genome)
    if no_bgcs:
        print(f"  ({no_bgcs} of the unused genomes had no BGCs in the input)")
    print(f"Priority: {args.priority}" + (" (reference genomes first)" if args.reference else ""))
    if args.reference:
        in_input = reference_genomes & set(bgcs_by_genome)
        kept_from_ref = sum(1 for _, _, _, g in kept if g in reference_genomes)
        print(f"Reference {args.reference}: {n_ref_bgcs} BGCs, {len(reference_keys)} distinct sequences "
              f"(orientation-independent), {len(reference_genomes)} genomes")
        print(f"  {len(in_input)} reference genomes have BGCs in the input; {len(in_input & used_genomes)} "
              f"of them are used, keeping {kept_from_ref} BGCs")
        print(f"  Kept BGCs matching a reference sequence: {ref_same + ref_reverse} of {len(kept)} "
              f"({ref_same} exact matches, {ref_reverse} matches only in reverse order)")
    print(f"Kept BGCs listed in {kept_list}")
    print(f"Unused genomes listed in {unused_list}")
    print(f"Done in {timedelta(seconds=time.perf_counter() - starttime)}")


if __name__ == "__main__":
    main()
