#!/usr/bin/env python3
"""Step 1 of data preparation: raw KEGG FASTA -> clean, deduplicated table.

    python scripts/prep_data.py --faa path/to/CH4_database_protein.faa --out-dir data

Cleaning decisions (each is counted and written to results/data_stats.json so the
numbers can be quoted in the report):
  1. drop records without a valid K number                     (label unknown)
  2. drop sequences that appear with MORE THAN ONE K number     (label ambiguous)
  3. drop exact duplicate sequences (keep one copy)            (see below)
  4. keep only classes with at least --min-class-size sequences (counted AFTER
     deduplication)

Why deduplicate? Exact copies of a sequence in both training and test data let a model
score by memorisation. Removing exact duplicates is the minimum; the cluster-based split
(step 2) handles near-duplicates.

Outputs:
    <out-dir>/proteins.parquet   columns: id, ko, seq
    <out-dir>/proteins.fasta     same sequences, for MMseqs2 clustering
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from kobench.data import clean_sequence, parse_ko, read_fasta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--faa", required=True, help="input FASTA with K numbers in the headers")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--min-class-size", type=int, default=500)
    parser.add_argument("--stats-out", default="results/data_stats.json")
    args = parser.parse_args()

    stats: dict = {}

    # --- read ---------------------------------------------------------------
    records = [(parse_ko(h), clean_sequence(s)) for h, s in read_fasta(args.faa)]
    df = pd.DataFrame(records, columns=["ko", "seq"])
    stats["n_records"] = len(df)

    # --- 1. valid label -----------------------------------------------------
    df = df.dropna(subset=["ko"])
    stats["n_valid_label"] = len(df)
    stats["n_ko_before_filter"] = int(df["ko"].nunique())

    # --- 2. ambiguous sequences (same sequence, different K numbers) ---------
    n_labels_per_seq = df.groupby("seq")["ko"].nunique()
    ambiguous = n_labels_per_seq[n_labels_per_seq > 1].index
    stats["n_ambiguous_sequences"] = int(len(ambiguous))
    df = df[~df["seq"].isin(ambiguous)]

    # --- 3. exact duplicates ------------------------------------------------
    n_before = len(df)
    df = df.drop_duplicates(subset="seq")
    stats["n_exact_duplicates_removed"] = n_before - len(df)

    # --- 4. small classes ---------------------------------------------------
    counts = df["ko"].value_counts()
    keep = counts[counts >= args.min_class_size].index
    df = df[df["ko"].isin(keep)].reset_index(drop=True)
    stats["n_classes"] = int(len(keep))
    stats["n_sequences"] = len(df)
    stats["class_size_min_median_max"] = [
        int(df["ko"].value_counts().min()), int(df["ko"].value_counts().median()), int(df["ko"].value_counts().max())
    ]
    lengths = df["seq"].str.len()
    stats["length_median_p90_p99"] = [int(lengths.median()), int(lengths.quantile(0.9)), int(lengths.quantile(0.99))]
    stats["fraction_longer_than_300"] = float((lengths > 300).mean())

    # --- write --------------------------------------------------------------
    # A simple running integer id is unique by construction (header ids in the raw
    # file are not guaranteed to be), and is what MMseqs2 will report back.
    df.insert(0, "id", df.index.astype(str))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "proteins.parquet", index=False)
    with open(out / "proteins.fasta", "w") as fasta:
        for row in df.itertuples():
            fasta.write(f">{row.id}\n{row.seq}\n")

    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
