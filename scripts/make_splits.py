#!/usr/bin/env python3
"""Step 3 of data preparation: create the train/val/test splits.

    python scripts/make_splits.py --proteins data/proteins.parquet \
        --clusters data/clusters_cluster.tsv --out data/dataset.parquet

Two splits are stored side by side in dataset.parquet (80% train / 10% val / 10% test):

  split_random   stratified random split (the usual approach, here on deduplicated
                 data). Near-identical homologs can end up on both sides.
  split_cluster  similarity-aware: whole MMseqs2 clusters are assigned to ONE side, so
                 no test sequence has a >=30%-identity relative in training (approximately,
                 see limitations in the report).

The script also measures how much the random split leaks: the share of test sequences
that sit in a cluster which also contains training sequences.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FRAC_VAL, FRAC_TEST = 0.1, 0.1


def random_split(df: pd.DataFrame, seed: int) -> pd.Series:
    """Stratified (class proportions preserved) random 80/10/10 split."""
    idx = np.arange(len(df))
    trainval, test = train_test_split(idx, test_size=FRAC_TEST, stratify=df["ko"], random_state=seed)
    # val is 10% of the TOTAL, i.e. 1/9 of what is left after removing the test set
    train, val = train_test_split(
        trainval, test_size=FRAC_VAL / (1 - FRAC_TEST), stratify=df["ko"].iloc[trainval], random_state=seed
    )
    split = np.empty(len(df), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    return pd.Series(split, index=df.index)


def read_clusters(path: str, ids: pd.Series) -> pd.Series:
    """MMseqs2 cluster.tsv (representative <tab> member) -> cluster id per sequence."""
    table = pd.read_csv(path, sep="\t", header=None, names=["rep", "member"], dtype=str)
    member_to_rep = dict(zip(table["member"], table["rep"]))
    cluster = ids.map(member_to_rep)
    if cluster.isna().any():
        raise ValueError(f"{cluster.isna().sum()} sequences are missing from the cluster file")
    return cluster


def cluster_split(df: pd.DataFrame, cluster: pd.Series, seed: int) -> pd.Series:
    """Assign whole clusters to train/val/test, class by class.

    A cluster can in principle contain several K numbers; it is treated as belonging
    to its majority class. For each class we shuffle its clusters and fill test, then
    val, until ~10% of the class's sequences are covered. The largest cluster always
    goes to train, so a single giant cluster can never end up in the test set and
    leave the class with almost no training data.
    """
    rng = np.random.default_rng(seed)
    counts = df.assign(cluster=cluster).groupby(["cluster", "ko"]).size().reset_index(name="n")
    size = counts.groupby("cluster")["n"].sum()
    majority = counts.sort_values("n").drop_duplicates("cluster", keep="last").set_index("cluster")["ko"]

    assignment: dict[str, str] = {}
    for ko, clusters in majority.groupby(majority):
        ids = np.array(clusters.index)
        sizes = size.loc[ids].values
        order = np.argsort(-sizes)  # largest first
        largest, rest = ids[order[0]], ids[order[1:]]
        rest = rest[rng.permutation(len(rest))]
        total = sizes.sum()
        assignment[largest] = "train"
        filled = {"test": 0, "val": 0}
        for c in rest:
            n = size[c]
            if filled["test"] < FRAC_TEST * total:
                assignment[c] = "test"; filled["test"] += n
            elif filled["val"] < FRAC_VAL * total:
                assignment[c] = "val"; filled["val"] += n
            else:
                assignment[c] = "train"
    return cluster.map(assignment)


def leakage(df: pd.DataFrame, cluster: pd.Series, split_col: str) -> dict:
    """Fraction of val/test sequences whose cluster also contains training sequences."""
    has_train = df[split_col].eq("train").groupby(cluster).transform("any")
    return {s: float(has_train[df[split_col] == s].mean()) for s in ("val", "test")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proteins", default="data/proteins.parquet")
    parser.add_argument("--clusters", default=None, help="MMseqs2 *_cluster.tsv (omit for random split only)")
    parser.add_argument("--out", default="data/dataset.parquet")
    parser.add_argument("--stats-out", default="results/split_stats.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_parquet(args.proteins)
    df["split_random"] = random_split(df, args.seed)
    stats: dict = {"n_sequences": len(df)}

    if args.clusters:
        df["cluster"] = read_clusters(args.clusters, df["id"])
        df["split_cluster"] = cluster_split(df, df["cluster"], args.seed)
        stats["n_clusters"] = int(df["cluster"].nunique())
        stats["largest_cluster"] = int(df["cluster"].value_counts().max())
        stats["leakage_random_split"] = leakage(df, df["cluster"], "split_random")
        stats["leakage_cluster_split"] = leakage(df, df["cluster"], "split_cluster")
        sizes = df["split_cluster"].value_counts(normalize=True)
        stats["cluster_split_fractions"] = {k: round(float(v), 4) for k, v in sizes.items()}
        # classes that ended up with an empty val or test set under the cluster split
        per_class = df.groupby("ko")["split_cluster"].value_counts().unstack(fill_value=0)
        stats["classes_missing_val_or_test_in_cluster_split"] = per_class.index[
            (per_class["val"] == 0) | (per_class["test"] == 0)].tolist()
    else:
        df["split_cluster"] = None
        print("No cluster file given: only the random split was created.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
