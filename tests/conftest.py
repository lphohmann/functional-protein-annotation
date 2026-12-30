"""Shared fixtures: a tiny synthetic protein dataset that trains in seconds."""

import numpy as np
import pandas as pd
import pytest

from kobench.data import AMINO_ACIDS


def make_synthetic_dataset(n_classes=4, per_class=120, seed=0) -> pd.DataFrame:
    """Each class gets its own conserved motif inside otherwise random sequence,
    so a model can genuinely learn the task. Clusters are 1 sequence each."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_classes):
        motif = "".join(rng.choice(list(AMINO_ACIDS), 12))
        for i in range(per_class):
            body = list(rng.choice(list(AMINO_ACIDS), rng.integers(60, 120)))
            pos = rng.integers(0, len(body) - 12)
            body[pos : pos + 12] = motif
            rows.append((f"{c}_{i}", f"K{c:05d}", "".join(body)))
    df = pd.DataFrame(rows, columns=["id", "ko", "seq"])
    split = rng.choice(["train", "val", "test"], size=len(df), p=[0.8, 0.1, 0.1])
    df["split_random"] = split
    df["split_cluster"] = split
    df["cluster"] = df["id"]
    return df


@pytest.fixture
def synthetic_path(tmp_path):
    path = tmp_path / "dataset.parquet"
    make_synthetic_dataset().to_parquet(path)
    return str(path)
