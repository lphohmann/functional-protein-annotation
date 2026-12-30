"""Data handling: FASTA parsing, cleaning, datasets and batch collation.

Everything that touches raw sequences lives here, so the training code only
ever sees tensors.

Pipeline overview (see scripts/ for the command-line steps):
    .faa file --read_fasta--> table (ko, seq) --scripts/prep_data.py--> proteins.parquet
    proteins.parquet + MMseqs2 clusters --scripts/make_splits.py--> dataset.parquet
    dataset.parquet --load_splits--> train/val/test tables --> ProteinDataset + collator
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# The 20 standard amino acids. Index 20 is reserved for "padding / unknown".
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_IDX = len(AMINO_ACIDS)  # 20

_KO_PATTERN = re.compile(r"^K\d{5}$")  # e.g. K00024


# --------------------------------------------------------------------------- #
# Raw data
# --------------------------------------------------------------------------- #
def read_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Yield (header, sequence) pairs. Handles sequences wrapped over several lines."""
    header, chunks = None, []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:], []
            elif line:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def parse_ko(header: str) -> str | None:
    """Extract the KEGG Orthology (K number) label from a header.

    Headers look like ``RG001:001646958 K00024 malate dehydrogenase | ...``:
    the K number is the second whitespace-separated field. Returns None for
    malformed labels (the old data contains a few with the label "no").
    """
    fields = header.split()
    if len(fields) > 1 and _KO_PATTERN.match(fields[1]):
        return fields[1]
    return None


def clean_sequence(seq: str) -> str:
    """Upper-case and drop stop-codon asterisks."""
    return seq.upper().replace("*", "")


# --------------------------------------------------------------------------- #
# Loading the prepared dataset
# --------------------------------------------------------------------------- #
def load_splits(
    dataset_path: str | Path,
    split: str = "random",
    max_train_per_class: int | None = None,
    seed: int = 0,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Load dataset.parquet and return ({"train", "val", "test"} tables, class list).

    Args:
        split: "random" (stratified) or "cluster"
            (whole MMseqs2 clusters held out; similarity-aware).
        max_train_per_class: optional cap on training sequences per class, to
            keep runs affordable on free GPUs. Val/test are never subsampled.
    Each table has columns: ko, seq, label (integer class id).
    """
    df = pd.read_parquet(dataset_path)
    column = f"split_{split}"
    if column not in df or df[column].isna().all():
        raise ValueError(f"{dataset_path} has no usable column {column!r}")

    # Class ids are defined by the sorted list of ALL KO labels, so they are
    # identical across splits, models and runs.
    classes = sorted(df["ko"].unique())
    class_to_id = {ko: i for i, ko in enumerate(classes)}
    df = df.assign(label=df["ko"].map(class_to_id))

    tables = {name: df[df[column] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    if max_train_per_class is not None:
        tables["train"] = cap_per_class(tables["train"], max_train_per_class, seed)
    return tables, classes


def cap_per_class(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Keep at most `cap` randomly chosen rows per class."""
    shuffled = df.sample(frac=1.0, random_state=seed)
    return shuffled.groupby("label", sort=False).head(cap).reset_index(drop=True)


def class_weights(labels: np.ndarray, n_classes: int, power: float = 0.5) -> torch.Tensor:
    """Per-class loss weights proportional to count**(-power).

    power=1 is full inverse frequency (aggressive); power=0.5 (default) is the
    "square-root" compromise; power=0 means no weighting. Weights are scaled so
    the average weight over *samples* is 1, which keeps the loss magnitude (and
    therefore the learning rate) comparable to the unweighted case.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)  # avoid division by zero for empty classes
    weights = counts ** (-power)
    weights *= counts.sum() / (weights * counts).sum()
    return torch.tensor(weights, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# Dataset and collators
# --------------------------------------------------------------------------- #
class ProteinDataset(Dataset):
    """Holds raw strings; encoding happens per batch in a collator.

    Keeping strings (not tensors) in the dataset keeps memory small and lets the
    same dataset serve both the ResNet (own alphabet) and ESM (own tokenizer).
    """

    def __init__(self, seqs: list[str], labels: np.ndarray):
        self.seqs = seqs
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.seqs[idx], int(self.labels[idx])


def _build_lookup_table() -> np.ndarray:
    """Byte -> alphabet index lookup. Unknown letters map to PAD_IDX."""
    table = np.full(256, PAD_IDX, dtype=np.int64)
    for i, aa in enumerate(AMINO_ACIDS):
        table[ord(aa)] = i
    return table


_LUT = _build_lookup_table()


def encode_sequence(seq: str, max_len: int) -> np.ndarray:
    """Truncate to max_len and map letters to indices 0..19 (PAD_IDX elsewhere).

    Returns an int array of length max_len. Padding happens at the end.
    One-hot encoding is done later, on the GPU (see ResNet1d).
    """
    codes = np.frombuffer(seq[:max_len].encode("ascii"), dtype=np.uint8)
    out = np.full(max_len, PAD_IDX, dtype=np.int64)
    out[: len(codes)] = _LUT[codes]
    return out


class ResNetCollator:
    """Turn a list of (seq, label) into {"tokens": (B, L) int} and labels (B,)."""

    def __init__(self, max_len: int = 300):
        self.max_len = max_len

    def __call__(self, batch):
        seqs, labels = zip(*batch)
        tokens = np.stack([encode_sequence(s, self.max_len) for s in seqs])
        return {"tokens": torch.from_numpy(tokens)}, torch.tensor(labels, dtype=torch.long)


class EsmCollator:
    """Tokenise with the ESM tokenizer. Dynamic padding: each batch is padded
    only to its longest sequence, which is faster than padding to max_len."""

    def __init__(self, tokenizer, max_len: int = 300):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        seqs, labels = zip(*batch)
        enc = self.tokenizer(
            list(seqs),
            padding=True,
            truncation=True,
            max_length=self.max_len + 2,  # +2 for the <cls> and <eos> special tokens
            return_tensors="pt",
        )
        inputs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        return inputs, torch.tensor(labels, dtype=torch.long)
