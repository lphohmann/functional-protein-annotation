"""Shared helpers for the analysis scripts: where the results are, how runs are named and coloured,
and the small statistics (bootstrap over classes) used in the tables.

The analysis only reads `results/runs/<run>/results.json`, so it runs on a laptop CPU in a few seconds and
anyone with a clone of the repo can regenerate every table and figure:

    python analysis/make_tables.py
    python analysis/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

# One entry per run. A model always keeps its colour, in every figure ("colour follows the entity"):
# the ResNet is blue whether it was trained on the cluster split or on the random split; the split is shown
# with a different marker or line style instead.
RUNS = {
    "esm2_8m_frozen_linear_cluster": dict(model="ESM-2 8M frozen + linear", short="ESM frozen", split="cluster", color="#00b894"),
    "esm2_8m_lora_cluster": dict(model="ESM-2 8M + LoRA", short="ESM LoRA", split="cluster", color="#f47230"),
    "resnet152_cluster": dict(model="ResNet-152 (scratch)", short="ResNet", split="cluster", color="#257de0"),
    "resnet152_random": dict(model="ResNet-152 (scratch)", short="ResNet", split="random", color="#257de0"),
}
CLUSTER_RUNS = [name for name, meta in RUNS.items() if meta["split"] == "cluster"]

# Text and surface colours for the (light) figures.
INK, INK_MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def load_run(name: str) -> dict:
    return json.loads((RUNS_DIR / name / "results.json").read_text())


def per_class(name: str, split: str = "test") -> dict[str, tuple[float, int]]:
    """{KO id: (F1, number of sequences of that class in the split)} for one run."""
    table = load_run(name)[split]["per_class"]
    return {ko: (v["f1"], v["support"]) for ko, v in table.items()}


def class_sizes() -> dict[str, int]:
    """Approximate number of sequences per class.

    The random split is stratified (every class contributes 10% of its sequences to the test set), so
    10 x the random-split test count is the class size, to within rounding. Using it as "class size" means this
    analysis needs nothing but the committed results files.
    """
    return {ko: 10 * n for ko, (_, n) in per_class("resnet152_random").items()}


def size_groups() -> dict[str, str]:
    """Split the classes into three equally sized groups by class size: rare, medium, common."""
    sizes = class_sizes()
    order = sorted(sizes, key=sizes.get)
    third = len(order) // 3
    groups = {}
    for i, ko in enumerate(order):
        groups[ko] = "rare" if i < third else ("medium" if i < len(order) - third else "common")
    return groups


def f1_vector(name: str, classes: list[str], split: str = "test") -> np.ndarray:
    pc = per_class(name, split)
    return np.array([pc[ko][0] for ko in classes])


def bootstrap_mean(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean of per-class F1, resampling the CLASSES with replacement.

    What this captures: how much the macro-F1 depends on which classes happen to be in the set (some classes are
    easy, some hard). What it does NOT capture: training randomness (a different seed would give a different
    model) or the finite number of test sequences within a class. Those need repeated runs or sequence-level
    predictions, which were not saved.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean difference a - b of per-class F1, with a 95% interval from resampling classes.

    Both models are resampled with the SAME class indices (paired), because the same class is hard for both.
    Returns (mean difference, low, high). If the interval excludes 0, the difference is consistent across classes.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
