#!/usr/bin/env python3
"""Build the result tables (markdown + csv) from results/runs/*/results.json  ->  results/tables/.

    python analysis/make_tables.py
"""

from __future__ import annotations

import csv

import numpy as np

from common import (CLUSTER_RUNS, RUNS, TABLES_DIR, bootstrap_mean, bootstrap_paired_diff, class_sizes, f1_vector,
                    load_run, per_class, size_groups)

TABLES_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = sorted(per_class("resnet152_cluster"))  # fixed class order for all comparisons


def write(name: str, header: list[str], rows: list[list[str]], note: str = "") -> None:
    """Write the same table as markdown (for the report) and csv (for anyone who wants to plot it)."""
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(row) + " |" for row in rows]
    (TABLES_DIR / f"{name}.md").write_text("\n".join(md) + ("\n\n" + note if note else "") + "\n")
    with open(TABLES_DIR / f"{name}.csv", "w", newline="") as handle:
        csv.writer(handle).writerows([header] + rows)
    print(f"\n{name}\n" + "\n".join(md) + ("\n" + note if note else ""))


def epochs(run: dict) -> int:
    return int(run["config"]["epochs"])


# --------------------------------------------------------------------------- #
# 1. Main comparison
# --------------------------------------------------------------------------- #
def comparison() -> None:
    rows = []
    for name, meta in RUNS.items():
        run = load_run(name)
        f1 = f1_vector(name, sorted(per_class(name)))
        low, high = bootstrap_mean(f1)
        rows.append([
            meta["model"], meta["split"], f"{run['n_trainable_params']:,}", str(epochs(run)),
            f"{run['val']['macro_f1']:.3f}", f"{run['test']['macro_f1']:.3f}", f"[{low:.3f}, {high:.3f}]",
            f"{run['test']['accuracy']:.3f}", str(run["world_size"]), f"{run['gpu_hours']:.2f}",
        ])
    write("comparison", ["Model", "Split", "Trainable params", "Epochs", "Val macro-F1", "Test macro-F1",
                         "95% interval over classes", "Test acc", "GPUs", "GPU-h"], rows,
          "The interval resamples the 57 classes: it shows how much the average depends on which classes are hard. "
          "It does not include seed-to-seed variation (one seed per run) or test-sample noise within a class.")


# --------------------------------------------------------------------------- #
# 2. Paired differences between models
# --------------------------------------------------------------------------- #
def paired_differences() -> None:
    pairs = [
        ("ResNet - ESM LoRA (cluster)", "resnet152_cluster", "esm2_8m_lora_cluster"),
        ("ResNet - ESM frozen (cluster)", "resnet152_cluster", "esm2_8m_frozen_linear_cluster"),
        ("ESM LoRA - ESM frozen (cluster)", "esm2_8m_lora_cluster", "esm2_8m_frozen_linear_cluster"),
        ("ResNet random split - ResNet cluster split", "resnet152_random", "resnet152_cluster"),
    ]
    rows = []
    for label, a_name, b_name in pairs:
        a, b = f1_vector(a_name, CLASSES), f1_vector(b_name, CLASSES)
        diff, low, high = bootstrap_paired_diff(a, b)
        rows.append([label, f"{diff:+.3f}", f"[{low:+.3f}, {high:+.3f}]", f"{int((a > b).sum())} / {len(a)}"])
    write("paired_differences", ["Comparison", "Mean F1 difference", "95% interval (resampling classes)", "Classes where first is better"],
          rows, "Positive = the first model is better. If the interval excludes 0, the advantage is consistent across classes, "
                "not driven by a few. It is still one seed per model.")


# --------------------------------------------------------------------------- #
# 3. F1 by class size
# --------------------------------------------------------------------------- #
def by_class_size() -> None:
    groups = size_groups()
    sizes = class_sizes()
    ranges = {g: (min(sizes[k] for k in groups if groups[k] == g), max(sizes[k] for k in groups if groups[k] == g))
              for g in ("rare", "medium", "common")}
    header = ["Run"] + [f"{g} ({lo:,}-{hi:,} seqs)" for g, (lo, hi) in ranges.items()]
    rows = []
    for name, meta in RUNS.items():
        pc = per_class(name)
        cells = []
        for g in ranges:
            vals = [pc[ko][0] for ko in pc if groups[ko] == g]
            cells.append(f"{np.mean(vals):.3f}")
        rows.append([f"{meta['model']} ({meta['split']})"] + cells)
    write("f1_by_class_size", header, rows,
          "Mean per-class test F1 within three groups of 19 classes each, ordered by class size (about 10 x the random-split test count).")


# --------------------------------------------------------------------------- #
# 4. Hardest classes and biggest leakage effect
# --------------------------------------------------------------------------- #
def hardest_classes(top: int = 10) -> None:
    sizes = class_sizes()
    resnet, lora, frozen = (per_class(n) for n in ("resnet152_cluster", "esm2_8m_lora_cluster", "esm2_8m_frozen_linear_cluster"))
    worst = sorted(CLASSES, key=lambda ko: resnet[ko][0])[:top]
    rows = [[ko, f"{sizes[ko]:,}", str(resnet[ko][1]), f"{resnet[ko][0]:.3f}", f"{lora[ko][0]:.3f}", f"{frozen[ko][0]:.3f}"] for ko in worst]
    write("hardest_classes", ["KO class", "Class size", "Test seqs (cluster split)", "ResNet F1", "ESM LoRA F1", "ESM frozen F1"], rows,
          f"The {top} classes with the lowest ResNet F1 on the cluster split.")


def biggest_leakage_drop(top: int = 10) -> None:
    sizes = class_sizes()
    rand, clus = per_class("resnet152_random"), per_class("resnet152_cluster")
    drop = sorted(CLASSES, key=lambda ko: rand[ko][0] - clus[ko][0], reverse=True)[:top]
    rows = [[ko, f"{sizes[ko]:,}", f"{rand[ko][0]:.3f}", f"{clus[ko][0]:.3f}", f"{rand[ko][0] - clus[ko][0]:+.3f}"] for ko in drop]
    write("biggest_leakage_drop", ["KO class", "Class size", "F1 random split", "F1 cluster split", "Drop"], rows,
          f"The {top} classes whose ResNet F1 falls most when the close relatives are removed (random -> cluster split).")


if __name__ == "__main__":
    comparison()
    paired_differences()
    by_class_size()
    hardest_classes()
    biggest_leakage_drop()
