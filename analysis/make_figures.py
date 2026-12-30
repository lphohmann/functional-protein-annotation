#!/usr/bin/env python3
"""Make the figures (PNG) from results/runs/*/results.json  ->  results/figures/.

    python analysis/make_figures.py

Design rules used (static images, light background):
  * a model keeps its colour in every figure; the split is shown with marker or line style
  * one chart = one y-axis; two measures = two panels, never a second y-axis
  * labels are written next to the marks, so nothing relies on colour alone
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from common import (CLUSTER_RUNS, FIGURES_DIR, GRID, INK, INK_MUTED, RUNS, SURFACE, bootstrap_mean, class_sizes,
                    f1_vector, load_run, per_class, size_groups)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = sorted(per_class("resnet152_cluster"))

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2,
})


def save(fig, name: str) -> None:
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGURES_DIR / name)


# --------------------------------------------------------------------------- #
# 1. Headline comparison: test macro-F1 per run, with the class-resampling interval
# --------------------------------------------------------------------------- #
def fig_comparison() -> None:
    order = ["esm2_8m_frozen_linear_cluster", "esm2_8m_lora_cluster", "resnet152_cluster", "resnet152_random"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for y, name in enumerate(order):
        meta, run = RUNS[name], load_run(name)
        value = run["test"]["macro_f1"]
        low, high = bootstrap_mean(f1_vector(name, CLASSES))
        hollow = meta["split"] == "random"  # hollow marker = random split (leaky), filled = cluster split
        ax.plot([low, high], [y, y], color=meta["color"], lw=2, solid_capstyle="round")
        ax.plot(value, y, "o", ms=10, mfc=SURFACE if hollow else meta["color"], mec=meta["color"], mew=2)
        ax.text(high + 0.006, y, f"{value:.3f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{RUNS[n]['model']}\n{RUNS[n]['split']} split" for n in order])
    ax.invert_yaxis()
    ax.set_xlim(0.74, 1.0)
    ax.set_xlabel("test macro-F1")
    ax.grid(axis="y", visible=False)
    ax.set_title("From-scratch ResNet beats ESM-2 8M on unseen protein clusters")
    ax.text(0.0, -0.32, "Dot = test macro-F1 (one seed). Bar = 95% interval from resampling the 57 classes\n"
                        "(does not include seed variation). Hollow dot = random split, where 97% of test\n"
                        "sequences have a relative in training.",
            transform=ax.transAxes, fontsize=8, color=INK_MUTED, va="top")
    save(fig, "comparison.png")


# --------------------------------------------------------------------------- #
# 2. Training curves: validation F1 and validation loss per epoch
# --------------------------------------------------------------------------- #
def fig_training_curves() -> None:
    curves = ["esm2_8m_lora_cluster", "resnet152_cluster", "resnet152_random"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, ylabel, title in [(axes[0], "val_macro_f1", "validation macro-F1", "Validation macro-F1"),
                                   (axes[1], "val_loss", "validation loss (log scale)", "Validation loss")]:
        for name in curves:
            meta, hist = RUNS[name], load_run(name)["history"]
            x = [h["epoch"] + 1 for h in hist]
            y = [h[key] for h in hist]
            ax.plot(x, y, color=meta["color"], ls="--" if meta["split"] == "random" else "-")
            # nudge the two ResNet end labels apart in the F1 panel, where their curves end close together
            nudge = {"resnet152_random": 0.035, "resnet152_cluster": -0.035}.get(name, 0.0) if key == "val_macro_f1" else 0.0
            ax.text(x[-1] + 0.25, y[-1] + nudge, f"{meta['short']}\n({meta['split']})" if meta["short"] == "ResNet" else meta["short"],
                    color=INK, fontsize=8.5, va="center")
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0.5, 18.5)
        ax.set_xticks([1, 5, 10, 15])  # no ticks in the label area on the right
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.2, 0.5, 1, 2])
    axes[1].set_yticklabels(["0.2", "0.5", "1", "2"])
    axes[1].minorticks_off()
    axes[0].set_ylim(0.3, 1.0)
    fig.suptitle("Solid = cluster split, dashed = random split. The ResNet is unstable in the first epochs (peak learning rate), then settles.",
                 x=0.07, y=-0.02, ha="left", fontsize=8.5, color=INK_MUTED)
    fig.tight_layout()
    save(fig, "training_curves.png")


# --------------------------------------------------------------------------- #
# 3. Per-class F1 against class size (cluster split), one panel per model
# --------------------------------------------------------------------------- #
def fig_f1_by_class_size() -> None:
    sizes = class_sizes()
    groups = size_groups()
    x = np.array([sizes[ko] for ko in CLASSES])
    rare_max = max(sizes[k] for k in CLASSES if groups[k] == "rare")
    common_min = min(sizes[k] for k in CLASSES if groups[k] == "common")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True, sharey=True)
    for ax, name in zip(axes, ["esm2_8m_frozen_linear_cluster", "esm2_8m_lora_cluster", "resnet152_cluster"]):
        meta = RUNS[name]
        y = f1_vector(name, CLASSES)
        ax.scatter(x, y, s=34, color=meta["color"], edgecolor=SURFACE, linewidth=1, zorder=3)
        means = {}
        for lo, hi, g in [(x.min() * 0.8, rare_max * 1.1, "rare"), (rare_max * 1.1, common_min * 0.9, "medium"), (common_min * 0.9, x.max() * 1.25, "common")]:
            mean = np.mean([f for f, ko in zip(y, CLASSES) if groups[ko] == g])
            means[g] = mean
            ax.hlines(mean, lo, hi, color=INK, lw=1.5, ls=":", zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(350, 1.4e5)
        ax.set_title(meta["model"], fontsize=10, pad=18)
        ax.text(0.0, 1.02, f"mean F1: rare {means['rare']:.2f} | medium {means['medium']:.2f} | common {means['common']:.2f}",
                transform=ax.transAxes, fontsize=8, color=INK_MUTED)
        ax.set_xlabel("sequences in class (log scale)")
        ax.set_ylim(0.45, 1.02)
    axes[0].set_ylabel("test F1 of the class")
    fig.suptitle("Each dot is one KO class (cluster split). Dotted line = mean F1 of the 19 rarest, 19 medium and 19 most common classes.\n"
                 "The ESM models lose more than the ResNet on rare and medium classes.", x=0.07, y=-0.02, ha="left", fontsize=8.5, color=INK_MUTED)
    fig.tight_layout()
    save(fig, "f1_by_class_size.png")


# --------------------------------------------------------------------------- #
# 4. Leakage per class: the same ResNet, random split vs cluster split
# --------------------------------------------------------------------------- #
def fig_leakage_per_class() -> None:
    sizes = class_sizes()
    rand = np.array([per_class("resnet152_random")[ko][0] for ko in CLASSES])
    clus = np.array([per_class("resnet152_cluster")[ko][0] for ko in CLASSES])
    meta = RUNS["resnet152_cluster"]
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    ax.plot([0.7, 1.01], [0.7, 1.01], color=INK_MUTED, lw=1.2, ls="--", zorder=1)
    ax.scatter(rand, clus, s=40, color=meta["color"], edgecolor=SURFACE, linewidth=1, zorder=3)
    # Label the five classes that drop the most. Their positions are close, so each label gets its own offset
    # (dx, dy in points, text alignment) to avoid collisions; chosen by looking at the figure.
    offsets = [(8, -4, "left"), (0, -15, "center"), (8, 6, "left"), (-8, -12, "right"), (-8, -4, "right")]
    for rank, i in enumerate(np.argsort(clus - rand)[:5]):
        dx, dy, ha = offsets[rank]
        ax.annotate(f"{CLASSES[i]} ({sizes[CLASSES[i]]:,})", (rand[i], clus[i]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=8, color=INK)
    n_lower = int((clus < rand).sum())
    ax.text(0.99, 0.715, "below the dashed line =\nworse without close relatives", ha="right", fontsize=8.5, color=INK_MUTED)
    ax.set_xlim(0.7, 1.01)
    ax.set_ylim(0.7, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("F1 of the class, random split")
    ax.set_ylabel("F1 of the class, cluster split")
    ax.set_title(f"Same ResNet, two splits: {n_lower} of {len(CLASSES)} classes score lower")
    ax.text(0.0, -0.17, "Labels: KO id (class size). Different test sequences in the two splits; one seed each.", transform=ax.transAxes, fontsize=8, color=INK_MUTED)
    save(fig, "leakage_per_class.png")


if __name__ == "__main__":
    fig_comparison()
    fig_training_curves()
    fig_f1_by_class_size()
    fig_leakage_per_class()
