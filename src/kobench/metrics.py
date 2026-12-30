"""Metrics computed from a confusion matrix.

Why a confusion matrix? In multi-GPU evaluation every process sees only a shard
of the validation set. Per-class F1 values cannot be averaged across processes
(that gives the wrong answer). But confusion matrices *can* be summed:
    all_reduce(SUM) over ranks -> exact global confusion matrix -> exact macro F1.
"""

from __future__ import annotations

import numpy as np
import torch


def update_confusion(cm: torch.Tensor, targets: torch.Tensor, preds: torch.Tensor) -> None:
    """In-place: cm[true, pred] += 1 for every sample. cm is (C, C) int64."""
    n = cm.shape[0]
    flat = targets * n + preds
    cm += torch.bincount(flat, minlength=n * n).view(n, n)


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    """F1 per class from a confusion matrix (rows = true, columns = predicted).

    Classes with no true samples and no predictions get F1 = 0 (and should be
    excluded by the caller if they do not exist in the split).
    """
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)  # true samples per class
    predicted = cm.sum(axis=0)  # predictions per class
    denom = support + predicted  # = 2*tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def summarize(cm: np.ndarray, classes: list[str]) -> dict:
    """Macro F1 (over classes present in the split), accuracy and per-class table."""
    f1 = per_class_f1(cm)
    support = cm.sum(axis=1)
    present = support > 0  # macro average only over classes that occur in this split
    return {
        "macro_f1": float(f1[present].mean()),
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "n_samples": int(cm.sum()),
        "per_class": {
            ko: {"f1": float(f1[i]), "support": int(support[i])} for i, ko in enumerate(classes)
        },
    }
