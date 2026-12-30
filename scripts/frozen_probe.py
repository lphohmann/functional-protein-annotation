#!/usr/bin/env python3
"""Frozen-embedding baseline: ESM-2 as a fixed feature extractor + small trained head.

    python scripts/frozen_probe.py --esm-model esm2_8m --split cluster --head linear

Two stages:
  1. embed:  run every sequence once through the frozen ESM-2, mean-pool the final
             layer into one vector per protein, cache to data/embeddings_<model>.npy
  2. probe:  train a linear (or small MLP) classifier on those vectors. Because the
             backbone never changes, this takes minutes and uses almost no GPU memory.

This is the "how good are pretrained representations, with zero fine-tuning" baseline.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from kobench.data import class_weights, load_splits
from kobench.metrics import summarize, update_confusion
from kobench.models.esm_model import ESM_MODELS, EsmClassifier, load_tokenizer


@torch.no_grad()
def embed_all(seqs: list[str], model_key: str, max_len: int, batch_size: int, device) -> np.ndarray:
    tokenizer = load_tokenizer(model_key)
    model = EsmClassifier(model_key, n_classes=1, mode="frozen").to(device).eval()
    # Sort by length so each batch contains similar lengths -> little padding -> much faster.
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), model.backbone.config.hidden_size), dtype=np.float32)
    for start in range(0, len(seqs), batch_size):
        idx = order[start : start + batch_size]
        enc = tokenizer([seqs[i] for i in idx], padding=True, truncation=True,
                        max_length=max_len + 2, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            emb = model.embed(enc["input_ids"], enc["attention_mask"])
        out[idx] = emb.float().cpu().numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="data/dataset.parquet")
    parser.add_argument("--esm-model", default="esm2_8m", choices=list(ESM_MODELS))
    parser.add_argument("--split", default="cluster", choices=["random", "cluster"])
    parser.add_argument("--head", default="linear", choices=["linear", "mlp"])
    parser.add_argument("--max-train-per-class", type=int, default=1500)
    parser.add_argument("--max-len", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument("--out-dir", default="runs")
    # The embedding cache is written here. It defaults to the dataset's folder, which is read-only on
    # Kaggle (/kaggle/input), so the notebook passes a writable folder instead.
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tables, classes = load_splits(args.dataset, args.split, args.max_train_per_class, args.seed)
    n_classes = len(classes)

    # --- stage 1: embeddings (cached per sequence text so splits can share them) ---
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(args.dataset).parent
    cache = cache_dir / f"embeddings_{args.esm_model}_{args.max_len}.npz"
    all_seqs = sorted({s for t in tables.values() for s in t["seq"]})
    if cache.exists():
        stored = np.load(cache, allow_pickle=True)
        lookup = dict(zip(stored["seqs"], stored["emb"]))
        embed_time = 0.0
    else:
        t0 = time.time()
        emb = embed_all(all_seqs, args.esm_model, args.max_len, args.embed_batch_size, device)
        embed_time = time.time() - t0
        np.savez(cache, seqs=np.array(all_seqs, dtype=object), emb=emb)
        lookup = dict(zip(all_seqs, emb))
    x = {k: torch.from_numpy(np.stack([lookup[s] for s in t["seq"]])) for k, t in tables.items()}
    y = {k: torch.from_numpy(t["label"].values) for k, t in tables.items()}

    # Standardise features with TRAIN statistics only (never peek at val/test).
    mean, std = x["train"].mean(0), x["train"].std(0) + 1e-6
    x = {k: ((v - mean) / std).to(device) for k, v in x.items()}
    y = {k: v.to(device) for k, v in y.items()}

    # --- stage 2: train the head ---
    d = x["train"].shape[1]
    head = (nn.Linear(d, n_classes) if args.head == "linear"
            else nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, n_classes))).to(device)
    weights = class_weights(tables["train"]["label"].values, n_classes, 0.5).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)

    def evaluate(split: str) -> dict:
        head.eval()
        cm = torch.zeros(n_classes, n_classes, dtype=torch.long, device=device)
        with torch.no_grad():
            update_confusion(cm, y[split], head(x[split]).argmax(1))
        return summarize(cm.cpu().numpy(), classes)

    best, best_state, t0 = -1.0, None, time.time()
    for epoch in range(args.epochs):
        head.train()
        perm = torch.randperm(len(y["train"]), device=device)
        for i in range(0, len(perm), 512):
            b = perm[i : i + 512]
            opt.zero_grad()
            loss_fn(head(x["train"][b]), y["train"][b]).backward()
            opt.step()
        val = evaluate("val")
        if val["macro_f1"] > best:
            best, best_state = val["macro_f1"], {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    test = evaluate("test")
    train_time = time.time() - t0

    name = f"{args.esm_model}_frozen_{args.head}_{args.split}"
    results = {
        "name": name, "config": vars(args), "world_size": 1,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_params": sum(p.numel() for p in head.parameters()),  # head only; backbone is frozen
        "n_trainable_params": sum(p.numel() for p in head.parameters()),
        "val": evaluate("val"), "test": test,
        "embed_time_s": embed_time, "train_wallclock_s": train_time,
        "gpu_hours": (embed_time + train_time) / 3600,
        "n_train": len(tables["train"]),
    }
    out = Path(args.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"[{name}] val macro-F1 {best:.4f} | TEST macro-F1 {test['macro_f1']:.4f} | acc {test['accuracy']:.4f}")


if __name__ == "__main__":
    main()
