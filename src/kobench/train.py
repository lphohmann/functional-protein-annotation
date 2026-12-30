"""Single training entry point: scratch ResNet or ESM-2 (LoRA / full), 1 or many GPUs.

Run:
    python -m kobench.train --config configs/resnet.yaml                      # 1 process
    torchrun --nproc_per_node=2 -m kobench.train --config configs/resnet.yaml # 2 GPUs (DDP)
    python -m kobench.train --config configs/resnet.yaml epochs=2 split=cluster  # override keys

How data-parallel training (DDP) works, in short:
  * every GPU holds a full copy of the model and sees a different shard of each epoch
  * after the backward pass, DDP averages gradients across GPUs (all-reduce), so all
    copies take the identical optimizer step and stay in sync
  * so N GPUs ~ N times more samples per second, if communication is cheap
The "gotchas" this script handles are marked with  # DDP:
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from kobench.data import ProteinDataset, class_weights, load_splits
from kobench.metrics import summarize, update_confusion
from kobench.models import build_model_and_collator
from kobench.utils_dist import (
    DistContext, all_reduce_sum, barrier, cleanup_distributed, seed_everything, setup_distributed,
)

# Every option with its default. A YAML config and key=value overrides replace these.
DEFAULTS = {
    "name": "run",
    "dataset": "data/dataset.parquet",
    "split": "random",  # "random" or "cluster"
    "max_train_per_class": None,  # cap training sequences per class (None = use all)
    "max_len": 300,  # residues kept per sequence
    "model": "resnet1d",  # "resnet1d" | "esm_lora" | "esm_full"
    "resnet_layers": [3, 8, 36, 3],  # [3, 8, 36, 3] = ResNet-152
    "resnet_width": 64,
    "esm_model": "esm2_8m",  # "esm2_8m" | "esm2_35m"
    "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
    "epochs": 15,
    "global_batch_size": 256,  # split evenly over GPUs, so 1 and N GPUs optimise identically
    "lr": 1e-3,
    "weight_decay": 0.01,
    "class_weight_power": 0.5,  # 0 = unweighted, 0.5 = sqrt inverse frequency, 1 = inverse frequency
    "amp": True,  # mixed precision (fp16) on GPU
    "sync_bn": False,  # convert BatchNorm to SyncBatchNorm when training on several GPUs
    "num_workers": 2,
    "max_train_steps": None,  # for quick tests: stop each epoch early
    "seed": 0,
    "out_dir": "runs",
}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("overrides", nargs="*", help="key=value pairs (YAML syntax for the value)")
    args = parser.parse_args(argv)

    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(yaml.safe_load(Path(args.config).read_text()))
    for item in args.overrides:
        key, value = item.split("=", 1)
        if key not in DEFAULTS:
            raise KeyError(f"unknown config key {key!r}")
        cfg[key] = yaml.safe_load(value)
    return cfg


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
class ShardSampler(Sampler):
    """Give rank r the samples r, r+W, r+2W, ... with NO padding or duplication.

    # DDP: DistributedSampler pads the dataset (repeats a few samples) so every rank
    # gets the same count. That is fine for training but would slightly distort
    # validation/test metrics, so evaluation uses this exact sharding instead.
    """

    def __init__(self, n: int, rank: int, world_size: int):
        self.indices = list(range(rank, n, world_size))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


@torch.no_grad()
def evaluate(model, loader, n_classes: int, ctx: DistContext, loss_fn=None, amp: bool = False) -> dict:
    """Return the GLOBAL confusion matrix and mean loss over the full split.

    # DDP: each rank only sees its shard, so we sum the confusion matrices (and
    # the loss totals) over ranks. Macro F1 is then computed once from the sum.
    # We pass the unwrapped model (not the DDP wrapper) so no gradient-sync
    # machinery runs, and ranks with different shard sizes cannot deadlock.
    """
    model.eval()
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long, device=ctx.device)
    loss_sum = torch.zeros(1, dtype=torch.float64, device=ctx.device)
    for inputs, labels in loader:
        inputs = {k: v.to(ctx.device, non_blocking=True) for k, v in inputs.items()}
        labels = labels.to(ctx.device, non_blocking=True)
        with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=amp):
            logits = model(**inputs)
        if loss_fn is not None:
            loss_sum += loss_fn(logits.float(), labels).double() * len(labels)
        update_confusion(cm, labels, logits.argmax(dim=1))
    cm = all_reduce_sum(cm, ctx)
    loss_sum = all_reduce_sum(loss_sum, ctx)
    cm_np = cm.cpu().numpy()
    return {"cm": cm_np, "loss": float(loss_sum.item() / max(cm_np.sum(), 1))}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> dict:
    cfg = load_config(argv)
    ctx = setup_distributed()
    seed_everything(cfg["seed"])  # same seed everywhere -> identical initial weights on all ranks

    run_dir = Path(cfg["out_dir"]) / cfg["name"]
    if ctx.is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    barrier(ctx)

    # ---- data ------------------------------------------------------------- #
    tables, classes = load_splits(cfg["dataset"], cfg["split"], cfg["max_train_per_class"], cfg["seed"])
    n_classes = len(classes)
    model, collate = build_model_and_collator(cfg, n_classes)
    datasets = {k: ProteinDataset(t["seq"].tolist(), t["label"].values) for k, t in tables.items()}

    per_gpu_batch = cfg["global_batch_size"] // ctx.world_size
    # DDP: DistributedSampler hands each rank a different slice of the shuffled data.
    train_sampler = DistributedSampler(
        datasets["train"], num_replicas=ctx.world_size, rank=ctx.rank, shuffle=True, seed=cfg["seed"]
    )
    loader_kwargs = dict(collate_fn=collate, num_workers=cfg["num_workers"], pin_memory=ctx.device.type == "cuda")
    train_loader = DataLoader(
        datasets["train"], batch_size=per_gpu_batch, sampler=train_sampler, drop_last=True, **loader_kwargs
    )
    eval_loaders = {
        k: DataLoader(
            datasets[k], batch_size=per_gpu_batch * 2, sampler=ShardSampler(len(datasets[k]), ctx.rank, ctx.world_size),
            **loader_kwargs,
        )
        for k in ("val", "test")
    }

    # ---- model ------------------------------------------------------------ #
    model = model.to(ctx.device)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if cfg["sync_bn"] and ctx.distributed and ctx.device.type == "cuda":
        # DDP: plain BatchNorm computes statistics from its own GPU's mini-batch only.
        # SyncBatchNorm shares them across GPUs (more communication, matters for small per-GPU batches).
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    ddp_model = DDP(model, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None) if ctx.distributed else model

    # Class imbalance: weighted loss instead of the old weighted sampler. A weighted
    # sampler would need a distributed implementation; a loss weight just works under DDP.
    weights = class_weights(tables["train"]["label"].values, n_classes, cfg["class_weight_power"]).to(ctx.device)
    train_loss_fn = nn.CrossEntropyLoss(weight=weights)
    eval_loss_fn = nn.CrossEntropyLoss()  # evaluation loss is unweighted, for comparability

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_loader) if cfg["max_train_steps"] is None else min(len(train_loader), cfg["max_train_steps"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch, pct_start=0.2
    )
    use_amp = cfg["amp"] and ctx.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)  # rescales the loss so fp16 gradients do not underflow

    writer = None
    if ctx.is_main:  # DDP: only rank 0 logs
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(run_dir / "tb")
        except ImportError:
            pass
        print(f"[{cfg['name']}] world_size={ctx.world_size} device={ctx.device} classes={n_classes} "
              f"train/val/test={len(datasets['train'])}/{len(datasets['val'])}/{len(datasets['test'])} "
              f"params={n_params:,} trainable={n_trainable:,}", flush=True)

    # ---- training loop ---------------------------------------------------- #
    best_f1, best_epoch, epoch_times, history = -1.0, -1, [], []
    ckpt_path = run_dir / "best.pt"
    train_start = time.time()
    for epoch in range(cfg["epochs"]):
        ddp_model.train()
        train_sampler.set_epoch(epoch)  # DDP: without this every epoch would use the SAME shuffle order
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        running_loss, n_seen = 0.0, 0
        for step, (inputs, labels) in enumerate(train_loader):
            if step >= steps_per_epoch:
                break
            inputs = {k: v.to(ctx.device, non_blocking=True) for k, v in inputs.items()}
            labels = labels.to(ctx.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=use_amp):
                logits = ddp_model(**inputs)
            loss = train_loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()  # DDP: gradients are averaged across GPUs during this call
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * len(labels)
            n_seen += len(labels)
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.time() - t0
        epoch_times.append(epoch_time)

        val = evaluate(model, eval_loaders["val"], n_classes, ctx, eval_loss_fn, use_amp)
        val_summary = summarize(val["cm"], classes)
        history.append({"epoch": epoch, "train_loss": running_loss / max(n_seen, 1), "val_loss": val["loss"],
                        "val_macro_f1": val_summary["macro_f1"], "val_accuracy": val_summary["accuracy"],
                        "epoch_time_s": epoch_time})

        if ctx.is_main:
            print(f"epoch {epoch:3d} | train loss {history[-1]['train_loss']:.4f} | val loss {val['loss']:.4f} | "
                  f"val macro-F1 {val_summary['macro_f1']:.4f} | acc {val_summary['accuracy']:.4f} | {epoch_time:.1f}s", flush=True)
            if writer:
                for k, v in history[-1].items():
                    if k != "epoch":
                        writer.add_scalar(k, v, epoch)
            if val_summary["macro_f1"] > best_f1:  # DDP: only rank 0 writes the checkpoint
                best_f1, best_epoch = val_summary["macro_f1"], epoch
                torch.save(model.state_dict(), ckpt_path)  # the unwrapped model: no "module." key prefix
    # All ranks must agree on which epoch was best, but only rank 0 tracked it;
    # the checkpoint file is the shared source of truth.
    barrier(ctx)
    train_wallclock = time.time() - train_start

    # ---- final test evaluation with the best checkpoint ------------------- #
    model.load_state_dict(torch.load(ckpt_path, map_location=ctx.device))
    best_val = summarize(evaluate(model, eval_loaders["val"], n_classes, ctx, eval_loss_fn, use_amp)["cm"], classes)
    test = summarize(evaluate(model, eval_loaders["test"], n_classes, ctx, eval_loss_fn, use_amp)["cm"], classes)

    results = {
        "name": cfg["name"], "config": cfg, "world_size": ctx.world_size,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_params": n_params, "n_trainable_params": n_trainable,
        "best_epoch": best_epoch, "val": best_val, "test": test, "history": history,
        # The first epoch includes start-up costs (cudnn autotune, worker spawn), so skip it for timing.
        "mean_epoch_time_s": float(np.mean(epoch_times[1:] if len(epoch_times) > 1 else epoch_times)),
        "train_wallclock_s": train_wallclock,
        "gpu_hours": train_wallclock * ctx.world_size / 3600,
        "n_train": len(datasets["train"]),
    }
    if ctx.is_main:
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))
        print(f"[{cfg['name']}] best epoch {best_epoch} | val macro-F1 {best_val['macro_f1']:.4f} | "
              f"TEST macro-F1 {test['macro_f1']:.4f} | acc {test['accuracy']:.4f} | "
              f"{results['mean_epoch_time_s']:.1f}s/epoch | {results['gpu_hours']:.2f} GPU-h", flush=True)
        if writer:
            writer.close()
    cleanup_distributed(ctx)
    return results


if __name__ == "__main__":
    main()
