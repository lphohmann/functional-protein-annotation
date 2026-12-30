"""Model factory: build a model plus its matching batch collator from a config dict."""

from __future__ import annotations

from kobench.data import EsmCollator, ResNetCollator
from kobench.models.resnet1d import ResNet1d


def build_model_and_collator(cfg: dict, n_classes: int):
    kind = cfg["model"]
    if kind == "resnet1d":
        model = ResNet1d(n_classes, layers=tuple(cfg["resnet_layers"]), base_width=cfg["resnet_width"])
        return model, ResNetCollator(cfg["max_len"])
    if kind in ("esm_lora", "esm_full"):
        # Imported lazily so ResNet-only runs do not need transformers/peft.
        from kobench.models.esm_model import EsmClassifier, load_tokenizer

        mode = "lora" if kind == "esm_lora" else "full"
        model = EsmClassifier(
            cfg["esm_model"], n_classes, mode=mode,
            lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        )
        return model, EsmCollator(load_tokenizer(cfg["esm_model"]), cfg["max_len"])
    raise ValueError(f"unknown model {kind!r}")
