"""ESM-2 protein language model with a classification head.

Three ways to use the same backbone (the `mode` argument):
  * "frozen": backbone not trained; used for embedding extraction (see scripts/frozen_probe.py)
  * "lora":   backbone frozen, small low-rank adapters (LoRA) trained inside attention
  * "full":   every weight trained (needs more memory/time)

LoRA in one sentence: instead of updating a weight matrix W, learn a low-rank
update B @ A (rank r, e.g. 8) and use W + (alpha/r) * B @ A. Only A and B train,
so <5% of the parameters change, and optimizer memory shrinks accordingly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

ESM_MODELS = {
    "esm2_8m": "facebook/esm2_t6_8M_UR50D",
    "esm2_35m": "facebook/esm2_t12_35M_UR50D",
}


def load_tokenizer(model_key: str):
    return AutoTokenizer.from_pretrained(ESM_MODELS[model_key])


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token embeddings over real (non-padding) positions."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)  # (B, L, 1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class EsmClassifier(nn.Module):
    def __init__(
        self,
        model_key: str,
        n_classes: int,
        mode: str = "lora",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        # add_pooling_layer=False: we do our own mean pooling, so skip the unused pooler.
        self.backbone = AutoModel.from_pretrained(ESM_MODELS[model_key], add_pooling_layer=False)
        hidden_size = self.backbone.config.hidden_size

        if mode in ("frozen", "lora"):
            for p in self.backbone.parameters():
                p.requires_grad = False  # freeze first; LoRA adds new trainable weights on top
        if mode == "lora":
            from peft import LoraConfig, get_peft_model

            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=["query", "value"],  # attention projections inside each ESM layer
            )
            self.backbone = get_peft_model(self.backbone, config)
        elif mode not in ("frozen", "full"):
            raise ValueError(f"unknown mode {mode!r}")

        self.head = nn.Linear(hidden_size, n_classes)  # always trained

    def embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return mean_pool(hidden, attention_mask)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(input_ids, attention_mask))
