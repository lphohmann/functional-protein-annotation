"""1D bottleneck ResNet for protein sequences (plain PyTorch).

Input is a sequence of amino-acid
indices; the first operation one-hot encodes it to (batch, 20 channels, length),
so the data loader only ships small integer tensors.

Layout, with the default layers=(3, 8, 36, 3) = ResNet-152:
    stem:    conv(k=7, stride 2) -> BN -> ReLU -> maxpool(stride 2)
    stage 1-4: stacks of bottleneck blocks (1x1 -> 3 -> 1x1 conv, residual add)
    head:    global average pool -> linear
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kobench.data import PAD_IDX


class Bottleneck1d(nn.Module):
    """Residual block: 1x1 (reduce) -> 3 (spatial) -> 1x1 (expand), plus shortcut."""

    expansion = 4

    def __init__(self, in_channels: int, mid_channels: int, stride: int = 1):
        super().__init__()
        out_channels = mid_channels * self.expansion
        self.body = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, mid_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        # Zero-init the last BN scale so every block starts as the identity
        # function. This makes very deep nets (152 layers) much easier to train.
        nn.init.zeros_(self.body[-1].weight)

        # The shortcut needs a projection when the shape changes.
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.shortcut(x))


class ResNet1d(nn.Module):
    def __init__(
        self,
        n_classes: int,
        layers: tuple[int, ...] = (3, 8, 36, 3),
        base_width: int = 64,
        n_letters: int = PAD_IDX,
    ):
        super().__init__()
        self.n_letters = n_letters
        self.stem = nn.Sequential(
            nn.Conv1d(n_letters, base_width, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_width),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        stages, in_ch = [], base_width
        for i, n_blocks in enumerate(layers):
            mid = base_width * 2**i  # 64, 128, 256, 512
            blocks = []
            for j in range(n_blocks):
                stride = 2 if (j == 0 and i > 0) else 1  # downsample at the start of stages 2-4
                blocks.append(Bottleneck1d(in_ch, mid, stride))
                in_ch = mid * Bottleneck1d.expansion
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(in_ch, n_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # (B, L) ints -> (B, L, 21) one-hot -> drop the PAD column so padding is
        # an all-zero vector -> (B, 20, L) as Conv1d expects (channels first).
        x = F.one_hot(tokens, self.n_letters + 1)[..., : self.n_letters]
        x = x.transpose(1, 2).float()  # autocast (mixed precision) casts to fp16 inside the convs
        x = self.stages(self.stem(x))
        # NOTE: global average pooling also averages over padded positions. This
        # is a (documented) simplification.
        return self.fc(self.pool(x).flatten(1))
