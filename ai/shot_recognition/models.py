"""Shot recognition models: frame-based CNN baseline and CNN-LSTM."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    if name == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone {name}")
    return m, dim


class FrameCNN(nn.Module):
    """Model A: per-frame classifier; clip logits = mean of frame logits."""

    kind = "frame_cnn"

    def __init__(self, num_classes: int, backbone: str = "resnet18", pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone, dim = _backbone(backbone, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,T,3,H,W)
        b, t = x.shape[:2]
        feats = self.backbone(x.flatten(0, 1))
        logits = self.head(feats).view(b, t, -1)
        return logits.mean(1)


class CNNLSTM(nn.Module):
    """Model B: CNN features per frame -> (bi)LSTM over time -> classifier."""

    kind = "cnn_lstm"

    def __init__(self, num_classes: int, backbone: str = "resnet18", pretrained: bool = True,
                 hidden: int = 256, layers: int = 1, dropout: float = 0.3, bidirectional: bool = False):
        super().__init__()
        self.backbone, dim = _backbone(backbone, pretrained)
        self.lstm = nn.LSTM(dim, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if layers > 1 else 0.0)
        out = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        feats = self.backbone(x.flatten(0, 1)).view(b, t, -1)
        seq, _ = self.lstm(feats)
        return self.head(seq[:, -1])


def build_model(kind: str, num_classes: int, **kw) -> nn.Module:
    if kind == "frame_cnn":
        return FrameCNN(num_classes, **{k: v for k, v in kw.items() if k in ("backbone", "pretrained", "dropout")})
    if kind == "cnn_lstm":
        return CNNLSTM(num_classes, **kw)
    raise ValueError(f"Unknown model kind {kind}")
