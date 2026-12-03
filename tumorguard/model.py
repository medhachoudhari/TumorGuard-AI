"""2D U-Net (historical architecture) and safe, strict checkpoint loading.

The model takes 3 channels (FLAIR, T1ce, T2) at 128x128 and emits ONE logit
channel: a binary whole-tumour (any BraTS label > 0) segmentation. It does not
produce WT/TC/ET sub-regions.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .config import DROPOUT_RATE, MODALITIES


class CheckpointError(RuntimeError):
    """Checkpoint missing, hash mismatch, or incompatible with the architecture."""


class ConvBlock(nn.Module):
    """Conv-BN-ReLU-Dropout-Conv-BN-ReLU (identical layout to the historical model)."""

    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = DROPOUT_RATE):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TumorGuardUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = len(MODALITIES),
        out_channels: int = 1,
        dropout_rate: float = DROPOUT_RATE,
    ):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.enc1 = ConvBlock(in_channels, 32, dropout_rate)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(32, 64, dropout_rate)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(64, 128, dropout_rate)
        self.bottleneck_drop = nn.Dropout(p=dropout_rate)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64, dropout_rate)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32, dropout_rate)
        self.outc = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck_drop(self.bottleneck(self.pool2(e2)))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.outc(d1)  # raw logits; apply sigmoid for probabilities


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class LoadedModel:
    model: TumorGuardUNet
    checkpoint_path: Path
    sha256: str
    sha256_verified: bool  # True only if an expected hash was supplied and matched
    metadata: dict  # scalar fields stored in the checkpoint (epoch, val_loss, ...)
    parameter_count: int


def load_checkpoint(
    path: Path | str,
    expected_sha256: str | None = None,
    device: str = "cpu",
) -> LoadedModel:
    """Load the checkpoint without executing pickled code and with strict key matching.

    The file is never modified. Raises CheckpointError on any problem.
    """
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint not found: {path}")
    digest = sha256_file(path)
    if expected_sha256 and digest != expected_sha256.lower():
        raise CheckpointError(
            f"Checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {digest}"
        )
    try:
        raw = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:  # unpickling errors, truncated file, ...
        raise CheckpointError(f"Failed to load checkpoint safely: {exc}") from exc
    if not isinstance(raw, dict) or "model_state_dict" not in raw:
        raise CheckpointError("Checkpoint must be a dict containing 'model_state_dict'.")
    model = TumorGuardUNet()
    try:
        model.load_state_dict(raw["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"Checkpoint incompatible with architecture: {exc}") from exc
    model.to(device).eval()
    metadata = {k: v for k, v in raw.items() if k != "model_state_dict"}
    return LoadedModel(
        model=model,
        checkpoint_path=path,
        sha256=digest,
        sha256_verified=bool(expected_sha256),
        metadata=metadata,
        parameter_count=sum(p.numel() for p in model.parameters()),
    )
