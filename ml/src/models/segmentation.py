from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class EndozoSegmentationModel(nn.Module):
    """U-Net polyp segmentation model with MC Dropout head for uncertainty."""

    def __init__(
        self,
        encoder_name: str = "efficientnet-b0",
        encoder_weights: str | None = "imagenet",
        classes: int = 1,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.classes = classes
        self.dropout_p = dropout_p
        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=classes,
        )
        self.mc_dropout = nn.Dropout2d(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net.encoder(x)
        decoder_out = self.net.decoder(features)
        decoder_out = self.mc_dropout(decoder_out)
        return self.net.segmentation_head(decoder_out)

    def predict_mc_dropout(
        self, x: torch.Tensor, passes: int = 5
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run stochastic forward passes to estimate mean probability and std."""
        self.eval()
        self.mc_dropout.train()
        probs: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(max(1, passes)):
                logits = self.forward(x)
                probs.append(torch.sigmoid(logits))
        self.eval()
        stacked = torch.stack(probs, dim=0)
        return stacked.mean(dim=0), stacked.std(dim=0, unbiased=False)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def checkpoint_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    model: EndozoSegmentationModel,
    path: Path,
    metadata: dict[str, Any],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "encoder_name": model.encoder_name,
        "classes": model.classes,
        "dropout_p": model.dropout_p,
        "metadata": metadata,
    }
    torch.save(payload, path)
    return checkpoint_sha256(path)


def load_checkpoint(
    path: Path, device: torch.device | None = None
) -> tuple[EndozoSegmentationModel, dict[str, Any]]:
    target_device = device or select_device()
    payload = torch.load(path, map_location=target_device, weights_only=False)
    model = EndozoSegmentationModel(
        encoder_name=payload.get("encoder_name", "efficientnet-b0"),
        encoder_weights=None,
        classes=int(payload.get("classes", 1)),
        dropout_p=float(payload.get("dropout_p", 0.15)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, dict(payload.get("metadata", {}))
