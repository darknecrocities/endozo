from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def _build_smp_net(
    architecture: str,
    encoder_name: str,
    encoder_weights: str | None,
    classes: int,
) -> nn.Module:
    arch_norm = architecture.lower()
    if arch_norm == "fpn":
        return smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=classes,
        )
    if arch_norm == "segformer":
        return smp.Segformer(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=classes,
        )
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=classes,
    )


class EndozoSegmentationModel(nn.Module):
    """Multi-architecture polyp segmentation model with MC Dropout, TTA, and temperature scaling."""

    def __init__(
        self,
        encoder_name: str = "efficientnet-b0",
        encoder_weights: str | None = "imagenet",
        classes: int = 1,
        dropout_p: float = 0.15,
        architecture: str = "Unet",
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.classes = classes
        self.dropout_p = dropout_p
        self.temperature = max(0.05, float(temperature))
        self.net = _build_smp_net(architecture, encoder_name, encoder_weights, classes)
        self.mc_dropout = nn.Dropout2d(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net.encoder(x)
        decoder_out = self.net.decoder(features)
        decoder_out = self.mc_dropout(decoder_out)
        return self.net.segmentation_head(decoder_out)

    def _predict_single_view(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x) / self.temperature
        return torch.sigmoid(logits)

    def predict_mc_dropout(
        self,
        x: torch.Tensor,
        passes: int = 5,
        use_tta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run stochastic MC Dropout passes (with optional 4-view TTA) for mean prob & epistemic std."""
        self.eval()
        self.mc_dropout.train()
        probs: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(max(1, passes)):
                if not use_tta:
                    probs.append(self._predict_single_view(x))
                else:
                    p0 = self._predict_single_view(x)
                    p1 = torch.flip(self._predict_single_view(torch.flip(x, dims=[3])), dims=[3])
                    p2 = torch.flip(self._predict_single_view(torch.flip(x, dims=[2])), dims=[2])
                    p3 = torch.flip(self._predict_single_view(torch.flip(x, dims=[2, 3])), dims=[2, 3])
                    probs.append(0.25 * (p0 + p1 + p2 + p3))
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
        "architecture": model.architecture,
        "encoder_name": model.encoder_name,
        "classes": model.classes,
        "dropout_p": model.dropout_p,
        "temperature": model.temperature,
        "metadata": metadata,
    }
    torch.save(payload, path)
    return checkpoint_sha256(path)


def load_checkpoint(
    path: Path, device: torch.device | None = None
) -> tuple[EndozoSegmentationModel, dict[str, Any]]:
    target_device = device or select_device()
    payload = torch.load(path, map_location=target_device, weights_only=False)
    meta = dict(payload.get("metadata", {}))
    architecture = payload.get("architecture") or meta.get("architecture", "Unet")
    temperature = float(payload.get("temperature") or meta.get("temperature_t", 1.0))
    model = EndozoSegmentationModel(
        encoder_name=payload.get("encoder_name", "efficientnet-b0"),
        encoder_weights=None,
        classes=int(payload.get("classes", 1)),
        dropout_p=float(payload.get("dropout_p", 0.15)),
        architecture=architecture,
        temperature=temperature,
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, meta
