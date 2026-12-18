from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


def generate_gradcam_heatmap(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_size: tuple[int, int],
) -> np.ndarray:
    """Compute encoder-layer Grad-CAM visual aid resized to (width, height)."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = _find_last_conv_layer(model)
    if target_layer is None:
        return np.zeros((target_size[1], target_size[0]), dtype=np.float32)

    fwd_handle = target_layer.register_forward_hook(
        lambda _m, _inp, out: activations.append(out.detach())
    )
    bwd_handle = target_layer.register_full_backward_hook(
        lambda _m, _gin, gout: gradients.append(gout[0].detach())
    )

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = torch.sigmoid(logits).mean()
        score.backward()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    if not activations or not gradients:
        return np.zeros((target_size[1], target_size[0]), dtype=np.float32)

    act = activations[0][0]
    grad = gradients[0][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam = cam / cam_max
    return cv2.resize(cam.astype(np.float32), target_size, interpolation=cv2.INTER_LINEAR)


def render_heatmap_overlay(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _find_last_conv_layer(model: nn.Module) -> nn.Module | None:
    encoder = getattr(getattr(model, "net", model), "encoder", model)
    last_conv: nn.Module | None = None
    for module in encoder.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv
