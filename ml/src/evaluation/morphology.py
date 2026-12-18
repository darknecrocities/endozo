from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def extract_pixel_morphology(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute image-space morphology & texture descriptors in pixels only."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    area_px = int(mask_u8.sum())
    total_px = int(mask_u8.shape[0] * mask_u8.shape[1])
    coverage_ratio = round(area_px / max(1, total_px), 5)

    if area_px == 0:
        return {
            "unit_note": "Image-space pixel measurements only; no physical scale calibration.",
            "area_px": 0,
            "mask_coverage_ratio": 0.0,
            "perimeter_px": 0.0,
            "bbox_px": [0, 0, 0, 0],
            "aspect_ratio": 0.0,
            "circularity": 0.0,
            "mean_intensity": 0.0,
            "laplacian_texture_var": 0.0,
            "contour_count": 0,
        }

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    perimeter_px = float(cv2.arcLength(largest, True))
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = float(w / max(1, h))
    circularity = float((4.0 * math.pi * area_px) / max(1e-6, perimeter_px * perimeter_px))
    circularity = min(1.0, max(0.0, circularity))

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lesion_pixels = gray[mask_u8 > 0]
    mean_intensity = float(lesion_pixels.mean()) if lesion_pixels.size > 0 else 0.0

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_region = lap[mask_u8 > 0]
    lap_var = float(lap_region.var()) if lap_region.size > 0 else 0.0

    return {
        "unit_note": "Image-space pixel measurements only; no physical scale calibration.",
        "area_px": area_px,
        "mask_coverage_ratio": coverage_ratio,
        "perimeter_px": round(perimeter_px, 2),
        "bbox_px": [int(x), int(y), int(w), int(h)],
        "aspect_ratio": round(aspect_ratio, 3),
        "circularity": round(circularity, 3),
        "mean_intensity": round(mean_intensity, 2),
        "laplacian_texture_var": round(lap_var, 2),
        "contour_count": len(contours),
    }


def compute_segmentation_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.float32)
    targs = (targets >= 0.5).astype(np.float32)
    tp = float((preds * targs).sum())
    fp = float((preds * (1.0 - targs)).sum())
    fn = float(((1.0 - preds) * targs).sum())
    eps = 1e-7

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    brier = float(np.mean((probs - targs) ** 2))
    return {
        "dice": round(dice, 4),
        "iou": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "brier_score": round(brier, 4),
    }


def compute_expected_calibration_error(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    flat_p = probs.reshape(-1)
    flat_t = (targets.reshape(-1) >= 0.5).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = max(1, flat_p.size)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        in_bin = (flat_p >= lo) & (flat_p <= hi if idx == n_bins - 1 else flat_p < hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        acc = float(flat_t[in_bin].mean())
        conf = float(flat_p[in_bin].mean())
        ece += (count / total) * abs(acc - conf)
    return round(float(ece), 4)
