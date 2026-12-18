from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.errors import ProblemDetailError
from backend.app.db.models import AnalysisRecord, AppSettingRecord, ModelRecord
from ml.src.evaluation.morphology import extract_pixel_morphology
from ml.src.explainability.gradcam import generate_gradcam_heatmap, render_heatmap_overlay
from ml.src.models.segmentation import EndozoSegmentationModel, load_checkpoint, select_device

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALLOWED_FORMATS = {"JPEG", "PNG"}


class InferenceEngine:
    def __init__(self) -> None:
        self._cache_key: str | None = None
        self._model: EndozoSegmentationModel | None = None
        self._metadata: dict[str, Any] = {}
        self.device = select_device()

    def _get_loaded_model(self, model_record: ModelRecord) -> tuple[EndozoSegmentationModel, dict[str, Any]]:
        ckpt_path = Path(model_record.checkpoint_path) if model_record.checkpoint_path else None
        if not ckpt_path or not ckpt_path.is_file():
            raise ProblemDetailError(
                status_code=422,
                title="Trained Checkpoint Not Installed",
                detail=(
                    f"Model '{model_record.id}' has no trained checkpoint installed. "
                    "Train the Kvasir-SEG baseline in Google Colab and place "
                    "'best_kvasir_seg_unet_effb0.pt' in artifacts/checkpoints/."
                ),
            )

        key = f"{ckpt_path}:{ckpt_path.stat().st_mtime_ns}"
        if self._cache_key != key or self._model is None:
            self._model, self._metadata = load_checkpoint(ckpt_path, device=self.device)
            self._cache_key = key
        return self._model, self._metadata

    def validate_and_decode_image(self, raw_bytes: bytes, filename: str) -> tuple[np.ndarray, str, int, int]:
        max_bytes = settings.endozo_max_upload_mb * 1024 * 1024
        if len(raw_bytes) == 0:
            raise ProblemDetailError(400, "Empty File", "Uploaded file is empty.")
        if len(raw_bytes) > max_bytes:
            raise ProblemDetailError(
                413,
                "File Too Large",
                f"Maximum allowed image size is {settings.endozo_max_upload_mb} MB.",
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_format = (img.format or "").upper()
                if img_format not in ALLOWED_FORMATS:
                    raise ProblemDetailError(
                        415,
                        "Unsupported Image Format",
                        f"Only JPG, JPEG, and PNG images are accepted (got '{img_format or 'unknown'}').",
                    )
                normalized = ImageOps.exif_transpose(img).convert("RGB")
                rgb = np.asarray(normalized, dtype=np.uint8)
        except ProblemDetailError:
            raise
        except Exception as exc:
            raise ProblemDetailError(400, "Invalid Image", f"Could not decode '{filename}': {exc}") from exc

        digest = hashlib.sha256(raw_bytes).hexdigest()
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        return rgb, digest, w, h

    def run_analysis(
        self,
        db: Session,
        raw_bytes: bytes,
        filename: str,
        model_record: ModelRecord,
        dataset_source: str = "user_upload_deidentified",
    ) -> AnalysisRecord:
        t0 = time.perf_counter()
        rgb, digest, w, h = self.validate_and_decode_image(raw_bytes, filename)
        model, metadata = self._get_loaded_model(model_record)

        img_size = int(metadata.get("image_size", 256))
        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

        use_tta = bool(metadata.get("use_tta", "v2" in model_record.id))
        mean_prob_t, std_prob_t = model.predict_mc_dropout(tensor, passes=5, use_tta=use_tta)
        mean_prob = cv2.resize(mean_prob_t[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
        std_prob = cv2.resize(std_prob_t[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)

        binary_mask = (mean_prob >= 0.5).astype(np.uint8)
        morphology = extract_pixel_morphology(rgb, binary_mask)

        # Calibrated confidence & uncertainty from foreground region (or full frame if empty)
        fg_mask = binary_mask > 0
        if fg_mask.any():
            mean_fg_prob = float(mean_prob[fg_mask].mean())
            mc_std = float(std_prob[fg_mask].mean())
        else:
            mean_fg_prob = float(mean_prob.max())
            mc_std = float(std_prob.mean())

        clipped_p = np.clip(mean_prob, 1e-6, 1.0 - 1e-6)
        entropy = float(np.mean(-(clipped_p * np.log2(clipped_p) + (1.0 - clipped_p) * np.log2(1.0 - clipped_p))))
        calibrated_conf = round(max(0.0, min(1.0, mean_fg_prob * (1.0 - min(0.5, mc_std * 2.0)))), 4)

        thresh_row = db.get(AppSettingRecord, "abstention_threshold")
        abstention_threshold = float(json.loads(thresh_row.value_json)) if thresh_row else settings.endozo_abstention_threshold
        abstained = calibrated_conf < abstention_threshold or not fg_mask.any()
        abstention_reason = (
            "No lesion region exceeded 0.50 segmentation probability."
            if not fg_mask.any()
            else (
                f"Calibrated confidence ({calibrated_conf:.2f}) is below abstention threshold ({abstention_threshold:.2f})."
                if calibrated_conf < abstention_threshold
                else None
            )
        )

        heatmap = generate_gradcam_heatmap(model, tensor, target_size=(w, h))
        heatmap_overlay = render_heatmap_overlay(rgb, heatmap, alpha=0.45)

        analysis_id = f"anl_{uuid.uuid4().hex[:12]}"
        art_dir = settings.artifacts_root / "derived" / analysis_id
        art_dir.mkdir(parents=True, exist_ok=True)

        orig_path = settings.artifacts_root / "uploads" / f"{analysis_id}.png"
        mask_path = art_dir / "mask.png"
        overlay_path = art_dir / "overlay.png"
        heatmap_path = art_dir / "heatmap.png"

        Image.fromarray(rgb).save(orig_path)
        Image.fromarray((binary_mask * 255).astype(np.uint8)).save(mask_path)

        # Cool steel-blue translucent segmentation overlay (no red/green clinical risk badges)
        overlay_rgb = rgb.copy().astype(np.float32)
        tint = np.array([37.0, 99.0, 235.0], dtype=np.float32)
        overlay_rgb[fg_mask] = 0.55 * overlay_rgb[fg_mask] + 0.45 * tint
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay_u8 = np.clip(overlay_rgb, 0, 255).astype(np.uint8)
        cv2.drawContours(overlay_u8, contours, -1, (255, 255, 255), 2)
        Image.fromarray(overlay_u8).save(overlay_path)
        Image.fromarray(heatmap_overlay).save(heatmap_path)

        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        prediction = {
            "supported_task": "polyp_segmentation",
            "lesion_region_detected": bool(fg_mask.any()),
            "mean_foreground_probability": round(mean_fg_prob, 4),
            "mask_coverage_ratio": morphology["mask_coverage_ratio"],
            "pathology_label": None,
            "pathology_status": "UNSUPPORTED_BY_MODEL",
            "pathology_note": "Trained on Kvasir-SEG segmentation masks only; histology classification is not supported by this checkpoint.",
        }
        uncertainty = {
            "method": "mc_dropout_5pass_4view_tta" if use_tta else "mc_dropout_5pass",
            "temperature_t": round(model.temperature, 4),
            "tta_views": 4 if use_tta else 1,
            "calibrated_confidence": calibrated_conf,
            "mc_dropout_std": round(mc_std, 4),
            "predictive_entropy_bits": round(entropy, 4),
            "abstention_threshold": abstention_threshold,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
        }
        artifacts = {
            "original_path": str(orig_path),
            "mask_path": str(mask_path),
            "overlay_path": str(overlay_path),
            "heatmap_path": str(heatmap_path),
        }

        record = AnalysisRecord(
            id=analysis_id,
            filename=Path(filename).name,
            input_sha256=digest,
            width=w,
            height=h,
            model_id=model_record.id,
            model_version=model_record.version,
            task=model_record.task,
            status="completed",
            processing_ms=elapsed_ms,
            prediction_json=json.dumps(prediction),
            uncertainty_json=json.dumps(uncertainty),
            morphology_json=json.dumps(morphology),
            artifacts_json=json.dumps(artifacts),
            dataset_source=dataset_source,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record


inference_engine = InferenceEngine()
