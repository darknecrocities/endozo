from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import AnalysisRecord, ReportRecord
from backend.app.schemas.contracts import RESEARCH_DISCLAIMER


def generate_analysis_report(db: Session, analysis: AnalysisRecord, fmt: str) -> ReportRecord:
    report_id = f"rpt_{uuid.uuid4().hex[:10]}"
    out_dir = settings.artifacts_root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{report_id}_{analysis.id}.{fmt}"

    if fmt == "csv":
        _write_csv_report(analysis, out_path)
    else:
        _write_pdf_report(analysis, out_path)

    rec = ReportRecord(
        id=report_id,
        analysis_id=analysis.id,
        format=fmt,
        file_path=str(out_path),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def _write_csv_report(analysis: AnalysisRecord, path: Path) -> None:
    pred = json.loads(analysis.prediction_json)
    unc = json.loads(analysis.uncertainty_json)
    morph = json.loads(analysis.morphology_json)
    row = {
        "analysis_id": analysis.id,
        "timestamp_utc": analysis.created_at.isoformat(),
        "filename": analysis.filename,
        "input_sha256": analysis.input_sha256,
        "image_width_px": analysis.width,
        "image_height_px": analysis.height,
        "model_id": analysis.model_id,
        "model_version": analysis.model_version,
        "task": analysis.task,
        "lesion_region_detected": pred.get("lesion_region_detected"),
        "mean_foreground_probability": pred.get("mean_foreground_probability"),
        "mask_coverage_ratio": pred.get("mask_coverage_ratio"),
        "pathology_status": pred.get("pathology_status"),
        "calibrated_confidence": unc.get("calibrated_confidence"),
        "mc_dropout_std": unc.get("mc_dropout_std"),
        "abstained": unc.get("abstained"),
        "area_px": morph.get("area_px"),
        "perimeter_px": morph.get("perimeter_px"),
        "aspect_ratio": morph.get("aspect_ratio"),
        "circularity": morph.get("circularity"),
        "laplacian_texture_var": morph.get("laplacian_texture_var"),
        "research_notes": analysis.notes,
        "disclaimer": RESEARCH_DISCLAIMER,
    }
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _write_pdf_report(analysis: AnalysisRecord, path: Path) -> None:
    pred = json.loads(analysis.prediction_json)
    unc = json.loads(analysis.uncertainty_json)
    morph = json.loads(analysis.morphology_json)
    arts = json.loads(analysis.artifacts_json)

    c = canvas.Canvas(str(path), pagesize=letter)
    w, h = letter
    y = h - 0.7 * inch

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 16)
    c.drawString(0.65 * inch, y, "ENDOZO — Research Analysis Report")
    y -= 0.24 * inch

    c.setFillColor(colors.HexColor("#92400E"))
    c.setFont("Helvetica-Bold", 9)
    c.drawString(0.65 * inch, y, RESEARCH_DISCLAIMER)
    y -= 0.30 * inch

    c.setFillColor(colors.HexColor("#334155"))
    c.setFont("Helvetica", 9.5)
    meta_lines = [
        f"Analysis ID: {analysis.id}    |    Timestamp: {analysis.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Source File: {analysis.filename} ({analysis.width}x{analysis.height} px)    |    SHA-256: {analysis.input_sha256[:24]}...",
        f"Model: {analysis.model_id} (v{analysis.model_version})    |    Task: {analysis.task}    |    Latency: {analysis.processing_ms} ms",
    ]
    for line in meta_lines:
        c.drawString(0.65 * inch, y, line)
        y -= 0.18 * inch

    y -= 0.15 * inch
    img_w = 2.15 * inch
    img_h = 1.85 * inch
    panel_specs = [
        ("Original Image", arts.get("original_path")),
        ("Segmentation Overlay", arts.get("overlay_path")),
        ("Grad-CAM Aid", arts.get("heatmap_path")),
    ]
    for idx, (label, img_p) in enumerate(panel_specs):
        x = 0.65 * inch + idx * (img_w + 0.18 * inch)
        c.setFont("Helvetica-Bold", 8.5)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.drawString(x, y, label)
        if img_p and Path(img_p).is_file():
            c.drawImage(img_p, x, y - img_h - 0.08 * inch, width=img_w, height=img_h, preserveAspectRatio=True)

    y -= img_h + 0.42 * inch
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.drawString(0.65 * inch, y, "Supported Output, Uncertainty & Pixel-Space Morphology")
    y -= 0.22 * inch

    c.setFont("Helvetica", 9.5)
    c.setFillColor(colors.HexColor("#1E293B"))
    detail_lines = [
        f"Lesion Region Detected: {pred.get('lesion_region_detected')}   |   Mean Foreground Prob: {pred.get('mean_foreground_probability')}",
        f"Pathology Status: {pred.get('pathology_status')} (Kvasir-SEG segmentation masks do not carry histology labels)",
        f"Calibrated Confidence: {unc.get('calibrated_confidence')}   |   MC Dropout Std: {unc.get('mc_dropout_std')}   |   Abstained: {unc.get('abstained')}",
        f"Pixel Area: {morph.get('area_px')} px   |   Perimeter: {morph.get('perimeter_px')} px   |   Coverage: {morph.get('mask_coverage_ratio')}",
        f"Aspect Ratio: {morph.get('aspect_ratio')}   |   Circularity: {morph.get('circularity')}   |   Laplacian Var: {morph.get('laplacian_texture_var')}",
        f"Researcher Notes: {analysis.notes or 'None recorded.'}",
    ]
    for line in detail_lines:
        c.drawString(0.65 * inch, y, line[:105])
        y -= 0.20 * inch

    c.showPage()
    c.save()
