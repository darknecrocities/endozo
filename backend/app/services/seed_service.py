from __future__ import annotations

import json
from pathlib import Path
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import AppSettingRecord, DatasetRecord, ModelRecord
from ml.src.models.segmentation import checkpoint_sha256

SPEC_DATASETS = [
    {
        "id": "kvasir-seg",
        "name": "Kvasir-SEG",
        "role": "Colorectal polyp segmentation baseline",
        "version": "1.0 (SimulaMet)",
        "source_url": "https://datasets.simula.no/kvasir-seg/",
        "license_name": "Research & educational use (SimulaMet)",
        "access_status": "PUBLIC_OPEN",
        "pathology_labels_available": False,
        "sample_count": 1000,
        "split_strategy": "deterministic_seeded_80_10_10_deduped",
        "schema_notes": "1,000 polyp RGB images paired with binary masks. Masks do not provide histology outcomes.",
    },
    {
        "id": "pibadb",
        "name": "PIBAdb",
        "role": "Primary pathology-aware colorectal lesion dataset",
        "version": "PubMed 41863886",
        "source_url": "https://pubmed.ncbi.nlm.nih.gov/41863886/",
        "license_name": "Verify institutional/upstream license",
        "access_status": "NEEDS_ACCESS_REQUEST",
        "pathology_labels_available": True,
        "sample_count": 0,
        "split_strategy": "patient_grouped_required",
        "schema_notes": "Pathology linkage pending formal dataset access verification.",
    },
    {
        "id": "piccolo",
        "name": "PICCOLO",
        "role": "Endoscopic appearance, classification, and clinical metadata",
        "version": "PD177",
        "source_url": "https://www.biobancovasco.bioef.eus/en/Sample-and-data-e-catalog/PD177-Databases-EN.html",
        "license_name": "Biobanco Vasco access agreement",
        "access_status": "NEEDS_ACCESS_REQUEST",
        "pathology_labels_available": True,
        "sample_count": 0,
        "split_strategy": "patient_grouped_required",
        "schema_notes": "Inspect field definitions and label availability before multimodal fusion.",
    },
    {
        "id": "hyperkvasir",
        "name": "HyperKvasir",
        "role": "Visual representation learning and broader GI categories",
        "version": "1.0",
        "source_url": "https://datasets.simula.no/hyper-kvasir/",
        "license_name": "Research & educational use (SimulaMet)",
        "access_status": "PUBLIC_OPEN",
        "pathology_labels_available": False,
        "sample_count": 10662,
        "split_strategy": "unassigned",
        "schema_notes": "Broad GI endoscopy classes; do not treat non-colorectal classes as pathology labels.",
    },
    {
        "id": "ps-nbi2k",
        "name": "PS-NBI2K",
        "role": "Narrow-Band Imaging (NBI) lesion analysis and segmentation",
        "version": "Index",
        "source_url": "https://github.com/cloneiq/Awesome-GI-Endoscopy-Datasets",
        "license_name": "Confirm upstream license",
        "access_status": "NEEDS_VERIFICATION",
        "pathology_labels_available": False,
        "sample_count": 0,
        "split_strategy": "unassigned",
        "schema_notes": "Confirm NBI annotation format and licensing prior to training.",
    },
    {
        "id": "polypgen",
        "name": "PolypGen",
        "role": "Multi-center external generalization evaluation",
        "version": "Synapse syn26376615",
        "source_url": "https://www.synapse.org/Synapse:syn26376615/wiki/613312",
        "license_name": "Synapse research terms",
        "access_status": "NEEDS_ACCESS_REQUEST",
        "pathology_labels_available": False,
        "sample_count": 0,
        "split_strategy": "external_center_holdout",
        "schema_notes": "Reserved for external generalization evaluation only.",
    },
]


MODEL_SPECS = [
    {
        "id": "kvasir-seg-unet-effb0-v1",
        "name": "Kvasir-SEG U-Net (EfficientNet-B0)",
        "version": "1.0.0",
        "task": "polyp_segmentation",
        "architecture": "U-Net + MC Dropout",
        "encoder": "efficientnet-b0",
        "dataset_id": "kvasir-seg",
        "ckpt_filename": "best_kvasir_seg_unet_effb0.pt",
        "outputs": ["polyp_segmentation_mask", "pixel_morphology", "mc_dropout_uncertainty", "gradcam_heatmap"],
    },
    {
        "id": "kvasir-seg-fpn-mitb2-v2",
        "name": "Kvasir-SEG FPN (MiT-B2 Transformer + TTA)",
        "version": "2.0.0",
        "task": "polyp_segmentation",
        "architecture": "FPN + PraNet Loss + Temp Scaling",
        "encoder": "mit_b2",
        "dataset_id": "kvasir-seg",
        "ckpt_filename": "best_kvasir_seg_fpn_mitb2.pt",
        "outputs": [
            "polyp_segmentation_mask",
            "pixel_morphology",
            "mc_dropout_uncertainty",
            "temperature_calibrated_prob",
            "4view_tta",
            "gradcam_heatmap",
        ],
    },
]


def seed_initial_registry(db: Session) -> None:
    for item in SPEC_DATASETS:
        if db.get(DatasetRecord, item["id"]) is None:
            db.add(DatasetRecord(**item))

    has_active = any(m.is_active for m in db.query(ModelRecord).all())
    v2_ckpt = settings.artifacts_root / "checkpoints" / "best_kvasir_seg_fpn_mitb2.pt"

    for spec in MODEL_SPECS:
        ckpt_path = settings.artifacts_root / "checkpoints" / spec["ckpt_filename"]
        ckpt_exists = ckpt_path.is_file()
        ckpt_sha = checkpoint_sha256(ckpt_path) if ckpt_exists else ""
        status = "ready" if ckpt_exists else "checkpoint_missing"

        existing = db.get(ModelRecord, spec["id"])
        if existing is None:
            should_activate = (not has_active) and (
                (spec["id"] == "kvasir-seg-fpn-mitb2-v2" and v2_ckpt.is_file())
                or (spec["id"] == "kvasir-seg-unet-effb0-v1" and not v2_ckpt.is_file())
            )
            db.add(
                ModelRecord(
                    id=spec["id"],
                    name=spec["name"],
                    version=spec["version"],
                    task=spec["task"],
                    architecture=spec["architecture"],
                    encoder=spec["encoder"],
                    dataset_id=spec["dataset_id"],
                    checkpoint_path=str(ckpt_path) if ckpt_exists else "",
                    checkpoint_sha256=ckpt_sha,
                    status=status,
                    supported_outputs_json=json.dumps(spec["outputs"]),
                    metrics_json=json.dumps({}),
                    is_active=should_activate,
                )
            )
            if should_activate:
                has_active = True
        elif ckpt_exists and existing.status != "ready":
            existing.checkpoint_path = str(ckpt_path)
            existing.checkpoint_sha256 = ckpt_sha
            existing.status = "ready"

    default_settings = {
        "abstention_threshold": settings.endozo_abstention_threshold,
        "default_overlay_opacity": settings.endozo_default_overlay_opacity,
    }
    for key, val in default_settings.items():
        if db.get(AppSettingRecord, key) is None:
            db.add(AppSettingRecord(key=key, value_json=json.dumps(val)))

    db.commit()


def sync_checkpoint_status(db: Session, model: ModelRecord) -> ModelRecord:
    default_name = (
        "best_kvasir_seg_fpn_mitb2.pt"
        if "mitb2" in model.id
        else "best_kvasir_seg_unet_effb0.pt"
    )
    ckpt = Path(model.checkpoint_path) if model.checkpoint_path else (
        settings.artifacts_root / "checkpoints" / default_name
    )
    if ckpt.is_file():
        model.checkpoint_path = str(ckpt)
        model.checkpoint_sha256 = checkpoint_sha256(ckpt)
        model.status = "ready"
    else:
        model.status = "checkpoint_missing"
    db.commit()
    db.refresh(model)
    return model
