"""Clinical research dataset mapping and import endpoints."""

import json
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.dataset import ClinicalDatasetImportResponse, DatasetMappingConfig
from app.services.dataset_loader import (
    PRESET_MAPPINGS,
    ClinicalDatasetLoader,
    get_preset_mapping,
)

router = APIRouter(prefix="/api/datasets", tags=["Clinical Datasets"])


@router.get(
    "/mappings",
    response_model=dict[str, DatasetMappingConfig],
    summary="List built-in clinical dataset schema mappings",
    description="Return built-in configurable mappings for public T2D datasets such as ShanghaiT2DM.",
)
def list_preset_mappings() -> dict[str, DatasetMappingConfig]:
    """Return preset dataset schema mapping configurations."""
    return PRESET_MAPPINGS


@router.post(
    "/import",
    response_model=ClinicalDatasetImportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Import and validate a clinical T2D research dataset",
    description=(
        "Load a CSV, TSV, or XLSX clinical dataset using either a preset mapping (e.g., ShanghaiT2DM) "
        "or a custom JSON DatasetMappingConfig. Preserves confirmed clinical labels and never fabricates "
        "missing clinical measurements."
    ),
)
async def import_clinical_dataset(
    file: UploadFile = File(..., description="Clinical dataset file (.csv, .tsv, .xlsx)."),
    preset_name: Optional[str] = Form(
        default="ShanghaiT2DM",
        description="Preset mapping name if custom mapping_json is not supplied.",
    ),
    mapping_json: Optional[str] = Form(
        default=None,
        description="Optional JSON-serialized DatasetMappingConfig for custom dataset schemas.",
    ),
    ingest_cgm_if_present: bool = Form(default=True),
    db: Session = Depends(get_db),
) -> ClinicalDatasetImportResponse:
    """Validate and import a clinical research dataset into the database."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded dataset file must have a filename.",
        )

    if mapping_json:
        try:
            mapping = DatasetMappingConfig(**json.loads(mapping_json))
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid mapping_json: {exc}",
            ) from exc
    elif preset_name:
        mapping = get_preset_mapping(preset_name)
        if mapping is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown preset mapping '{preset_name}'. Available: {list(PRESET_MAPPINGS.keys())}",
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either preset_name or mapping_json.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded dataset file is empty.",
        )

    loader = ClinicalDatasetLoader()
    try:
        df = loader.read_dataframe(file_bytes, file.filename)
        return loader.import_dataframe(
            db=db,
            df=df,
            mapping=mapping,
            ingest_cgm_if_present=ingest_cgm_if_present,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
