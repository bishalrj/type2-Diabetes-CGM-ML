"""Pydantic schemas for configurable clinical dataset mapping and import."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DatasetMappingConfig(BaseModel):
    """
    Configurable schema mapping for public Type-2 Diabetes research datasets
    such as ShanghaiT2DM or custom clinical cohorts.
    """

    dataset_name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = None
    patient_id_column: str = Field(..., description="Column name for patient identifier.")
    timestamp_column: Optional[str] = Field(
        default=None, description="Optional column name for CGM or visit timestamp."
    )
    cgm_glucose_column: Optional[str] = Field(
        default=None, description="Optional column name if file also contains CGM glucose."
    )
    cgm_unit: Literal["mg/dL", "mmol/L"] = "mg/dL"
    source_device: str = "research_cgm"

    # Demographics
    age_column: Optional[str] = None
    sex_column: Optional[str] = None

    # Clinical measurements (column -> canonical field)
    clinical_column_map: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Mapping of source dataset column names to canonical ClinicalMeasurement fields "
            "(e.g., {'HbA1c (%)': 'hba1c_percent', 'BMI (kg/m2)': 'bmi'})."
        ),
    )
    clinical_units: dict[str, Literal["mg/dL", "mmol/L"]] = Field(
        default_factory=dict,
        description="Optional unit overrides for glucose clinical fields (e.g., fasting_glucose_mg_dl).",
    )

    # Label mapping & preservation
    diagnosis_column: Optional[str] = Field(
        default=None, description="Column containing confirmed clinical diagnosis label."
    )
    label_value_map: dict[str, str] = Field(
        default_factory=dict,
        description="Maps raw dataset label values to canonical labels while preserving raw value.",
    )
    label_definitions: dict[str, str] = Field(
        default_factory=dict,
        description="Preserves original clinical definitions for each label value.",
    )
    default_label_definition: Optional[str] = None
    is_confirmed_clinical_dataset: bool = Field(
        default=True,
        description="Must be False for synthetic/simulated datasets; simulated data cannot confirm diagnoses.",
    )
    is_simulated_source: bool = False


class ClinicalRecordValidationIssue(BaseModel):
    """Validation issue encountered while parsing a clinical dataset row."""

    row_index: int
    patient_id: Optional[str] = None
    field: str
    issue: str
    raw_value: Optional[Any] = None


class ClinicalDatasetImportResponse(BaseModel):
    """Response summarizing clinical dataset validation, mapping, and DB persistence."""

    status: str
    dataset_name: str
    rows_read: int
    patients_upserted: int
    clinical_records_created: int
    cgm_records_persisted: int
    unmapped_columns: list[str] = Field(default_factory=list)
    missing_configured_columns: list[str] = Field(default_factory=list)
    validation_issues: list[ClinicalRecordValidationIssue] = Field(default_factory=list)
    preserved_label_counts: dict[str, int] = Field(default_factory=dict)
