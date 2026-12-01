"""Public CGM dataset adapter with unit validation and provenance preservation."""

from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from app.schemas.sources import UnifiedCGMRecord
from app.services.adapters.base import AdapterResult, CGMSourceAdapter
from app.utils.datetime_utils import parse_timestamp_utc
from app.utils.glucose_units import convert_to_mg_dl, normalize_unit_name


class PublicDatasetAdapter(CGMSourceAdapter):
    """
    Loads publicly available CGM CSV/TSV/XLSX files, preserving original patient identifiers,
    original timestamps, validated units, and dataset provenance.
    """

    source_type = "public_dataset"

    PATIENT_COLS = ("patient_id", "external_patient_id", "subject_id", "Patient Number", "id")
    TIME_COLS = ("recorded_at", "timestamp", "dateString", "Date", "datetime", "time")
    GLUCOSE_COLS = (
        "glucose_mg_dl",
        "glucose_value",
        "glucose",
        "CGM (mg / dl)",
        "sgv",
        "bg",
    )
    UNIT_COLS = ("glucose_unit", "raw_unit", "unit", "units")
    LABEL_COLS = ("Diagnosis", "confirmed_diagnosis", "diagnosis", "label", "group")

    @staticmethod
    def _pick_col(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
        lower_map = {c.strip().lower(): c for c in columns}
        for cand in candidates:
            if cand.lower() in lower_map:
                return lower_map[cand.lower()]
        return None

    def load_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        dataset_name: str = "PublicCGMDataset",
        dataset_id: Optional[str] = None,
        default_patient_id: Optional[str] = None,
        default_unit: str = "mg/dL",
        source_device: str = "Public-CGM-Dataset",
    ) -> AdapterResult:
        """Parse and validate a public CGM file into UnifiedCGMRecord objects with provenance."""
        suffix = Path(filename).suffix.lower()
        buf = io.BytesIO(file_bytes)
        if suffix in {".csv", ""}:
            df = pd.read_csv(buf)
        elif suffix == ".tsv":
            df = pd.read_csv(buf, sep="\t")
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(buf)
        else:
            raise ValueError(f"Unsupported public dataset file extension: {suffix}")

        df.columns = [str(c).strip() for c in df.columns]
        cols = list(df.columns)
        sha256 = hashlib.sha256(file_bytes).hexdigest()
        resolved_dataset_id = dataset_id or f"{dataset_name}:{sha256[:12]}"

        ts_col = self._pick_col(cols, self.TIME_COLS)
        glu_col = self._pick_col(cols, self.GLUCOSE_COLS)
        pid_col = self._pick_col(cols, self.PATIENT_COLS)
        unit_col = self._pick_col(cols, self.UNIT_COLS)
        label_col = self._pick_col(cols, self.LABEL_COLS)

        if ts_col is None or glu_col is None:
            raise ValueError(
                f"Public dataset '{filename}' must contain timestamp and glucose columns."
            )
        if pid_col is None and not default_patient_id:
            raise ValueError(
                f"Public dataset '{filename}' lacks a patient identifier column and no fallback patient_id was supplied."
            )

        validated_default_unit = normalize_unit_name(default_unit)
        ingested_at = datetime.now(timezone.utc).isoformat()
        provenance_base = {
            "dataset_name": dataset_name,
            "dataset_id": resolved_dataset_id,
            "filename": filename,
            "sha256": sha256,
            "ingested_at": ingested_at,
            "source_columns": cols,
            "source_type": "public_dataset",
        }

        records: list[UnifiedCGMRecord] = []
        preserved_labels: dict[str, set[str]] = {}

        for _, row in df.iterrows():
            raw_pid = row[pid_col] if pid_col else default_patient_id
            if raw_pid is None or pd.isna(raw_pid) or str(raw_pid).strip() == "":
                continue
            pid = str(raw_pid).strip()

            raw_ts = row[ts_col]
            parsed_ts = parse_timestamp_utc(raw_ts)
            if parsed_ts is None:
                continue

            raw_glu = row[glu_col]
            if raw_glu is None or pd.isna(raw_glu):
                continue
            try:
                glu_num = float(raw_glu)
            except (TypeError, ValueError):
                continue

            row_unit_raw = str(row[unit_col]).strip() if unit_col and pd.notna(row[unit_col]) else validated_default_unit
            unit_norm = normalize_unit_name(row_unit_raw)
            glu_mg_dl = convert_to_mg_dl(glu_num, unit_norm)
            if glu_mg_dl <= 0:
                continue

            orig_label = (
                str(row[label_col]).strip()
                if label_col and pd.notna(row[label_col]) and str(row[label_col]).strip() != ""
                else None
            )
            if orig_label:
                preserved_labels.setdefault(pid, set()).add(orig_label)

            row_prov = {
                **provenance_base,
                "original_unit": unit_norm,
                "original_value": glu_num,
                "original_label": orig_label,
            }
            records.append(
                UnifiedCGMRecord(
                    patient_id=pid,
                    timestamp=parsed_ts,
                    glucose_value=round(glu_mg_dl, 2),
                    glucose_unit="mg/dL",
                    source_type="public_dataset",
                    dataset_id=resolved_dataset_id,
                    is_synthetic=False,
                    original_timestamp=str(raw_ts),
                    source_device=source_device,
                    provenance=row_prov,
                )
            )

        provenance_summary = {
            **provenance_base,
            "records_loaded": len(records),
            "preserved_labels_by_patient": {k: sorted(v) for k, v in preserved_labels.items()},
        }
        return AdapterResult(
            source_type="public_dataset",
            dataset_id=resolved_dataset_id,
            is_synthetic=False,
            records=records,
            provenance=provenance_summary,
        )

    def to_unified_dict_list(self, result: AdapterResult) -> list[dict[str, Any]]:
        """Convert UnifiedCGMRecord items into preprocessing-compatible dicts."""
        return [
            {
                "patient_id": r.patient_id,
                "recorded_at": r.timestamp,
                "glucose_mg_dl": r.glucose_value,
                "raw_glucose_value": (r.provenance or {}).get("original_value", r.glucose_value),
                "raw_unit": (r.provenance or {}).get("original_unit", r.glucose_unit),
                "source_device": r.source_device or "Public-CGM-Dataset",
                "data_source": "public_dataset",
                "dataset_id": r.dataset_id,
                "source_provenance": r.provenance,
                "is_simulated": False,
            }
            for r in result.records
        ]
