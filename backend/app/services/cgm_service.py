"""CGM ingestion, querying, sync, and status orchestration service."""

from __future__ import annotations

import io
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import check_db_connection
from app.models.cgm_reading import CGMReading
from app.models.patient import Patient
from app.schemas.cgm import (
    CGMHistoryResponse,
    CGMLatestResponse,
    CGMReadingRead,
    CGMReadingsResponse,
    CGMStatusResponse,
    CGMSyncRequest,
    CGMSyncResponse,
    CGMUploadResponse,
)
from app.schemas.sources import SourceType, UnifiedCGMRecord, UnifiedReadingsResponse
from app.services.adapters.nightscout_adapter import NightscoutAdapter
from app.services.adapters.public_dataset_adapter import PublicDatasetAdapter
from app.services.cgm_simulator import generate_simulated_cgm_records
from app.services.nightscout_service import NightscoutService
from app.services.preprocessing import CGMPreprocessor
from app.utils.datetime_utils import ensure_utc

logger = logging.getLogger(__name__)


class PatientNotFoundError(LookupError):
    """Raised when a requested patient identifier does not exist."""


class CGMService:
    """Service layer encapsulating CGM persistence, querying, and synchronization."""

    @staticmethod
    def _to_read_schema(reading: CGMReading, external_patient_id: str) -> CGMReadingRead:
        return CGMReadingRead(
            id=reading.id,
            patient_id=external_patient_id,
            recorded_at=ensure_utc(reading.recorded_at),
            glucose_mg_dl=reading.glucose_mg_dl,
            raw_glucose_value=reading.raw_glucose_value,
            raw_unit=reading.raw_unit,
            source_device=reading.source_device,
            data_source=reading.data_source,
            trend_direction=reading.trend_direction,
            trend_arrow=reading.trend_arrow,
            is_simulated=reading.is_simulated,
            is_valid=reading.is_valid,
            quality_flags=reading.quality_flags,
            ingestion_batch_id=reading.ingestion_batch_id,
            created_at=ensure_utc(reading.created_at),
        )

    @staticmethod
    def persist_preprocessed_readings(
        db: Session,
        clean_records: list[dict[str, Any]],
        batch_id: Optional[str] = None,
        source_dataset: Optional[str] = None,
    ) -> tuple[int, int]:
        """
        Persist preprocessed CGM records into PostgreSQL/SQLAlchemy, deduplicating against
        existing rows by (patient_id, recorded_at, source_device).
        """
        if not clean_records:
            return 0, 0

        batch_token = batch_id or uuid.uuid4().hex[:16]
        records_by_patient: dict[str, list[dict[str, Any]]] = {}
        for rec in clean_records:
            records_by_patient.setdefault(rec["patient_id"], []).append(rec)

        persisted = 0
        skipped_existing = 0

        for ext_pid, p_records in records_by_patient.items():
            patient = (
                db.query(Patient).filter(Patient.external_patient_id == ext_pid).one_or_none()
            )
            all_simulated = all(bool(r.get("is_simulated", False)) for r in p_records)
            if patient is None:
                patient = Patient(
                    external_patient_id=ext_pid,
                    source_dataset=source_dataset or p_records[0].get("data_source", "cgm"),
                    is_synthetic=all_simulated,
                    label_confirmed=False,
                )
                db.add(patient)
                db.flush()

            min_ts = min(r["recorded_at"] for r in p_records)
            max_ts = max(r["recorded_at"] for r in p_records)
            existing_rows = (
                db.query(CGMReading.recorded_at, CGMReading.source_device)
                .filter(
                    CGMReading.patient_id == patient.id,
                    CGMReading.recorded_at >= min_ts,
                    CGMReading.recorded_at <= max_ts,
                )
                .all()
            )
            existing_keys = {
                (ensure_utc(row.recorded_at), row.source_device) for row in existing_rows
            }

            to_insert: list[CGMReading] = []
            for rec in p_records:
                key = (ensure_utc(rec["recorded_at"]), rec["source_device"])
                if key in existing_keys:
                    skipped_existing += 1
                    continue
                existing_keys.add(key)
                to_insert.append(
                    CGMReading(
                        patient_id=patient.id,
                        recorded_at=ensure_utc(rec["recorded_at"]),
                        glucose_mg_dl=rec["glucose_mg_dl"],
                        raw_glucose_value=rec.get("raw_glucose_value"),
                        raw_unit=rec.get("raw_unit", "mg/dL"),
                        source_device=rec.get("source_device", "unknown"),
                        data_source=rec.get("data_source", "csv"),
                        dataset_id=rec.get("dataset_id") or source_dataset,
                        source_provenance=rec.get("source_provenance"),
                        trend_direction=rec.get("trend_direction"),
                        trend_arrow=rec.get("trend_arrow"),
                        is_simulated=bool(rec.get("is_simulated", False)),
                        is_valid=bool(rec.get("is_valid", True)),
                        quality_flags=rec.get("quality_flags"),
                        ingestion_batch_id=batch_token,
                    )
                )

            if to_insert:
                db.add_all(to_insert)
                persisted += len(to_insert)

        db.commit()
        return persisted, skipped_existing

    @classmethod
    def ingest_uploaded_file(
        cls,
        db: Session,
        file_bytes: bytes,
        filename: str,
        default_patient_id: Optional[str] = None,
        source_device: str = "CSV-Upload",
        default_unit: str = "mg/dL",
        is_simulated: bool = False,
    ) -> CGMUploadResponse:
        """Parse an uploaded CSV/TSV/XLSX CGM file, preprocess per patient, and persist."""
        suffix = Path(filename).suffix.lower()
        buffer = io.BytesIO(file_bytes)
        if suffix in {".csv", ""}:
            df = pd.read_csv(buffer)
        elif suffix == ".tsv":
            df = pd.read_csv(buffer, sep="\t")
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(buffer)
        else:
            raise ValueError(
                f"Unsupported CGM upload format '{suffix}'. Supported formats: .csv, .tsv, .xlsx."
            )

        import hashlib

        file_sha = hashlib.sha256(file_bytes).hexdigest()
        dataset_id = f"{'simulated_csv' if is_simulated else 'public_csv'}:{file_sha[:12]}"

        batch_id = uuid.uuid4().hex[:16]
        preprocessor = CGMPreprocessor()
        preprocessed = preprocessor.preprocess_records(
            df,
            default_patient_id=default_patient_id,
            default_source_device=source_device,
            default_data_source="simulated" if is_simulated else "csv",
            default_unit=default_unit,
            is_simulated=is_simulated,
        )
        for rec in preprocessed.clean_records:
            rec["dataset_id"] = rec.get("dataset_id") or dataset_id
            rec["source_provenance"] = {
                "source_type": "synthetic_simulation" if is_simulated else "public_dataset",
                "dataset_id": dataset_id,
                "filename": filename,
                "sha256": file_sha,
                "is_synthetic": is_simulated,
            }

        persisted, skipped = cls.persist_preprocessed_readings(
            db=db,
            clean_records=preprocessed.clean_records,
            batch_id=batch_id,
            source_dataset=dataset_id,
        )

        return CGMUploadResponse(
            status="success",
            batch_id=batch_id,
            filename=filename,
            records_persisted=persisted,
            records_skipped_existing=skipped,
            preprocessing_report=preprocessed.report,
        )

    @staticmethod
    def _map_to_source_type(data_source: str, is_simulated: bool) -> SourceType:
        if is_simulated or data_source in {"simulated", "synthetic_simulation"}:
            return "synthetic_simulation"
        if data_source == "nightscout":
            return "nightscout"
        return "public_dataset"

    @classmethod
    def get_unified_readings(
        cls,
        db: Session,
        source_type: Optional[SourceType] = None,
        patient_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        limit: int = 200,
    ) -> UnifiedReadingsResponse:
        """Query CGM readings normalized into the UnifiedCGMRecord schema."""
        query = db.query(CGMReading, Patient.external_patient_id).join(
            Patient, CGMReading.patient_id == Patient.id
        )
        if patient_id:
            query = query.filter(Patient.external_patient_id == patient_id)
        if dataset_id:
            query = query.filter(CGMReading.dataset_id == dataset_id)
        if source_type == "synthetic_simulation":
            query = query.filter(CGMReading.is_simulated.is_(True))
        elif source_type == "nightscout":
            query = query.filter(
                CGMReading.is_simulated.is_(False),
                CGMReading.data_source == "nightscout",
            )
        elif source_type == "public_dataset":
            query = query.filter(
                CGMReading.is_simulated.is_(False),
                CGMReading.data_source.in_(["csv", "clinical_dataset", "public_dataset"]),
            )

        total = query.count()
        rows = query.order_by(CGMReading.recorded_at.desc()).limit(limit).all()
        unified = [
            UnifiedCGMRecord(
                patient_id=ext_pid,
                timestamp=ensure_utc(r.recorded_at),
                glucose_value=r.glucose_mg_dl,
                glucose_unit="mg/dL",
                source_type=cls._map_to_source_type(r.data_source, r.is_simulated),
                dataset_id=r.dataset_id or r.data_source,
                is_synthetic=bool(r.is_simulated),
                original_timestamp=ensure_utc(r.recorded_at).isoformat(),
                source_device=r.source_device,
                trend_direction=r.trend_direction,
                trend_arrow=r.trend_arrow,
                provenance=r.source_provenance,
            )
            for r, ext_pid in reversed(rows)
        ]
        return UnifiedReadingsResponse(
            total=total,
            source_type=source_type,
            dataset_id=dataset_id,
            patient_id=patient_id,
            readings=unified,
        )

    @classmethod
    def get_readings(
        cls,
        db: Session,
        patient_id: Optional[str] = None,
        data_source: Optional[str] = None,
        include_simulated: bool = True,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> CGMReadingsResponse:
        """Query CGM readings with optional patient, source, and time window filters."""
        query = db.query(CGMReading, Patient.external_patient_id).join(
            Patient, CGMReading.patient_id == Patient.id
        )

        if patient_id:
            query = query.filter(Patient.external_patient_id == patient_id)
        if data_source:
            query = query.filter(CGMReading.data_source == data_source)
        if not include_simulated:
            query = query.filter(CGMReading.is_simulated.is_(False))
        if start_time is not None:
            query = query.filter(CGMReading.recorded_at >= ensure_utc(start_time))
        if end_time is not None:
            query = query.filter(CGMReading.recorded_at <= ensure_utc(end_time))

        total = query.count()
        rows = (
            query.order_by(CGMReading.recorded_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        readings = [cls._to_read_schema(r, ext_pid) for r, ext_pid in rows]
        return CGMReadingsResponse(
            total=total,
            limit=limit,
            offset=offset,
            patient_id=patient_id,
            readings=readings,
        )

    @classmethod
    def get_latest_readings(
        cls,
        db: Session,
        patient_id: Optional[str] = None,
        limit: int = 10,
        include_simulated: bool = True,
    ) -> CGMLatestResponse:
        """Return latest CGM reading(s) for a patient or most recent per patient."""
        if patient_id:
            query = (
                db.query(CGMReading, Patient.external_patient_id)
                .join(Patient, CGMReading.patient_id == Patient.id)
                .filter(Patient.external_patient_id == patient_id)
            )
            if not include_simulated:
                query = query.filter(CGMReading.is_simulated.is_(False))
            rows = query.order_by(CGMReading.recorded_at.desc()).limit(limit).all()
            readings = [cls._to_read_schema(r, ext_pid) for r, ext_pid in rows]
            return CGMLatestResponse(
                patient_id=patient_id,
                count=len(readings),
                readings=readings,
            )

        # Latest reading per patient
        subq = db.query(
            CGMReading.patient_id.label("pid"),
            func.max(CGMReading.recorded_at).label("max_ts"),
        )
        if not include_simulated:
            subq = subq.filter(CGMReading.is_simulated.is_(False))
        subq = subq.group_by(CGMReading.patient_id).subquery()

        rows = (
            db.query(CGMReading, Patient.external_patient_id)
            .join(Patient, CGMReading.patient_id == Patient.id)
            .join(
                subq,
                (CGMReading.patient_id == subq.c.pid)
                & (CGMReading.recorded_at == subq.c.max_ts),
            )
            .order_by(CGMReading.recorded_at.desc())
            .limit(limit)
            .all()
        )
        readings = [cls._to_read_schema(r, ext_pid) for r, ext_pid in rows]
        return CGMLatestResponse(patient_id=None, count=len(readings), readings=readings)

    @classmethod
    def get_patient_history(
        cls,
        db: Session,
        patient_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        include_simulated: bool = True,
        limit: int = 2000,
    ) -> CGMHistoryResponse:
        """Return chronologically ordered history, gap intervals, and metrics for one patient."""
        patient = (
            db.query(Patient).filter(Patient.external_patient_id == patient_id).one_or_none()
        )
        if patient is None:
            raise PatientNotFoundError(f"Patient '{patient_id}' was not found.")

        query = db.query(CGMReading).filter(CGMReading.patient_id == patient.id)
        if not include_simulated:
            query = query.filter(CGMReading.is_simulated.is_(False))
        if start_time is not None:
            query = query.filter(CGMReading.recorded_at >= ensure_utc(start_time))
        if end_time is not None:
            query = query.filter(CGMReading.recorded_at <= ensure_utc(end_time))

        rows = query.order_by(CGMReading.recorded_at.asc()).limit(limit).all()
        readings = [cls._to_read_schema(r, patient.external_patient_id) for r in rows]

        settings = get_settings()
        timestamps = [r.recorded_at for r in readings]
        glucoses = [r.glucose_mg_dl for r in readings]

        gaps = CGMPreprocessor.detect_gaps_in_series(
            timestamps=timestamps,
            patient_id=patient.external_patient_id,
            expected_interval_minutes=settings.cgm_expected_interval_minutes,
            gap_threshold_minutes=settings.cgm_gap_threshold_minutes,
        )
        metrics = CGMPreprocessor.compute_glycemic_metrics(glucoses)

        return CGMHistoryResponse(
            patient_id=patient.external_patient_id,
            total_readings=len(readings),
            start_time=timestamps[0] if timestamps else None,
            end_time=timestamps[-1] if timestamps else None,
            missing_intervals=gaps,
            metrics=metrics,
            readings=readings,
        )

    @classmethod
    async def sync_cgm(
        cls,
        db: Session,
        request: CGMSyncRequest,
        nightscout_service: Optional[NightscoutService] = None,
    ) -> CGMSyncResponse:
        """Synchronize CGM readings from Nightscout REST API or generate demo simulated data."""
        batch_id = uuid.uuid4().hex[:16]
        ns_service = nightscout_service or NightscoutService()

        if request.mode == "simulated":
            raw_records = generate_simulated_cgm_records(
                patient_id=request.patient_id,
                count=request.count,
                start_time=request.start_time,
                profile=request.profile,
                source_device=request.source_device or f"Simulated-{request.profile}",
                seed=request.seed,
            )
            data_source = "simulated"
            is_simulated = True
            note = (
                "Generated synthetic CGM data for demonstration only. "
                "Simulated CGM readings are never treated as confirmed diabetes diagnoses."
            )
        else:
            ns_adapter = NightscoutAdapter(nightscout_service=ns_service)
            adapter_res = await ns_adapter.fetch_paginated(
                patient_id=request.patient_id,
                total_count=request.count,
                start_time=request.start_time,
                end_time=request.end_time,
            )
            raw_records = ns_adapter.to_unified_dict_list(adapter_res)
            data_source = "nightscout"
            is_simulated = False
            note = "Synchronized CGM entries from Nightscout REST API (paginated)."

        preprocessor = CGMPreprocessor()
        preprocessed = preprocessor.preprocess_records(
            raw_records,
            default_patient_id=request.patient_id,
            default_source_device=request.source_device or (
                "Simulated-CGM" if is_simulated else "Nightscout"
            ),
            default_data_source=data_source,
            is_simulated=is_simulated,
        )

        persisted, skipped = cls.persist_preprocessed_readings(
            db=db,
            clean_records=preprocessed.clean_records,
            batch_id=batch_id,
            source_dataset=data_source,
        )

        return CGMSyncResponse(
            status="success",
            mode=request.mode,
            patient_id=request.patient_id,
            batch_id=batch_id,
            is_simulated=is_simulated,
            note=note,
            records_fetched=len(raw_records),
            records_persisted=persisted,
            records_skipped_existing=skipped,
            preprocessing_report=preprocessed.report,
        )

    @classmethod
    async def get_status(
        cls,
        db: Session,
        nightscout_service: Optional[NightscoutService] = None,
        check_nightscout: bool = True,
    ) -> CGMStatusResponse:
        """Return database, ingestion counts, and Nightscout integration status."""
        db_ok = check_db_connection(db)
        total_patients = db.query(func.count(Patient.id)).scalar() or 0
        total_readings = db.query(func.count(CGMReading.id)).scalar() or 0
        simulated_readings = (
            db.query(func.count(CGMReading.id))
            .filter(CGMReading.is_simulated.is_(True))
            .scalar()
            or 0
        )
        real_readings = total_readings - simulated_readings
        latest_reading_at = db.query(func.max(CGMReading.recorded_at)).scalar()

        source_rows = (
            db.query(CGMReading.data_source, func.count(CGMReading.id))
            .group_by(CGMReading.data_source)
            .all()
        )
        sources_breakdown = {str(src): int(cnt) for src, cnt in source_rows}

        ns_service = nightscout_service or NightscoutService()
        ns_configured = ns_service.is_configured
        ns_reachable: Optional[bool] = None
        if not ns_configured:
            ns_msg = "Nightscout integration not configured (set NIGHTSCOUT_BASE_URL in .env)."
        elif check_nightscout:
            ns_reachable, ns_msg = await ns_service.check_status()
        else:
            ns_msg = "Nightscout configured (live ping skipped)."

        return CGMStatusResponse(
            service_status="operational" if db_ok else "degraded",
            database_connected=db_ok,
            total_patients=int(total_patients),
            total_cgm_readings=int(total_readings),
            real_cgm_readings=int(real_readings),
            simulated_cgm_readings=int(simulated_readings),
            latest_reading_at=ensure_utc(latest_reading_at) if latest_reading_at else None,
            nightscout_configured=ns_configured,
            nightscout_reachable=ns_reachable,
            nightscout_status_message=ns_msg,
            sources_breakdown=sources_breakdown,
        )
