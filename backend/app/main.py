"""FastAPI application entrypoint for the T2D CGM Explainable ML Framework."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import check_db_connection, get_db, init_db
from app.routers import (
    cgm_router,
    datasets_router,
    model_router,
    patients_router,
    prediction_router,
    simulation_router,
    xai_router,
)
from app.schemas.common import ErrorResponse, HealthResponse
from app.services.simulation_service import simulation_manager
from app.utils.logging_config import configure_logging

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema on startup."""
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.environment)
    try:
        init_db()
    except Exception as exc:
        logger.error("Failed to initialize database during startup: %s", exc)
    yield
    await simulation_manager.stop()
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Backend infrastructure and CGM data pipeline for the Explainable Machine Learning "
        "Framework for Early Prediction of Type-2 Diabetes Using Continuous Glucose Monitoring."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return standardized JSON error payload for HTTPExceptions."""
    payload = ErrorResponse(
        error="HTTPException",
        detail=exc.detail,
        status_code=exc.status_code,
        timestamp=datetime.now(timezone.utc),
        path=str(request.url.path),
    )
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump(mode="json"))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return structured validation errors for malformed requests."""
    payload = ErrorResponse(
        error="RequestValidationError",
        detail=exc.errors(),
        status_code=422,
        timestamp=datetime.now(timezone.utc),
        path=str(request.url.path),
    )
    return JSONResponse(
        status_code=422,
        content=payload.model_dump(mode="json"),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all error handler preventing raw tracebacks from leaking in responses."""
    logger.exception("Unhandled server exception at %s: %s", request.url.path, exc)
    payload = ErrorResponse(
        error="InternalServerError",
        detail="An unexpected internal error occurred.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        timestamp=datetime.now(timezone.utc),
        path=str(request.url.path),
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=payload.model_dump(mode="json"),
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health check",
    description="Verify FastAPI service liveness and database connectivity.",
)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Return application and database health status."""
    db_ok = check_db_connection(db)
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        database_connected=db_ok,
        timestamp=datetime.now(timezone.utc),
    )


app.include_router(cgm_router)
app.include_router(datasets_router)
app.include_router(patients_router)
app.include_router(prediction_router)
app.include_router(model_router)
app.include_router(xai_router)
app.include_router(simulation_router)

Path("artifacts").mkdir(parents=True, exist_ok=True)
app.mount("/artifacts", StaticFiles(directory="artifacts"), name="artifacts")
