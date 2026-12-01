"""FastAPI routers package."""

from app.routers.cgm import router as cgm_router
from app.routers.datasets import router as datasets_router
from app.routers.model import router as model_router
from app.routers.patients import router as patients_router
from app.routers.prediction import router as prediction_router
from app.routers.simulation import router as simulation_router
from app.routers.xai import router as xai_router

__all__ = [
    "cgm_router",
    "datasets_router",
    "model_router",
    "patients_router",
    "prediction_router",
    "simulation_router",
    "xai_router",
]
