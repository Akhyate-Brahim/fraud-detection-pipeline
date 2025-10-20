import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

from app.config import settings


logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self._pipeline = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {self.model_path}")
        logger.info("Loading model pipeline from %s", self.model_path)
        self._pipeline = joblib.load(self.model_path)

    @property
    def ready(self) -> bool:
        return self._pipeline is not None

    def predict_proba(self, payload: Dict[str, Any]) -> float:
        if self._pipeline is None:
            raise RuntimeError("Model pipeline not loaded")
        df = pd.DataFrame([payload])
        # probability of class 1 (fraud)
        proba = float(self._pipeline.predict_proba(df)[0, 1])
        return proba


model_service = ModelService(settings.model_path)
ulb_model_service = ModelService(settings.ulb_model_path)
