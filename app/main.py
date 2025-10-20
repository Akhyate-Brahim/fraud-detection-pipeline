import logging
from typing import Dict

import orjson
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.db.database import SessionLocal, engine, wait_for_db
from app.db.models import Base
from app.schemas import PredictionOut, TransactionIn, ULBTransactionIn
from app.services.model import model_service, ulb_model_service
from app.services.repository import save_prediction


logger = logging.getLogger(__name__)


def json_dumps(v, *, default):
    return orjson.dumps(v, default=default)


app = FastAPI(title="Fraud Detection API", default_response_class=JSONResponse)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.on_event("startup")
def on_startup():
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
    logger.info("Starting up API...")
    # Ensure DB is ready and create tables
    wait_for_db()
    Base.metadata.create_all(bind=engine)
    # Load model
    try:
        model_service.load()
        logger.info("Model loaded and ready.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to load model: %s", exc)
        raise
    # Load ULB model if present (optional)
    try:
        ulb_model_service.load()
        logger.info("ULB model loaded and ready.")
    except FileNotFoundError:
        logger.warning("ULB model artifact not found; /predict/ulb will return 503 until trained.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to load ULB model: %s", exc)


@app.get("/")
def root() -> Dict[str, str]:
    return {"status": "ok", "message": "Fraud Detection API"}


@app.get("/health")
def health(db: Session = Depends(get_db)) -> Dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    return {
        "status": "ok" if model_service.ready and db_ok else "degraded",
        "model": "ready" if model_service.ready else "not_ready",
        "ulb_model": "ready" if ulb_model_service.ready else "not_ready",
        "db": "up" if db_ok else "down",
    }


@app.post("/predict", response_model=PredictionOut)
def predict(payload: TransactionIn, db: Session = Depends(get_db)) -> PredictionOut:
    if not model_service.ready:
        raise HTTPException(status_code=503, detail="Model not loaded")

    tx_id = payload.ensure_transaction_id()
    data_dict = payload.model_dump()
    data_dict["transaction_id"] = str(tx_id)

    try:
        score = model_service.predict_proba({
            k: v for k, v in data_dict.items() if k != "transaction_id"
        })
        is_fraud = bool(score >= settings.threshold)
        save_prediction(
            db,
            transaction_id=tx_id,
            payload={k: v for k, v in data_dict.items() if k != "transaction_id"},
            score=score,
            is_fraud=is_fraud,
            model_version=settings.model_version,
        )
        return PredictionOut(
            transaction_id=tx_id,
            is_fraud=is_fraud,
            score=score,
            model_version=settings.model_version,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/predict/ulb", response_model=PredictionOut)
def predict_ulb(payload: ULBTransactionIn, db: Session = Depends(get_db)) -> PredictionOut:
    if not ulb_model_service.ready:
        raise HTTPException(status_code=503, detail="ULB model not loaded")

    tx_id = payload.ensure_transaction_id()
    data = payload.model_dump(by_alias=True)
    data["transaction_id"] = str(tx_id)

    try:
        # Predict with ULB model; threshold reuse from global settings
        score = ulb_model_service.predict_proba({k: v for k, v in data.items() if k != "transaction_id"})
        is_fraud = bool(score >= settings.threshold)
        save_prediction(
            db,
            transaction_id=tx_id,
            payload={k: v for k, v in data.items() if k != "transaction_id"},
            score=score,
            is_fraud=is_fraud,
            model_version=f"{settings.model_version}-ulb",
        )
        return PredictionOut(
            transaction_id=tx_id,
            is_fraud=is_fraud,
            score=score,
            model_version=f"{settings.model_version}-ulb",
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("ULB prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed")
