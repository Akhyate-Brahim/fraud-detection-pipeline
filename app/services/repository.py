from uuid import UUID
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.db.models import PredictionRecord


def save_prediction(
    db: Session,
    *,
    transaction_id: UUID,
    payload: Dict[str, Any],
    score: float,
    is_fraud: bool,
    model_version: str,
) -> PredictionRecord:
    record = PredictionRecord(
        transaction_id=transaction_id,
        payload=payload,
        score=score,
        is_fraud=is_fraud,
        model_version=model_version,
    )
    db.add(record)
    db.flush()  # to get PK if needed
    return record

