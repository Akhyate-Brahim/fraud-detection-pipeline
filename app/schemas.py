from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class TransactionIn(BaseModel):
    # Optional transaction id; generated if omitted
    transaction_id: Optional[UUID] = Field(default=None)

    # Core features used by the model
    amount: float
    country: str
    merchant_category: str
    card_present: bool
    entry_mode: str
    hour: int
    day_of_week: int
    user_tenure_days: float
    num_prev_transactions_24h: int
    num_chargebacks: int
    device_trust_score: float

    def ensure_transaction_id(self) -> UUID:
        return self.transaction_id or uuid4()


class PredictionOut(BaseModel):
    transaction_id: UUID
    is_fraud: bool
    score: float
    model_version: str


class ULBTransactionIn(BaseModel):
    # Matches the ULB credit card dataset features (except label)
    transaction_id: Optional[UUID] = Field(default=None)
    time: float = Field(alias="Time")
    amount: float = Field(alias="Amount")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    def ensure_transaction_id(self) -> UUID:
        return self.transaction_id or uuid4()
