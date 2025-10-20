import os
from typing import Optional


class Settings:
    # Server
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "info")

    # Model
    model_path: str = os.getenv("MODEL_PATH", "/app/model/artifacts/model.joblib")
    model_version: str = os.getenv("MODEL_VERSION", "v1")
    threshold: float = float(os.getenv("THRESHOLD", "0.5"))
    # ULB dataset model (creditcard.csv)
    ulb_model_path: str = os.getenv("ULB_MODEL_PATH", "/app/model/artifacts/ulb_model.joblib")

    # Database
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://app:app@db:5432/fraud",
    )
    sqlalchemy_echo: bool = os.getenv("SQLALCHEMY_ECHO", "false").lower() == "true"
    db_connect_retries: int = int(os.getenv("DB_CONNECT_RETRIES", "15"))
    db_connect_backoff_sec: float = float(os.getenv("DB_CONNECT_BACKOFF_SEC", "2"))


settings = Settings()
