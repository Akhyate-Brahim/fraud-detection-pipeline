import logging
import time
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)


engine = create_engine(settings.database_url, echo=settings.sqlalchemy_echo, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def wait_for_db(max_retries: int | None = None, backoff_sec: float | None = None) -> None:
    retries = max_retries if max_retries is not None else settings.db_connect_retries
    backoff = backoff_sec if backoff_sec is not None else settings.db_connect_backoff_sec
    for attempt in range(1, retries + 1):
        try:
            with engine.connect() as conn:
                conn.exec_driver_sql("SELECT 1")
            logger.info("Database connection established.")
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("DB connection failed (attempt %s/%s): %s", attempt, retries, exc)
            time.sleep(backoff)
    raise RuntimeError("Could not connect to the database after retries")


@contextmanager
def session_scope():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
