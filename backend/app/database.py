"""SQLAlchemy database engine, session factory, and FastAPI dependency."""

import logging
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Declarative base class for all ORM models."""


def create_db_engine(database_url: str | None = None, echo: bool | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL or SQLite."""
    settings = get_settings()
    url = database_url or settings.database_url
    echo_flag = settings.db_echo if echo is None else echo

    if url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
        if ":memory:" in url:
            return create_engine(
                url,
                echo=echo_flag,
                connect_args=connect_args,
                poolclass=StaticPool,
            )
        return create_engine(url, echo=echo_flag, connect_args=connect_args)

    return create_engine(
        url,
        echo=echo_flag,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)


def init_db(target_engine: Engine | None = None) -> None:
    """Create all database tables defined on Base metadata."""
    # Ensure all models are imported before creating tables
    import app.models  # noqa: F401

    active_engine = target_engine or engine
    Base.metadata.create_all(bind=active_engine)
    logger.info("Database schema initialized successfully.")


def check_db_connection(db: Session) -> bool:
    """Verify live database connectivity using a lightweight query."""
    try:
        db.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database connectivity check failed: %s", exc)
        return False


def get_db() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session per FastAPI request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
