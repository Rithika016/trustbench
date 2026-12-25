"""Database engine and session factory with read-only investigation support."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from trustbench.db.models import Base


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine for SQLite or PostgreSQL."""
    if database_url.startswith("sqlite:///") and ":memory:" not in database_url:
        db_path = Path(database_url.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False}
    elif database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    else:
        connect_args = {}

    engine = create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)
    return engine


def init_db(engine: Engine) -> None:
    """Create schema tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build standard read/write session factory for API persistence."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def make_readonly_session(engine: Engine) -> Session:
    """Open a read-only database session for investigation tools."""
    session = Session(bind=engine, autoflush=False, autocommit=False)
    dialect = engine.dialect.name
    if dialect == "sqlite":
        session.execute(text("PRAGMA query_only = ON"))
    elif dialect == "postgresql":
        session.execute(text("SET TRANSACTION READ ONLY"))
    return session


def attach_readonly_guard(engine: Engine) -> None:
    """Prevent accidental ORM flushes on read-only tool sessions."""
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
        if engine.dialect.name == "sqlite":
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
