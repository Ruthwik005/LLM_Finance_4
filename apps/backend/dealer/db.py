from __future__ import annotations

import time

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import settings


class Base(DeclarativeBase):
    pass


def _make_engine(url: str):
    kw = {}
    if url.startswith("sqlite"):
        kw["connect_args"] = {"check_same_thread": False, "timeout": 15}
    import os
    # Every in-flight request, the engine task and WS ticker draw from this pool. The defaults (5+10) were exhausted under
    # ~15 concurrent traders and starved the engine, so size it generously (SQLite connections are cheap).
    kw["pool_size"] = int(os.environ.get("DB_POOL_SIZE", "30"))
    kw["max_overflow"] = int(os.environ.get("DB_MAX_OVERFLOW", "60"))
    kw["pool_timeout"] = float(os.environ.get("DB_POOL_TIMEOUT", "20"))
    eng = create_engine(url, pool_pre_ping=True, **kw)
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _pragmas(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=15000")
            cur.close()
    return eng


engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, autoflush=True)


def now_ms() -> int:
    return int(time.time() * 1000)


def init_db() -> None:
    from . import models  # noqa: F401
    Base.metadata.create_all(engine)
