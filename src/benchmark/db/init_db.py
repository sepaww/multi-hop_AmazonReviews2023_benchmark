from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from benchmark.config import get_sql_url

from .migrate import run_migrations


def _configure_sqlite_foreign_keys(engine: Engine) -> None:
    if engine.url.get_backend_name() != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def initialize_database(config: dict[str, Any], base_dir: str | Path) -> Engine:
    sql_url = get_sql_url(config, base_dir)
    if sql_url.startswith("sqlite:///"):
        sqlite_path = Path(sql_url[len("sqlite:///") :])
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    echo = bool(config.get("sql", {}).get("echo", False))
    engine = create_engine(sql_url, echo=echo, future=True)
    _configure_sqlite_foreign_keys(engine)
    run_migrations(engine)
    return engine
