from __future__ import annotations

from sqlalchemy.engine import Engine

from .models import metadata


def run_migrations(engine: Engine) -> None:
    """Simple migration runner for bootstrap phase."""
    metadata.create_all(bind=engine)
