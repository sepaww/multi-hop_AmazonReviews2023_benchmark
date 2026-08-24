from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


RELEASE_ROOT_ENV = "AMAZON_BENCHMARK_ROOT"


def repo_root() -> Path:
    """Return the release root without depending on a developer checkout path.

    ``AMAZON_BENCHMARK_ROOT`` is useful for an installed wheel whose data bundle is
    kept elsewhere.  In an editable/source checkout the package location still
    provides a deterministic fallback.
    """

    configured = os.environ.get(RELEASE_ROOT_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def packaged_config_path() -> Path:
    """Return the default configuration bundled in the installed package."""

    return Path(str(files("benchmark.resources").joinpath("default.yaml")))


def default_config_path(base_dir: Path | None = None) -> Path:
    root = base_dir.resolve() if base_dir else repo_root()
    release_config = root / "config" / "default.yaml"
    if release_config.is_file():
        return release_config
    return packaged_config_path()


def load_config(config_path: str | Path | None = None, base_dir: Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else default_config_path(base_dir=base_dir)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(raw_path: str | Path, base_dir: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (Path(base_dir) / path).resolve()


def resolve_sql_url(sql_url: str, base_dir: str | Path) -> str:
    sqlite_prefix = "sqlite:///"
    if sql_url.startswith(sqlite_prefix):
        suffix = sql_url[len(sqlite_prefix) :]
        suffix_path = Path(suffix)
        if not suffix_path.is_absolute():
            resolved = (Path(base_dir) / suffix_path).resolve().as_posix()
            return f"{sqlite_prefix}{resolved}"
    return sql_url


def get_sql_url(config: dict[str, Any], base_dir: str | Path) -> str:
    sql_config = config.get("sql", {})
    sql_url = sql_config.get("url")
    if not sql_url:
        raise KeyError("Missing required config key: sql.url")
    return resolve_sql_url(str(sql_url), base_dir)
