from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect

from benchmark.config import get_sql_url, resolve_path
from benchmark.db.models import (
    expected_columns,
    expected_foreign_keys,
    expected_index_names,
    expected_table_names,
)
from benchmark.rag.chroma_client import create_persistent_client, list_collection_names
from benchmark.rag.init_chroma import expected_collection_names
from benchmark.tools.registry import load_and_validate_tool_specs


SCHEMA_FILES = [
    "tool_spec.schema.json",
    "benchmark_task_v3.schema.json",
    "evaluation_manifest_v3.schema.json",
    "evaluation_record_v3.schema.json",
    "run_log_v3.schema.json",
]


def _check_sql(config: dict[str, Any], base_dir: str | Path) -> list[str]:
    errors: list[str] = []
    sql_url = get_sql_url(config, base_dir)
    engine = create_engine(sql_url, future=True)
    inspector = inspect(engine)

    tables_present = set(inspector.get_table_names())
    required_tables = set(expected_table_names())

    for table_name in sorted(required_tables - tables_present):
        errors.append(f"Missing SQL table: {table_name}")

    required_columns = expected_columns()
    for table_name, columns in required_columns.items():
        if table_name not in tables_present:
            continue
        actual_columns = {column["name"] for column in inspector.get_columns(table_name)}
        for column_name in sorted(columns - actual_columns):
            errors.append(f"Missing column: {table_name}.{column_name}")

    required_fks = expected_foreign_keys()
    for table_name, fk_requirements in required_fks.items():
        if table_name not in tables_present:
            continue

        fk_rows = inspector.get_foreign_keys(table_name)
        for constrained_col, ref_table, ref_col in fk_requirements:
            matched = False
            for fk in fk_rows:
                constrained_cols = set(fk.get("constrained_columns") or [])
                referred_cols = set(fk.get("referred_columns") or [])
                referred_table = fk.get("referred_table")
                if constrained_col in constrained_cols and ref_col in referred_cols and referred_table == ref_table:
                    matched = True
                    break

            if not matched:
                errors.append(
                    f"Missing foreign key: {table_name}.{constrained_col} -> {ref_table}.{ref_col}"
                )

    required_indexes = expected_index_names()
    for table_name, index_names in required_indexes.items():
        if table_name not in tables_present:
            continue
        existing_index_names = {idx["name"] for idx in inspector.get_indexes(table_name)}
        for index_name in sorted(index_names):
            if index_name not in existing_index_names:
                errors.append(f"Missing index: {table_name}.{index_name}")

    engine.dispose()
    return errors


def _check_chroma(config: dict[str, Any], base_dir: str | Path) -> list[str]:
    errors: list[str] = []
    chroma_config = config.get("chroma", {})
    persist_dir = resolve_path(chroma_config.get("persist_dir", "data/chroma"), base_dir)

    if not persist_dir.exists():
        return [f"Missing Chroma persist directory: {persist_dir}"]

    try:
        client = create_persistent_client(persist_dir)
    except RuntimeError as exc:
        return [str(exc)]

    expected = set(expected_collection_names(chroma_config))
    actual = set(list_collection_names(client))
    for missing in sorted(expected - actual):
        errors.append(f"Missing Chroma collection: {missing}")

    return errors


def _check_schema_loads(schemas_dir: str | Path) -> list[str]:
    errors: list[str] = []
    base = Path(schemas_dir)

    for file_name in SCHEMA_FILES:
        path = base / file_name
        if not path.exists():
            errors.append(f"Missing schema file: {path}")
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                json.load(handle)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON schema {path}: {exc}")

    return errors


def run_integrity_checks(
    config: dict[str, Any],
    base_dir: str | Path,
    schemas_dir: str | Path,
    tool_specs_path: str | Path | None = None,
    tool_schema_path: str | Path | None = None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    errors.extend(_check_sql(config, base_dir))
    errors.extend(_check_chroma(config, base_dir))
    errors.extend(_check_schema_loads(schemas_dir))

    try:
        load_and_validate_tool_specs(tool_specs_path=tool_specs_path, tool_schema_path=tool_schema_path)
    except Exception as exc:
        errors.append(f"Tool spec validation failed: {exc}")

    return (len(errors) == 0, errors)
