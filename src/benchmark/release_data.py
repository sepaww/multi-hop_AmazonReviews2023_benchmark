"""Portable accessors for the normalized final-v3 evaluation interface."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


EXPECTED_SPLIT_COUNTS = {"train": 334, "test": 130}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError(f"{source}:{line_number}: expected a JSON object")
            rows.append(payload)
    return rows


def load_task_index(
    tasks_root: str | Path,
    *,
    source_names: Iterable[str] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index categorized task rows by release-relative source and instance ID."""

    root = Path(tasks_root)
    names = sorted(
        set(
            source_names
            or (
                f"data/tasks/{path.relative_to(root).as_posix()}"
                for path in root.rglob("*_v3.jsonl")
            )
        )
    )
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for source_name in names:
        normalized = str(source_name).replace("\\", "/")
        prefix = "data/tasks/"
        if not normalized.startswith(prefix) or ".." in Path(normalized).parts:
            raise ValueError(f"Task source must be release-relative: {source_name!r}")
        source = root / normalized.removeprefix(prefix)
        if not source.is_file():
            raise FileNotFoundError(f"Task file listed by split manifest is missing: {source}")
        for row in read_jsonl(source):
            instance_id = str(row.get("instance_id") or "").strip()
            if not instance_id:
                raise ValueError(f"Task row in {source} has no instance_id")
            key = (normalized, instance_id)
            if key in index:
                raise ValueError(f"Duplicate task key: {normalized}:{instance_id}")
            index[key] = row
    return index


def load_fixed_split_records(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Read train/test rows named by ``data/evaluation/manifest_v3.json``."""

    manifest_source = Path(manifest_path)
    manifest = json.loads(manifest_source.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("layout_version") != 2:
        raise ValueError(f"Unsupported evaluation manifest: {manifest_source}")
    release_root = manifest_source.resolve().parents[2]
    records: list[dict[str, Any]] = []
    for item in manifest.get("split_files", []):
        if not isinstance(item, dict):
            continue
        path_value = str(item.get("path") or "")
        if path_value not in {"data/evaluation/train_v3.jsonl", "data/evaluation/test_v3.jsonl"}:
            continue
        records.extend(read_jsonl(release_root / path_value))
    seen: set[tuple[str, str]] = set()
    counts = {"train": 0, "test": 0}
    for record in records:
        split = str(record.get("split") or "")
        source_name = str(record.get("source_task") or "").replace("\\", "/")
        instance_id = str(record.get("instance_id") or "")
        if split not in counts:
            raise ValueError(f"Unsupported split label in manifest: {split!r}")
        if not source_name.startswith("data/tasks/in_domain/") or not source_name.endswith("_v3.jsonl"):
            raise ValueError(f"Non-portable source_task in split manifest: {source_name!r}")
        key = (source_name, instance_id)
        if not instance_id or key in seen:
            raise ValueError(f"Missing or duplicate split key: {key!r}")
        seen.add(key)
        counts[split] += 1
    if counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Expected split counts {EXPECTED_SPLIT_COUNTS}, found {counts}")
    return records


def load_fixed_split_task_rows(
    *,
    manifest_path: str | Path,
    tasks_root: str | Path,
    split: str | None = None,
    split_labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Join the frozen split to canonical task rows without opening raw runs."""

    records = load_fixed_split_records(manifest_path)
    if split is not None and split not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unsupported split: {split!r}")
    source_names = {str(record["source_task"]) for record in records}
    task_index = load_task_index(tasks_root, source_names=source_names)
    labels = split_labels or {"train": "train", "test": "test"}

    selected: list[dict[str, Any]] = []
    for record in records:
        record_split = str(record["split"])
        if split is not None and record_split != split:
            continue
        key = (str(record["source_task"]), str(record["instance_id"]))
        task = task_index.get(key)
        if task is None:
            raise KeyError(f"Split manifest references missing task row: {key!r}")
        selected.append(
            {
                **task,
                "source_file": key[0],
                "split_label": labels.get(record_split, record_split),
            }
        )
    return selected


def release_relative(path: str | Path, release_root: str | Path) -> str:
    """Render provenance as a portable POSIX path when it is in the release."""

    candidate = Path(path).resolve()
    root = Path(release_root).resolve()
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        return candidate.as_posix()
