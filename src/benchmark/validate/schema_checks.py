from __future__ import annotations

import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


FINAL_V3_TASK_NAMES = {
    "review_sql_hybrid_v3.jsonl",
    "product_description_search_v3.jsonl",
    "product_description_sql_hybrid_v3.jsonl",
    "review_search_v3.jsonl",
    "sql_chains_v3.jsonl",
    "ood200_v3.jsonl",
}


def load_json_schema(schema_path: Any) -> dict:
    path = Path(schema_path) if isinstance(schema_path, (str, Path)) else schema_path
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_schema_root(schemas_root: str | Path | None = None) -> Any:
    """Resolve release-local schemas, falling back to installed package data."""

    if schemas_root is not None:
        candidate = Path(schemas_root)
        if candidate.is_dir():
            return candidate
    return files("benchmark.schemas")


def validate_jsonl_file(jsonl_path: str | Path, schema: dict) -> list[str]:
    path = Path(jsonl_path)
    validator = Draft202012Validator(schema)
    errors: list[str] = []

    if not path.exists():
        errors.append(f"Missing JSONL file: {path}")
        return errors

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON ({exc.msg})")
                continue

            for validation_error in validator.iter_errors(payload):
                pointer = "/".join(str(part) for part in validation_error.path)
                pointer_display = pointer if pointer else "<root>"
                errors.append(
                    f"{path}:{line_number}: schema error at {pointer_display}: {validation_error.message}"
                )

    return errors


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl_record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip() and not line.lstrip().startswith("#"))


def validate_manifest_integrity(data_root: str | Path) -> list[str]:
    """Verify frozen file hashes, counts, split uniqueness, and log provenance."""

    data_root_path = Path(data_root).resolve()
    release_root = data_root_path.parent
    manifest_path = data_root_path / "evaluation" / "manifest_v3.json"
    if not manifest_path.is_file():
        return [f"Missing evaluation manifest: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in [*manifest.get("split_files", []), *manifest.get("task_files", [])]:
        if not isinstance(entry, dict):
            continue
        relative = Path(str(entry.get("path") or ""))
        candidate = (release_root / relative).resolve()
        try:
            candidate.relative_to(release_root)
        except ValueError:
            errors.append(f"Manifest path escapes release root: {relative}")
            continue
        if not candidate.is_file():
            errors.append(f"Manifest file is missing: {candidate}")
            continue
        actual_hash = _sha256_file(candidate)
        if actual_hash != str(entry.get("sha256") or "").lower():
            errors.append(f"SHA-256 mismatch: {relative}")
        if candidate.suffix == ".jsonl":
            actual_count = _jsonl_record_count(candidate)
            if actual_count != int(entry.get("records", -1)):
                errors.append(f"Record-count mismatch: {relative} ({actual_count})")

    seen_ids: set[str] = set()
    split_counts: dict[str, int] = {}
    for entry in manifest.get("split_files", []):
        if not isinstance(entry, dict):
            continue
        split_path = (release_root / str(entry.get("path") or "")).resolve()
        if not split_path.is_file():
            continue
        with split_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                instance_id = str(row.get("instance_id") or "")
                split = str(row.get("split") or "")
                if not instance_id or instance_id in seen_ids:
                    errors.append(f"Missing or duplicate evaluation instance_id at {split_path}:{line_number}")
                seen_ids.add(instance_id)
                split_counts[split] = split_counts.get(split, 0) + 1

                source_log = row.get("source_log")
                source_hash = row.get("source_log_sha256")
                if source_log is None:
                    if source_hash is not None:
                        errors.append(f"Log hash without source log at {split_path}:{line_number}")
                    continue
                log_path = (release_root / str(source_log)).resolve()
                try:
                    log_path.relative_to(release_root / "logs")
                except ValueError:
                    errors.append(f"Evaluation log path escapes logs/: {source_log}")
                    continue
                if not log_path.is_file():
                    errors.append(f"Evaluation source log is missing: {source_log}")
                elif _sha256_file(log_path) != str(source_hash or "").lower():
                    errors.append(f"Evaluation source-log SHA-256 mismatch: {source_log}")

    expected_counts = {str(key): int(value) for key, value in manifest.get("split_counts", {}).items()}
    if split_counts != expected_counts:
        errors.append(f"Split counts differ from manifest: expected {expected_counts}, found {split_counts}")
    return errors


def validate_artifact_jsonl_files(data_root: str | Path, schemas_root: str | Path) -> list[str]:
    data_root_path = Path(data_root)
    schemas_root_path = resolve_schema_root(schemas_root)

    v3_task_schema = load_json_schema(schemas_root_path / "benchmark_task_v3.schema.json")
    errors: list[str] = []
    tasks_dir = data_root_path / "tasks"

    for task_file in sorted(tasks_dir.rglob("*.jsonl")):
        if task_file.name not in FINAL_V3_TASK_NAMES:
            errors.append(f"Unexpected non-v3 task artifact: {task_file}")
            continue
        errors.extend(validate_jsonl_file(task_file, v3_task_schema))

    evaluation_schema = load_json_schema(schemas_root_path / "evaluation_record_v3.schema.json")
    evaluation_dir = data_root_path / "evaluation"
    for evaluation_file in sorted(evaluation_dir.glob("*_v3.jsonl")):
        errors.extend(validate_jsonl_file(evaluation_file, evaluation_schema))

    manifest_path = evaluation_dir / "manifest_v3.json"
    manifest_schema = load_json_schema(schemas_root_path / "evaluation_manifest_v3.schema.json")
    if not manifest_path.is_file():
        errors.append(f"Missing evaluation manifest: {manifest_path}")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for validation_error in Draft202012Validator(manifest_schema).iter_errors(manifest):
            pointer = "/".join(str(part) for part in validation_error.path) or "<root>"
            errors.append(f"{manifest_path}: schema error at {pointer}: {validation_error.message}")

    run_schema = load_json_schema(schemas_root_path / "run_log_v3.schema.json")
    logs_root = data_root_path.parent / "logs"
    for run_file in sorted(logs_root.rglob("*.json")):
        try:
            payload = json.loads(run_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{run_file}: invalid JSON ({exc.msg})")
            continue
        for validation_error in Draft202012Validator(run_schema).iter_errors(payload):
            pointer = "/".join(str(part) for part in validation_error.path) or "<root>"
            errors.append(f"{run_file}: schema error at {pointer}: {validation_error.message}")

    errors.extend(validate_manifest_integrity(data_root_path))

    return errors
