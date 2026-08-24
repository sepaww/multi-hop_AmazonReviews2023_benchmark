from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sqlalchemy import inspect, text

from benchmark.config import load_config, resolve_path
from benchmark.db.init_db import initialize_database
from benchmark.rag.chroma_client import create_persistent_client
from benchmark.tasks.ood_extension_pipeline import (
    build_ood_extension_templates,
    generate_ood_extension_instances,
)
from benchmark_paper.paths import RELEASE_ROOT


ROOT = RELEASE_ROOT
DEFAULT_REPORT = ROOT / "artifacts" / "analysis" / "ood_extension_verification.json"
IN_DOMAIN_TASK_FILES = [
    ROOT / "data" / "tasks" / "in_domain" / "sql_chains_v3.jsonl",
    ROOT / "data" / "tasks" / "in_domain" / "product_description_search_v3.jsonl",
    ROOT / "data" / "tasks" / "in_domain" / "review_search_v3.jsonl",
    ROOT / "data" / "tasks" / "in_domain" / "review_sql_hybrid_v3.jsonl",
    ROOT / "data" / "tasks" / "in_domain" / "product_description_sql_hybrid_v3.jsonl",
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _normalize_source(name: str) -> str:
    replacements = {
        "reviews_electronics": "reviews_{category}",
        "reviews_home_kitchen": "reviews_{category}",
        "reviews_office_products": "reviews_{category}",
        "offers_electronics": "offers_{category}",
        "offers_home_kitchen": "offers_{category}",
        "offers_office_products": "offers_{category}",
        "catalog_electronics": "catalog_{category}",
        "catalog_home_kitchen": "catalog_{category}",
        "catalog_office_products": "catalog_{category}",
        "amz_bench_long_reviews": "chroma_long_reviews",
        "amz_bench_product_descriptions": "chroma_product_descriptions",
        "amz_bench_policy_docs": "chroma_policy_docs",
    }
    return replacements.get(str(name), str(name))


def _path(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(_normalize_source(str(source)) for source in row.get("tables_used", []) if str(source).strip())


def _validate_rows(
    *,
    rows: list[dict[str, Any]],
    engine: Any,
    chroma_client: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inspector = inspect(engine)
    table_columns = {
        table: {str(column["name"]) for column in inspector.get_columns(table)}
        for table in inspector.get_table_names()
    }
    binding_errors: list[dict[str, Any]] = []
    backing_data_errors: list[dict[str, Any]] = []

    with engine.connect() as conn:
        for row in rows:
            available = dict(row.get("start_inputs") or {})
            for step in row.get("logic_chain") or []:
                table = str(step.get("table") or "")
                inputs = dict(step.get("inputs") or {})
                outputs = dict(step.get("outputs") or {})
                for key, value in inputs.items():
                    if key not in available or available[key] != value:
                        binding_errors.append(
                            {
                                "instance_id": row.get("instance_id"),
                                "step_id": step.get("step_id"),
                                "field": key,
                                "available": available.get(key),
                                "required": value,
                            }
                        )

                if table.startswith("amz_bench_"):
                    collection = chroma_client.get_collection(name=table)
                    doc_id = outputs.get("doc_id")
                    payload = collection.get(ids=[doc_id], include=["metadatas"]) if doc_id else {"ids": []}
                    if not payload.get("ids"):
                        backing_data_errors.append(
                            {
                                "instance_id": row.get("instance_id"),
                                "step_id": step.get("step_id"),
                                "source": table,
                                "error": "missing Chroma document",
                            }
                        )
                    else:
                        metadata = (payload.get("metadatas") or [{}])[0] or {}
                        for key in ("product_id", "category_code"):
                            if key in outputs and metadata.get(key) != outputs[key]:
                                backing_data_errors.append(
                                    {
                                        "instance_id": row.get("instance_id"),
                                        "step_id": step.get("step_id"),
                                        "source": table,
                                        "error": f"{key} metadata mismatch",
                                    }
                                )
                elif table in table_columns:
                    columns = table_columns[table]
                    comparable = {key: value for key, value in {**inputs, **outputs}.items() if key in columns}
                    if table == "product_aliases" and "product_id" in outputs:
                        comparable["entity_id"] = outputs["product_id"]
                        comparable.pop("product_id", None)
                    if comparable:
                        clauses: list[str] = []
                        params: dict[str, Any] = {}
                        for index, (key, value) in enumerate(comparable.items()):
                            if value is None:
                                clauses.append(f"{key} IS NULL")
                            else:
                                clauses.append(f"{key} = :value_{index}")
                                params[f"value_{index}"] = value
                        query = f"SELECT 1 FROM {table} WHERE {' AND '.join(clauses)} LIMIT 1"
                        if conn.execute(text(query), params).first() is None:
                            backing_data_errors.append(
                                {
                                    "instance_id": row.get("instance_id"),
                                    "step_id": step.get("step_id"),
                                    "source": table,
                                    "error": "SQL row not found",
                                    "filters": comparable,
                                }
                            )
                available.update(outputs)

    return binding_errors, backing_data_errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate and verify the raw OOD-extension dataset.")
    parser.add_argument("--target-instances", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts-per-template", type=int, default=1200)
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT))
    args = parser.parse_args()

    config = load_config(base_dir=ROOT)
    engine = initialize_database(config=config, base_dir=ROOT)
    chroma_cfg = config.get("chroma", {})
    chroma_client = create_persistent_client(resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), ROOT))
    templates = build_ood_extension_templates(collection_prefix=str(chroma_cfg.get("collection_prefix", "")))
    rows, generation_summary = generate_ood_extension_instances(
        engine=engine,
        chroma_client=chroma_client,
        templates=templates,
        category_codes=None,
        instances_per_template=10,
        target_instances=int(args.target_instances),
        seed=int(args.seed),
        max_attempts_per_template=int(args.max_attempts_per_template),
    )

    in_domain_rows: list[dict[str, Any]] = []
    for path in IN_DOMAIN_TASK_FILES:
        in_domain_rows.extend(_read_jsonl(path))
    in_domain_by_template: dict[str, dict[str, Any]] = {}
    for row in in_domain_rows:
        in_domain_by_template.setdefault(str(row.get("template_id") or ""), row)
    in_domain_paths = {_path(row) for row in in_domain_by_template.values()}
    in_domain_tool_sets = {frozenset(path) for path in in_domain_paths}

    extension_by_template: dict[str, dict[str, Any]] = {}
    for row in rows:
        extension_by_template.setdefault(str(row.get("template_id") or ""), row)
    extension_paths = {template_id: _path(row) for template_id, row in extension_by_template.items()}
    exact_path_overlap = {
        template_id: list(path)
        for template_id, path in extension_paths.items()
        if path in in_domain_paths
    }
    unordered_tool_set_overlap = {
        template_id: sorted(path)
        for template_id, path in extension_paths.items()
        if frozenset(path) in in_domain_tool_sets
    }
    binding_errors, backing_data_errors = _validate_rows(rows=rows, engine=engine, chroma_client=chroma_client)
    instance_ids = [str(row.get("instance_id") or "") for row in rows]
    start_signatures = {
        json.dumps([row.get("template_id"), row.get("start_inputs")], sort_keys=True, ensure_ascii=False)
        for row in rows
    }

    checks = {
        "target_instance_count": len(rows) == int(args.target_instances),
        "unique_instance_ids": len(set(instance_ids)) == len(instance_ids),
        "unique_template_start_inputs": len(start_signatures) == len(rows),
        "no_exact_path_overlap_with_in_domain": not exact_path_overlap,
        "no_unordered_tool_set_overlap_with_in_domain": not unordered_tool_set_overlap,
        "all_step_bindings_resolve": not binding_errors,
        "all_backing_data_exists": not backing_data_errors,
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "target_instances": int(args.target_instances),
        "generated_instances": len(rows),
        "counts_by_template": dict(sorted(Counter(str(row.get("template_id") or "") for row in rows).items())),
        "in_domain_template_count": len(in_domain_by_template),
        "in_domain_unique_path_count": len(in_domain_paths),
        "in_domain_unique_tool_set_count": len(in_domain_tool_sets),
        "extension_paths": {template_id: list(path) for template_id, path in sorted(extension_paths.items())},
        "exact_path_overlap": exact_path_overlap,
        "unordered_tool_set_overlap": unordered_tool_set_overlap,
        "binding_errors": binding_errors,
        "backing_data_errors": backing_data_errors,
        "generation_summary": generation_summary,
    }
    report_path = Path(args.report_out).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Verification report: {report_path}")
    print(f"Passed: {report['passed']}")
    print(f"Generated instances: {len(rows)}")
    print(f"Counts by template: {report['counts_by_template']}")
    for name, passed in checks.items():
        print(f"{name}: {passed}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
