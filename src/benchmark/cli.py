from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.config import load_config, resolve_path
from benchmark.db.init_db import initialize_database
from benchmark.db.models import CATEGORY_CODES, category_code_for_name
from benchmark.db.populate import populate_from_amazon_reviews
from benchmark.db.product_aliases import backfill_product_alias_variants
from benchmark.db.user_handles import backfill_user_handles
from benchmark.rag.chroma_client import create_persistent_client
from benchmark.rag.embeddings import create_embedder
from benchmark.rag.init_chroma import initialize_chroma
from benchmark.rag.populate_chroma import populate_chroma_from_amazon_reviews
from benchmark.tasks.chain_pipeline import (
    ALIAS_TEMPLATE_IDS,
    build_chain_templates,
    generate_chain_instances,
    regenerate_alias_template_instances,
    write_chain_instances,
    write_template_catalog,
)
from benchmark.tasks.ood_extension_pipeline import (
    build_ood_extension_templates,
    generate_ood_extension_instances,
    write_ood_extension_instances,
    write_ood_extension_template_catalog,
)
from benchmark.tasks.chroma_chain_pipeline import (
    build_chroma_chain_templates,
    generate_chroma_chain_instances,
    write_chroma_chain_instances,
    write_chroma_template_catalog,
)
from benchmark.tasks.question_generation import (
    DEFAULT_VARIANT_TEMPERATURE,
    OllamaQuestionGenerator,
    generate_chroma_questions_for_instances,
    generate_mixed_questions_for_instances,
    generate_questions_for_instances,
    generate_question_variants_for_instances,
    regenerate_flagged_questions_for_instances,
    read_jsonl,
    write_jsonl,
)
from benchmark.tasks.question_embedding_viz import (
    DEFAULT_OLLAMA_MODEL,
    generate_question_embedding_visualizations,
    write_json as write_json_payload,
)
from benchmark.tasks.unseen_chain_pipeline import (
    build_test_chain_templates,
)
from benchmark.tools.registry import (
    format_tool_listing,
    load_and_validate_tool_specs,
    load_confusion_groups,
    write_tool_descriptions_markdown,
)
from benchmark.tools.spec_builder import build_tool_specs_bundle, write_tool_specs_bundle
from benchmark.validate.integrity import run_integrity_checks
from benchmark.validate.schema_checks import validate_artifact_jsonl_files

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_data_layout(base_dir: Path) -> None:
    data_dir = base_dir / "data"
    tasks_dir = data_dir / "tasks"

    data_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    (data_dir / ".gitkeep").touch(exist_ok=True)
    (tasks_dir / ".gitkeep").touch(exist_ok=True)


def _resolve_base_dir(base_dir_raw: str | None) -> Path:
    return Path(base_dir_raw or ".").resolve()


def _resolve_config(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    base_dir = _resolve_base_dir(args.base_dir)
    config_path = Path(args.config).expanduser().resolve() if args.config else None
    config = load_config(config_path=config_path, base_dir=base_dir)
    return config, base_dir


def cmd_init(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    initialize_database(config=config, base_dir=base_dir)
    initialize_chroma(config=config, base_dir=base_dir)

    descriptors = load_and_validate_tool_specs()
    confusion_groups = load_confusion_groups()

    output_path = base_dir / "data" / "tool_descriptions.md"
    write_tool_descriptions_markdown(output_path, descriptors=descriptors, confusion_groups=confusion_groups)

    print(f"Initialized SQL database and Chroma collections under: {base_dir}")
    print(f"Wrote tool descriptions: {output_path}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ok, errors = run_integrity_checks(
        config=config,
        base_dir=base_dir,
        schemas_dir=base_dir / "schemas",
    )
    if ok:
        print("Integrity check passed.")
        return 0

    print("Integrity check failed:")
    for error in errors:
        print(f"- {error}")
    return 1


def cmd_print_tools(_args: argparse.Namespace) -> int:
    descriptors = load_and_validate_tool_specs()
    confusion_groups = load_confusion_groups()
    print(format_tool_listing(descriptors, confusion_groups))
    return 0


def cmd_validate_artifacts(args: argparse.Namespace) -> int:
    _config, base_dir = _resolve_config(args)
    errors = validate_artifact_jsonl_files(data_root=base_dir / "data", schemas_root=base_dir / "schemas")
    if not errors:
        print("Artifact schema validation passed.")
        return 0

    print("Artifact schema validation failed:")
    for error in errors:
        print(f"- {error}")
    return 1


def _resolve_category_codes(values: list[str] | None) -> list[str]:
    if not values:
        return list(CATEGORY_CODES)

    resolved: list[str] = []
    for raw in values:
        candidate = raw.strip()
        if not candidate:
            continue

        code = candidate
        if code not in CATEGORY_CODES:
            code = category_code_for_name(candidate)

        if code not in resolved:
            resolved.append(code)

    if not resolved:
        raise ValueError("No categories were provided.")

    return resolved


def cmd_populate(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)

    try:
        category_codes = _resolve_category_codes(args.categories)
    except (KeyError, ValueError) as exc:
        print(f"Invalid category selection: {exc}")
        return 2

    stats = populate_from_amazon_reviews(
        engine=engine,
        reviews_per_category=int(args.reviews_per_category),
        insert_batch_size=int(args.insert_batch_size),
        category_codes=category_codes,
        timeout_seconds=int(args.timeout_seconds),
    )

    print("Population complete.")
    for code in category_codes:
        row = stats[code]
        print(
            f"- {code}: reviews={row['reviews_downloaded']}/{row['reviews_requested']}, "
            f"products={row['products_seen']}, users={row['users_seen']}, "
            f"sellers={row['sellers_seen']}, offers={row['offers_built']}, "
            f"inserted_reviews={row['inserted_reviews']}"
        )
    return 0


def cmd_populate_chroma(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    initialize_chroma(config=config, base_dir=base_dir)

    try:
        category_codes = _resolve_category_codes(args.categories)
    except (KeyError, ValueError) as exc:
        print(f"Invalid category selection: {exc}")
        return 2

    stats = populate_chroma_from_amazon_reviews(
        config=config,
        base_dir=base_dir,
        docs_per_category=int(args.docs_per_category),
        upsert_batch_size=int(args.upsert_batch_size),
        category_codes=category_codes,
        timeout_seconds=int(args.timeout_seconds),
        reset_collections=bool(args.reset_collections),
    )

    print("Chroma population complete.")
    for code in category_codes:
        row = stats[code]
        print(
            f"- {code}: descriptions={row['product_descriptions_added']}/{row['docs_per_category_target']}, "
            f"long_reviews={row['long_reviews_added']}/{row['docs_per_category_target']}, "
            f"policy_docs={row['policy_docs_added']}/{row['docs_per_category_target']}"
        )

    totals = stats["_totals"]
    print(
        "Collection totals: "
        f"product_descriptions={totals['product_descriptions_collection_count']}, "
        f"long_reviews={totals['long_reviews_collection_count']}, "
        f"policy_docs={totals['policy_docs_collection_count']}, "
        f"embedding={totals.get('embedding_backend')}:{totals.get('embedding_model')}, "
        f"reset={totals.get('collections_reset')}"
    )
    return 0


def cmd_backfill_user_handles(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)
    stats = backfill_user_handles(
        engine,
        overwrite=bool(args.overwrite),
        batch_size=int(args.batch_size),
    )
    print(
        "User handle backfill complete: "
        f"scanned={stats['scanned']}, updated={stats['updated']}, overwrite={stats['overwrite']}"
    )
    return 0


def cmd_backfill_product_aliases(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)
    stats = backfill_product_alias_variants(
        engine,
        max_aliases_per_product=int(args.max_aliases_per_product),
        batch_size=int(args.batch_size),
    )
    print(
        "Product alias backfill complete: "
        f"scanned={stats['scanned_products']}, "
        f"inserted={stats['inserted_aliases']}, "
        f"skipped_existing={stats['skipped_existing']}, "
        f"max_aliases_per_product={stats['max_aliases_per_product']}"
    )
    return 0


def cmd_generate_chains(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)

    categories: list[str] | None
    try:
        categories = _resolve_category_codes(args.categories)
    except (KeyError, ValueError) as exc:
        print(f"Invalid category selection: {exc}")
        return 2

    templates = build_chain_templates()
    if bool(args.exclude_single):
        templates = [template for template in templates if template.group != "single_answer"]

    if args.template_ids:
        requested = {value.strip() for value in args.template_ids if value.strip()}
        templates = [template for template in templates if template.template_id in requested]
        missing = sorted(requested - {template.template_id for template in templates})
        if missing:
            print(f"Unknown template ids: {', '.join(missing)}")
            return 2

    instances, summary = generate_chain_instances(
        engine=engine,
        templates=templates,
        category_codes=categories,
        instances_per_template=int(args.instances_per_template),
        target_instances=int(args.target_instances),
        seed=int(args.seed),
        max_attempts_per_template=int(args.max_attempts_per_template),
    )

    templates_path = (base_dir / args.templates_out).resolve()
    instances_path = (base_dir / args.instances_out).resolve()
    summary_path = (base_dir / args.summary_out).resolve()

    write_template_catalog(templates_path, templates)
    write_chain_instances(instances_path, instances)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Generated chain templates: {templates_path}")
    print(f"Generated chain instances: {instances_path}")
    print(f"Generation summary: {summary_path}")
    print(
        f"Templates={summary['templates_total']}, "
        f"Instances={summary['instances_total']}, "
        f"InstancesPerTemplate={summary['instances_per_template']}"
    )
    return 0


def cmd_generate_test_chains(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)

    categories: list[str] | None
    try:
        categories = _resolve_category_codes(args.categories)
    except (KeyError, ValueError) as exc:
        print(f"Invalid category selection: {exc}")
        return 2

    rng_seed = int(args.seed)
    max_attempts = int(args.max_attempts_per_template)

    sql_templates = [template for template in build_chain_templates() if template.group != "single_answer"]
    sql_instances_per_template = max(2, int(args.instances_per_template))
    sql_rows, sql_summary = generate_chain_instances(
        engine=engine,
        templates=sql_templates,
        category_codes=categories,
        instances_per_template=sql_instances_per_template,
        seed=rng_seed,
        max_attempts_per_template=max_attempts,
    )

    custom_templates = [template for template in build_test_chain_templates() if str(template.template_id).endswith("_01")]
    custom_rows, custom_summary = generate_chain_instances(
        engine=engine,
        templates=custom_templates,
        category_codes=categories,
        instances_per_template=1,
        seed=rng_seed + 11,
        max_attempts_per_template=max_attempts,
    )

    chroma_cfg = config.get("chroma", {})
    collection_prefix = str(chroma_cfg.get("collection_prefix", ""))
    chroma_dir = resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), base_dir)
    chroma_client = create_persistent_client(chroma_dir)
    chroma_templates = build_chroma_chain_templates(collection_prefix=collection_prefix, review_only=False)
    chroma_rows, chroma_summary = generate_chroma_chain_instances(
        engine=engine,
        templates=chroma_templates,
        chroma_client=chroma_client,
        category_codes=categories,
        instances_per_template=2,
        seed=rng_seed + 23,
        max_attempts_per_template=max_attempts,
    )

    def _is_chroma_row(row: dict[str, Any]) -> bool:
        if isinstance(row.get("rag_context"), dict):
            return True
        tables = row.get("tables_used")
        if not isinstance(tables, list):
            return False
        for table in tables:
            value = str(table or "")
            if value.startswith(collection_prefix):
                return True
        return False

    def _row_signature(row: dict[str, Any]) -> str:
        token = {
            "source_template_id": str(row.get("template_id") or "unknown"),
            "category_code": row.get("category_code"),
            "start_inputs": row.get("start_inputs"),
            "logic_chain": row.get("logic_chain"),
            "final_answer": row.get("final_answer"),
        }
        return json.dumps(token, sort_keys=True, ensure_ascii=False)

    raw_candidates = [*sql_rows, *custom_rows, *chroma_rows]
    dedup_candidates: list[dict[str, Any]] = []
    seen_signatures: set[str] = set()
    for row in raw_candidates:
        signature = _row_signature(row)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        dedup_candidates.append(dict(row))

    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in dedup_candidates:
        source_template_id = str(row.get("template_id") or "unknown")
        by_source.setdefault(source_template_id, []).append(row)

    target_total = 50
    min_chroma = 15
    selected: list[dict[str, Any]] = []
    selected_signatures: set[str] = set()
    source_counts: dict[str, int] = {}
    selected_chroma = 0

    source_ids = sorted(
        by_source.keys(),
        key=lambda source_id: (0 if _is_chroma_row(by_source[source_id][0]) else 1, source_id),
    )

    def _add_row(candidate: dict[str, Any]) -> bool:
        nonlocal selected_chroma
        signature = _row_signature(candidate)
        if signature in selected_signatures:
            return False
        source_template_id = str(candidate.get("template_id") or "unknown")
        if source_counts.get(source_template_id, 0) >= 2:
            return False
        selected_signatures.add(signature)
        source_counts[source_template_id] = source_counts.get(source_template_id, 0) + 1
        if _is_chroma_row(candidate):
            selected_chroma += 1
        selected.append(candidate)
        return True

    for source_id in source_ids:
        if len(selected) >= target_total:
            break
        pool = by_source.get(source_id, [])
        if not pool:
            continue
        _add_row(pool[0])

    remaining: list[dict[str, Any]] = []
    for source_id in source_ids:
        pool = by_source.get(source_id, [])
        if len(pool) <= 1:
            continue
        remaining.extend(pool[1:])

    remaining.sort(
        key=lambda row: (
            0 if (_is_chroma_row(row) and selected_chroma < min_chroma) else 1,
            0 if _is_chroma_row(row) else 1,
            -int(row.get("hop_count") or 0),
        )
    )

    for row in remaining:
        if len(selected) >= target_total:
            break
        _add_row(row)

    if len(selected) < target_total:
        print(f"Unable to assemble {target_total} diverse test rows. Only {len(selected)} available.")
        return 2

    final_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(selected[:target_total], start=1):
        source_template_id = str(row.get("template_id") or "unknown")
        next_row = dict(row)
        next_row["source_template_id"] = source_template_id
        next_row["template_id"] = f"tst_mh_{idx:03d}"
        next_row["instance_id"] = f"tst_mh_{idx:03d}_0001"
        next_row["title"] = f"Test Multihop {idx:03d} ({source_template_id})"
        next_row["group"] = "test_multi_hop"
        final_rows.append(next_row)

    template_payload: list[dict[str, Any]] = []
    for row in final_rows:
        start_inputs = row.get("start_inputs")
        final_answer = row.get("final_answer")
        tables_used = row.get("tables_used")
        template_payload.append(
            {
                "template_id": row.get("template_id"),
                "source_template_id": row.get("source_template_id"),
                "title": row.get("title"),
                "group": row.get("group"),
                "hop_count": row.get("hop_count"),
                "description": f"Derived one-off test chain from {row.get('source_template_id')}",
                "category_scoped": bool(row.get("category_code")),
                "tables": list(tables_used) if isinstance(tables_used, list) else [],
                "start_fields": sorted(list(start_inputs.keys())) if isinstance(start_inputs, dict) else [],
                "answer_fields": sorted(list(final_answer.keys())) if isinstance(final_answer, dict) else [],
            }
        )

    summary = {
        "generated_at": _utc_now_iso(),
        "seed": rng_seed,
        "target_total": target_total,
        "selected_total": len(final_rows),
        "selected_chroma_total": sum(1 for row in final_rows if _is_chroma_row(row)),
        "selected_sql_total": sum(1 for row in final_rows if not _is_chroma_row(row)),
        "min_chroma_target": min_chroma,
        "source_templates_used": len({str(row.get("source_template_id") or "unknown") for row in final_rows}),
        "pool_stats": {
            "sql_candidates": len(sql_rows),
            "custom_candidates": len(custom_rows),
            "chroma_candidates": len(chroma_rows),
            "dedup_candidates": len(dedup_candidates),
        },
        "upstream_summaries": {
            "sql": sql_summary,
            "custom": custom_summary,
            "chroma": chroma_summary,
        },
    }

    templates_path = (base_dir / args.templates_out).resolve()
    instances_path = (base_dir / args.instances_out).resolve()
    summary_path = (base_dir / args.summary_out).resolve()

    templates_path.parent.mkdir(parents=True, exist_ok=True)
    with templates_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "generated_at": _utc_now_iso(),
                "template_count": len(template_payload),
                "templates": template_payload,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    write_chain_instances(instances_path, final_rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Generated test chain templates: {templates_path}")
    print(f"Generated test chain instances: {instances_path}")
    print(f"Generation summary: {summary_path}")
    print(
        f"Templates={len(template_payload)}, "
        f"Instances={len(final_rows)}, "
        f"ChromaInstances={summary['selected_chroma_total']}, "
        f"SqlInstances={summary['selected_sql_total']}"
    )
    return 0


def cmd_generate_ood_extension_dataset(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)

    try:
        categories = _resolve_category_codes(args.categories)
    except (KeyError, ValueError) as exc:
        print(f"Invalid category selection: {exc}")
        return 2

    chroma_cfg = config.get("chroma", {})
    collection_prefix = str(args.collection_prefix) if getattr(args, "collection_prefix", None) else str(
        chroma_cfg.get("collection_prefix", "")
    )
    chroma_dir = resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), base_dir)
    chroma_client = create_persistent_client(chroma_dir)
    query_embedder = create_embedder(chroma_cfg)

    templates = build_ood_extension_templates(collection_prefix=collection_prefix)
    instances, chain_summary = generate_ood_extension_instances(
        engine=engine,
        chroma_client=chroma_client,
        templates=templates,
        category_codes=categories,
        instances_per_template=10,
        target_instances=int(args.target_instances),
        seed=int(args.seed),
        max_attempts_per_template=int(args.max_attempts_per_template),
    )
    if len(instances) != int(args.target_instances):
        print(
            "Unable to generate the requested OOD-extension dataset size: "
            f"requested={int(args.target_instances)}, generated={len(instances)}"
        )
        return 2

    generator = OllamaQuestionGenerator(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )
    questioned_rows, question_summary = generate_mixed_questions_for_instances(
        instances=instances,
        generator=generator,
        chroma_client=chroma_client,
        query_embedder=query_embedder,
        overwrite=True,
        max_instances=None,
        top_k=int(args.top_k),
        max_generation_attempts=int(args.max_generation_attempts),
    )

    variant_generator = OllamaQuestionGenerator(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.variant_temperature),
    )
    final_rows, variant_summary = generate_question_variants_for_instances(
        instances=questioned_rows,
        generator=variant_generator,
        overwrite=True,
        max_instances=None,
        source_field="question",
        target_field="question_variant",
    )

    templates_path = (base_dir / args.templates_out).resolve()
    instances_path = (base_dir / args.instances_out).resolve()
    questions_path = (base_dir / args.questions_out).resolve()
    summary_path = (base_dir / args.summary_out).resolve()

    write_ood_extension_template_catalog(templates_path, templates)
    write_ood_extension_instances(instances_path, instances)
    write_ood_extension_instances(questions_path, final_rows)

    summary_payload = {
        "generated_at": _utc_now_iso(),
        "dataset": "ood_extension",
        "templates_out": str(templates_path),
        "instances_out": str(instances_path),
        "questions_out": str(questions_path),
        "chain_generation": chain_summary,
        "question_generation": question_summary,
        "question_variant_generation": variant_summary,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, ensure_ascii=False, indent=2)

    print(f"OOD-extension templates: {templates_path}")
    print(f"OOD-extension instances: {instances_path}")
    print(f"OOD-extension question instances: {questions_path}")
    print(f"OOD-extension summary: {summary_path}")
    print(
        f"Templates={len(templates)}, "
        f"Instances={len(instances)}, "
        f"QuestionsGenerated={question_summary['generated']}, "
        f"VariantsGenerated={variant_summary['generated']}"
    )
    return 0


def cmd_generate_chroma_chains(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)

    try:
        category_codes = _resolve_category_codes(args.categories)
    except (KeyError, ValueError) as exc:
        print(f"Invalid category selection: {exc}")
        return 2

    chroma_config = config.get("chroma", {})
    collection_prefix = (
        str(args.collection_prefix)
        if args.collection_prefix is not None
        else str(chroma_config.get("collection_prefix", ""))
    )
    persist_dir = resolve_path(chroma_config.get("persist_dir", "data/chroma"), base_dir)
    client = create_persistent_client(persist_dir)

    templates = build_chroma_chain_templates(
        collection_prefix=collection_prefix,
        review_only=bool(args.review_only),
    )
    if args.template_ids:
        requested = {value.strip() for value in args.template_ids if value.strip()}
        templates = [template for template in templates if template.template_id in requested]
        missing = sorted(requested - {template.template_id for template in templates})
        if missing:
            print(f"Unknown template ids: {', '.join(missing)}")
            return 2

    instances, summary = generate_chroma_chain_instances(
        engine=engine,
        templates=templates,
        chroma_client=client,
        category_codes=category_codes,
        instances_per_template=int(args.instances_per_template),
        seed=int(args.seed),
        max_attempts_per_template=int(args.max_attempts_per_template),
    )

    templates_path = (base_dir / args.templates_out).resolve()
    instances_path = (base_dir / args.instances_out).resolve()
    summary_path = (base_dir / args.summary_out).resolve()

    write_chroma_template_catalog(templates_path, templates)
    write_chroma_chain_instances(instances_path, instances)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Generated Chroma chain templates: {templates_path}")
    print(f"Generated Chroma chain instances: {instances_path}")
    print(f"Generation summary: {summary_path}")
    print(
        f"Templates={summary['templates_total']}, "
        f"Instances={summary['instances_total']}, "
        f"InstancesPerTemplate={summary['instances_per_template']}"
    )
    return 0


def cmd_redo_alias_chains(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)
    engine = initialize_database(config=config, base_dir=base_dir)

    instances_in = (base_dir / args.instances_in).resolve()
    instances_out = (base_dir / args.instances_out).resolve()
    summary_out = (base_dir / args.summary_out).resolve()

    rows = read_jsonl(instances_in)
    template_ids = [str(value).strip() for value in args.template_ids if str(value).strip()] if args.template_ids else list(ALIAS_TEMPLATE_IDS)
    out_rows, summary = regenerate_alias_template_instances(
        engine=engine,
        rows=rows,
        alias_template_ids=template_ids,
        max_attempts_per_instance=int(args.max_attempts_per_instance),
        seed=int(args.seed),
        clear_question_fields=not bool(args.keep_questions),
    )
    write_jsonl(instances_out, out_rows)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Alias-template chain refresh output: {instances_out}")
    print(f"Alias-template chain refresh summary: {summary_out}")
    print(
        f"Regenerated={summary['rows_regenerated']}, "
        f"Failed={summary['rows_failed']}, "
        f"Skipped={summary['rows_skipped']}"
    )
    return 0


def cmd_generate_questions(args: argparse.Namespace) -> int:
    _config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    instances_in = (base_dir / args.instances_in).resolve()
    instances_out = (base_dir / args.instances_out).resolve()
    summary_out = (base_dir / args.summary_out).resolve()

    rows = read_jsonl(instances_in)
    generator = OllamaQuestionGenerator(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )
    out_rows, summary = generate_questions_for_instances(
        instances=rows,
        generator=generator,
        overwrite=bool(args.overwrite),
        max_instances=(None if args.max_instances is None else int(args.max_instances)),
    )
    write_jsonl(instances_out, out_rows)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Question-enriched instances: {instances_out}")
    print(f"Question generation summary: {summary_out}")
    print(
        f"Processed={summary['instances_processed']}, "
        f"Generated={summary['generated']}, "
        f"Skipped={summary['skipped_existing']}, "
        f"Failed={summary['failed']}"
    )
    return 0


def cmd_generate_chroma_questions(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    instances_in = (base_dir / args.instances_in).resolve()
    instances_out = (base_dir / args.instances_out).resolve()
    summary_out = (base_dir / args.summary_out).resolve()

    rows = read_jsonl(instances_in)
    generator = OllamaQuestionGenerator(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )
    chroma_cfg = config.get("chroma", {})
    chroma_dir = resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), base_dir)
    chroma_client = create_persistent_client(chroma_dir)
    query_embedder = create_embedder(chroma_cfg)

    out_rows, summary = generate_chroma_questions_for_instances(
        instances=rows,
        generator=generator,
        chroma_client=chroma_client,
        query_embedder=query_embedder,
        overwrite=bool(args.overwrite),
        max_instances=(None if args.max_instances is None else int(args.max_instances)),
        top_k=int(args.top_k),
        max_generation_attempts=int(args.max_generation_attempts),
    )
    write_jsonl(instances_out, out_rows)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Chroma-question enriched instances: {instances_out}")
    print(f"Chroma-question generation summary: {summary_out}")
    print(
        f"Processed={summary['instances_processed']}, "
        f"Generated={summary['generated']}, "
        f"Skipped={summary['skipped_existing']}, "
        f"Failed={summary['failed']}, "
        f"Unsolved={summary['unsolved']}"
    )
    return 0


def cmd_generate_question_variants(args: argparse.Namespace) -> int:
    _config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    instances_in = (base_dir / args.instances_in).resolve()
    instances_out = (base_dir / args.instances_out).resolve()
    summary_out = (base_dir / args.summary_out).resolve()

    rows = read_jsonl(instances_in)
    generator = OllamaQuestionGenerator(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )
    out_rows, summary = generate_question_variants_for_instances(
        instances=rows,
        generator=generator,
        overwrite=bool(args.overwrite),
        max_instances=(None if args.max_instances is None else int(args.max_instances)),
        source_field=str(args.source_field),
        target_field=str(args.target_field),
    )
    write_jsonl(instances_out, out_rows)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Variant-enriched instances: {instances_out}")
    print(f"Variant generation summary: {summary_out}")
    print(
        f"Processed={summary['instances_processed']}, "
        f"Generated={summary['generated']}, "
        f"SkippedExisting={summary['skipped_existing']}, "
        f"SkippedMissingSource={summary['skipped_missing_source']}, "
        f"Failed={summary['failed']}"
    )
    return 0


def cmd_redo_flagged_questions(args: argparse.Namespace) -> int:
    _config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    summary_out = (base_dir / args.summary_out).resolve()
    generator = OllamaQuestionGenerator(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )

    source_paths: list[Path] = []
    if args.instances_glob:
        glob_paths = sorted((base_dir).glob(str(args.instances_glob)))
        source_paths = [path.resolve() for path in glob_paths if path.is_file()]
        if not bool(args.include_pilot_files):
            source_paths = [path for path in source_paths if "pilot" not in path.stem.lower()]
        if not source_paths:
            print(f"No files matched --instances-glob '{args.instances_glob}'.")
            return 2
    else:
        source_paths = [(base_dir / args.instances_in).resolve()]

    per_file: list[dict[str, Any]] = []
    totals = {
        "instances_seen": 0,
        "instances_processed": 0,
        "regenerated": 0,
        "failed": 0,
        "skipped_unflagged": 0,
        "cleared_flags": 0,
        "variant_regenerated": 0,
        "variant_failed": 0,
    }

    for source_path in source_paths:
        if not source_path.exists():
            print(f"Input file not found: {source_path}")
            return 2
        rows = read_jsonl(source_path)
        out_rows, summary = regenerate_flagged_questions_for_instances(
            instances=rows,
            generator=generator,
            flag_field=str(args.flag_field),
            flag_reason_field=str(args.flag_reason_field),
            overwrite=True,
            clear_flag_on_success=not bool(args.keep_flags),
            max_instances=(None if args.max_instances is None else int(args.max_instances)),
            regenerate_variant=bool(args.regenerate_variant),
            variant_target_field=str(args.variant_target_field),
        )
        output_path = source_path if args.instances_glob else (base_dir / args.instances_out).resolve()
        write_jsonl(output_path, out_rows)
        per_file.append(
            {
                "source_file": str(source_path),
                "output_file": str(output_path),
                **summary,
            }
        )
        for key in totals:
            totals[key] += int(summary.get(key, 0))

    combined_summary = {
        "generated_at": per_file[0]["generated_at"] if per_file else None,
        "model": generator.model,
        "base_url": generator.base_url,
        "temperature": generator.temperature,
        "flag_field": str(args.flag_field),
        "flag_reason_field": str(args.flag_reason_field),
        "regenerate_variant": bool(args.regenerate_variant),
        "variant_target_field": str(args.variant_target_field),
        "files_processed": len(per_file),
        **totals,
        "per_file": per_file,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(combined_summary, handle, ensure_ascii=False, indent=2)

    if args.instances_glob:
        print(f"Flagged-question refreshed files: {len(per_file)}")
        for row in per_file:
            print(f"- {row['output_file']}")
    else:
        print(f"Flagged-question refreshed instances: {per_file[0]['output_file']}")
    print(f"Flagged-question refresh summary: {summary_out}")
    print(
        f"Processed={combined_summary['instances_processed']}, "
        f"Regenerated={combined_summary['regenerated']}, "
        f"Failed={combined_summary['failed']}, "
        f"ClearedFlags={combined_summary['cleared_flags']}"
    )
    return 0


def cmd_visualize_question_embeddings(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    summary_out = (base_dir / str(args.summary_out)).resolve()
    tsne_out = (base_dir / str(args.tsne_out)).resolve()
    pca_out = (base_dir / str(args.pca_out)).resolve()

    try:
        summary = generate_question_embedding_visualizations(
            config=config,
            base_dir=base_dir,
            source_files=(list(args.instances_in) if args.instances_in else None),
            source_glob=str(args.instances_glob),
            question_fields=list(args.question_fields),
            category_mode=str(args.category_mode),
            embedding_model=str(args.embedding_model),
            base_url=(None if args.base_url is None else str(args.base_url)),
            timeout_seconds=(None if args.timeout_seconds is None else int(args.timeout_seconds)),
            max_batch_size=(None if args.max_batch_size is None else int(args.max_batch_size)),
            max_points=(None if args.max_points is None else int(args.max_points)),
            tsne_perplexity=float(args.perplexity),
            seed=int(args.seed),
            tsne_output_path=tsne_out,
            pca_output_path=pca_out,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Unable to generate embedding visualizations: {exc}")
        return 2

    write_json_payload(summary_out, summary)
    print(f"Question embedding t-SNE plot: {tsne_out}")
    print(f"Question embedding PCA plot: {pca_out}")
    print(f"Question embedding visualization summary: {summary_out}")
    print(
        f"Questions={summary['points_total']}, "
        f"Categories={len(summary['category_counts'])}, "
        f"EmbeddingModel={summary['embedding']['model']}"
    )
    return 0


def cmd_generate_tool_specs(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    output_path = (base_dir / str(args.output)).resolve()
    bundle = build_tool_specs_bundle(config=config, base_dir=base_dir)
    written = write_tool_specs_bundle(output_path, bundle)
    print(f"Generated tool specs: {written}")
    print(f"Tools={len(bundle.get('tools', []))}, SchemaVersion={bundle.get('schema_version')}")

    if bool(args.refresh_descriptions):
        descriptors = load_and_validate_tool_specs(tool_specs_path=written)
        confusion_groups = load_confusion_groups()
        descriptions_out = write_tool_descriptions_markdown(
            base_dir / "src" / "benchmark" / "tools" / "descriptions.md",
            descriptors=descriptors,
            confusion_groups=confusion_groups,
        )
        print(f"Refreshed tool descriptions: {descriptions_out}")
    return 0


def cmd_serve_web(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    from benchmark.web.app import create_app

    app = create_app(config=config, base_dir=base_dir)
    print(f"Serving web inspector on http://{args.host}:{args.port}")
    app.run(host=str(args.host), port=int(args.port), debug=bool(args.debug))
    return 0


def cmd_serve_mcp(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    from benchmark.mcp.server import run_mcp_server

    run_mcp_server(
        config=config,
        base_dir=base_dir,
        tool_specs_path=(None if args.tool_specs is None else str(args.tool_specs)),
    )
    return 0


def cmd_write_agent_tool_catalog(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    from benchmark.agents.runtime import (
        KEEP_UNUSED_SOURCES,
        TOOL_MD_DEFAULT_PATH,
        collect_datasource_usage,
        select_tool_descriptors_for_benchmark,
        write_agent_tool_catalog_markdown,
    )

    tasks_dir = (base_dir / str(args.tasks_dir)).resolve()
    tool_specs_path = (None if args.tool_specs is None else str((base_dir / str(args.tool_specs)).resolve()))
    descriptors = load_and_validate_tool_specs(tool_specs_path=tool_specs_path)
    usage = collect_datasource_usage(tasks_dir=tasks_dir, include_pilot=bool(args.include_pilot_usage))
    active = select_tool_descriptors_for_benchmark(
        descriptors=descriptors,
        usage_by_source=usage,
        keep_unused_sources=KEEP_UNUSED_SOURCES,
    )
    output_path = (
        (base_dir / str(args.output)).resolve()
        if args.output is not None
        else (base_dir / TOOL_MD_DEFAULT_PATH).resolve()
    )
    written = write_agent_tool_catalog_markdown(
        path=output_path,
        active_tools=active,
        max_results=int(args.max_results),
    )
    print(f"Wrote agent tool catalog markdown: {written}")
    print(f"Active tools={len(active)}, MaxResultsPerCall={int(args.max_results)}")
    return 0


def cmd_write_agent_context(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    from benchmark.agents.runtime import (
        AGENT_CONTEXT_JSON_DEFAULT_PATH,
        AGENT_CONTEXT_MD_DEFAULT_PATH,
        KEEP_UNUSED_SOURCES,
        build_agent_context_snapshot,
        collect_datasource_usage,
        select_tool_descriptors_for_benchmark,
        write_agent_context_json,
        write_agent_context_markdown,
    )

    tasks_dir = (base_dir / str(args.tasks_dir)).resolve()
    tool_specs_path = (None if args.tool_specs is None else str((base_dir / str(args.tool_specs)).resolve()))
    descriptors = load_and_validate_tool_specs(tool_specs_path=tool_specs_path)
    usage = collect_datasource_usage(tasks_dir=tasks_dir, include_pilot=bool(args.include_pilot_usage))
    active = select_tool_descriptors_for_benchmark(
        descriptors=descriptors,
        usage_by_source=usage,
        keep_unused_sources=KEEP_UNUSED_SOURCES,
    )

    snapshot = build_agent_context_snapshot(active_tools=active, max_results=int(args.max_results))
    output_md = (
        (base_dir / str(args.output_md)).resolve()
        if args.output_md is not None
        else (base_dir / AGENT_CONTEXT_MD_DEFAULT_PATH).resolve()
    )
    output_json = (
        (base_dir / str(args.output_json)).resolve()
        if args.output_json is not None
        else (base_dir / AGENT_CONTEXT_JSON_DEFAULT_PATH).resolve()
    )

    written_md = write_agent_context_markdown(path=output_md, snapshot=snapshot)
    written_json = write_agent_context_json(path=output_json, snapshot=snapshot)
    print(f"Wrote agent context markdown: {written_md}")
    print(f"Wrote agent context json: {written_json}")
    print(f"Active tools={len(active)}, MaxResultsPerCall={int(args.max_results)}")
    return 0


def cmd_run_agent(args: argparse.Namespace) -> int:
    config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    from benchmark.agents.runtime import (
        TOOL_MD_DEFAULT_PATH,
        load_instance_context,
        run_agent_benchmark,
    )

    question_raw = str(args.question or "").strip()
    instance_context = None
    tasks_dir = (base_dir / str(args.tasks_dir)).resolve()
    source_file = None if args.source_file is None else str((base_dir / str(args.source_file)).resolve())

    if args.instance_id:
        try:
            instance_context = load_instance_context(
                instance_id=str(args.instance_id),
                tasks_dir=tasks_dir,
                source_file=source_file,
                include_pilot=bool(args.include_pilot_instances),
            )
        except KeyError as exc:
            print(str(exc))
            return 2
        if not question_raw:
            row = instance_context.row
            q_variant = row.get("question_variant")
            q_base = row.get("question")
            if bool(args.prefer_variant) and isinstance(q_variant, str) and q_variant.strip():
                question_raw = q_variant.strip()
            elif isinstance(q_base, str) and q_base.strip():
                question_raw = q_base.strip()
            elif isinstance(q_variant, str) and q_variant.strip():
                question_raw = q_variant.strip()
            else:
                print("Instance has no usable question text. Pass --question explicitly.")
                return 2

    if not question_raw:
        print("Pass --question or --instance-id.")
        return 2

    tool_specs_path = (None if args.tool_specs is None else str((base_dir / str(args.tool_specs)).resolve()))
    tool_md_out = (
        None
        if not bool(args.write_tool_md)
        else (
            (base_dir / str(args.tool_md_out)).resolve()
            if args.tool_md_out is not None
            else (base_dir / TOOL_MD_DEFAULT_PATH).resolve()
        )
    )
    payload, log_path = run_agent_benchmark(
        config=config,
        base_dir=base_dir,
        setting=str(args.setting),
        model_name=str(args.model),
        model_base_url=str(args.base_url),
        question=question_raw,
        max_results=int(args.max_results),
        tool_specs_path=tool_specs_path,
        tasks_dir=tasks_dir,
        include_pilot_usage=bool(args.include_pilot_usage),
        expected_instance=instance_context,
        log_root=Path(str(args.log_root)),
        tool_md_out=tool_md_out,
        temperature=float(args.temperature),
    )

    print(f"Agent run log: {log_path}")
    print(f"Setting={args.setting}, Model={args.model}")
    print(f"FinalAnswer={payload.get('final_answer', '')}")
    print(f"ToolCalls={len(payload.get('tool_call_chain', []))}")
    return 0


def cmd_judge_run(args: argparse.Namespace) -> int:
    _config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    from benchmark.judge.pipeline import OllamaRunJudge, evaluate_run_file, write_json

    run_log_path = (base_dir / str(args.run_log)).resolve()
    if not run_log_path.exists():
        print(f"Run log not found: {run_log_path}")
        return 2

    judge = OllamaRunJudge(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )

    judged = evaluate_run_file(run_log_path=run_log_path, judge=judge)
    output_path = (
        run_log_path.with_suffix(".judge.json")
        if args.output is None
        else (base_dir / str(args.output)).resolve()
    )
    write_json(output_path, judged)

    verdict = str((judged.get("result") or {}).get("verdict") or "unknown")
    print(f"Judge output: {output_path}")
    print(f"Verdict={verdict}")
    return 0


def cmd_judge_runs(args: argparse.Namespace) -> int:
    _config, base_dir = _resolve_config(args)
    ensure_data_layout(base_dir)

    from benchmark.judge.pipeline import (
        OllamaRunJudge,
        discover_run_logs,
        evaluate_run_files,
        write_json,
    )

    logs_root = (base_dir / str(args.logs_root)).resolve()
    if not logs_root.exists():
        print(f"Logs root not found: {logs_root}")
        return 2

    paths = discover_run_logs(logs_root, pattern=str(args.pattern))
    if not paths:
        print(f"No run logs found under {logs_root} with pattern '{args.pattern}'")
        return 2
    if args.max_runs is not None:
        paths = paths[: max(0, int(args.max_runs))]
    if not paths:
        print("No run logs selected after max-runs filtering.")
        return 2

    judge = OllamaRunJudge(
        model=str(args.model),
        base_url=str(args.base_url),
        timeout_seconds=int(args.timeout_seconds),
        temperature=float(args.temperature),
    )
    summary = evaluate_run_files(run_log_paths=paths, judge=judge)
    output_path = (
        (base_dir / str(args.output)).resolve()
        if args.output is not None
        else (logs_root / "judge_summary.json")
    )
    write_json(output_path, summary)

    print(f"Judge summary: {output_path}")
    print(
        f"Total={summary['total_runs']}, "
        f"Passed={summary['passed']}, "
        f"Failed={summary['failed']}, "
        f"Errored={summary['errored']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Amazon multi-hop tool-routing benchmark CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-dir", default=".", help="Repository root containing config/schemas/data")
    common.add_argument("--config", default=None, help="Path to config YAML file")

    parser_init = subparsers.add_parser("init", parents=[common], help="Initialize DB, Chroma, and tool docs")
    parser_init.set_defaults(func=cmd_init)

    parser_check = subparsers.add_parser("check", parents=[common], help="Run SQL/Chroma/schema integrity checks")
    parser_check.set_defaults(func=cmd_check)

    parser_print_tools = subparsers.add_parser("print-tools", help="Print tools grouped by backend/category")
    parser_print_tools.set_defaults(func=cmd_print_tools)

    parser_validate = subparsers.add_parser(
        "validate-artifacts",
        parents=[common],
        help="Validate JSONL artifacts against schemas",
    )
    parser_validate.set_defaults(func=cmd_validate_artifacts)

    parser_populate = subparsers.add_parser(
        "populate",
        parents=[common],
        help="Populate SQL tables from Amazon Reviews 2023 in configurable batches",
    )
    parser_populate.add_argument(
        "--reviews-per-category",
        type=int,
        default=1000,
        help="How many reviews to ingest per category",
    )
    parser_populate.add_argument(
        "--insert-batch-size",
        type=int,
        default=200,
        help="DB insert batch size",
    )
    parser_populate.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="HTTP timeout for dataset streaming",
    )
    parser_populate.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category codes or names (e.g., electronics \"Home & Kitchen\")",
    )
    parser_populate.set_defaults(func=cmd_populate)

    parser_populate_chroma = subparsers.add_parser(
        "populate-chroma",
        parents=[common],
        help="Populate Chroma required collections from Amazon Reviews 2023 in configurable batches",
    )
    parser_populate_chroma.add_argument(
        "--docs-per-category",
        type=int,
        default=1000,
        help="How many docs to ingest per category for each required collection",
    )
    parser_populate_chroma.add_argument(
        "--upsert-batch-size",
        type=int,
        default=200,
        help="Chroma upsert batch size",
    )
    parser_populate_chroma.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="HTTP timeout for dataset streaming",
    )
    parser_populate_chroma.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category codes or names (e.g., electronics \"Home & Kitchen\")",
    )
    parser_populate_chroma.add_argument(
        "--reset-collections",
        action="store_true",
        help="Delete and recreate target Chroma collections before upserting documents",
    )
    parser_populate_chroma.set_defaults(func=cmd_populate_chroma)

    parser_backfill_handles = subparsers.add_parser(
        "backfill-user-handles",
        parents=[common],
        help="Generate deterministic synthetic user handles for rows missing user_handle",
    )
    parser_backfill_handles.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing non-empty user handles",
    )
    parser_backfill_handles.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Update batch size",
    )
    parser_backfill_handles.set_defaults(func=cmd_backfill_user_handles)

    parser_backfill_aliases = subparsers.add_parser(
        "backfill-product-aliases",
        parents=[common],
        help="Generate deterministic alternative product aliases distinct from canonical names",
    )
    parser_backfill_aliases.add_argument(
        "--max-aliases-per-product",
        type=int,
        default=3,
        help="Maximum number of generated aliases to add per product",
    )
    parser_backfill_aliases.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Insert batch size",
    )
    parser_backfill_aliases.set_defaults(func=cmd_backfill_product_aliases)

    parser_generate_chains = subparsers.add_parser(
        "generate-chains",
        parents=[common],
        help="Generate logic-chain templates and sampled start->chain->answer instances",
    )
    parser_generate_chains.add_argument(
        "--instances-per-template",
        type=int,
        default=10,
        help="How many instances to try to generate per template",
    )
    parser_generate_chains.add_argument(
        "--max-attempts-per-template",
        type=int,
        default=400,
        help="Maximum sampling attempts per template",
    )
    parser_generate_chains.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for category/template sampling",
    )
    parser_generate_chains.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category codes or names (e.g., electronics \"Home & Kitchen\")",
    )
    parser_generate_chains.add_argument(
        "--exclude-single",
        action="store_true",
        help="Exclude single-answer templates",
    )
    parser_generate_chains.add_argument(
        "--template-ids",
        nargs="*",
        default=None,
        help="Optional explicit template ids to generate",
    )
    parser_generate_chains.add_argument(
        "--templates-out",
        default="artifacts/reproduced/tasks/chain_templates.json",
        help="Output path (relative to base-dir) for template catalog JSON",
    )
    parser_generate_chains.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/chain_instances.jsonl",
        help="Output path (relative to base-dir) for chain instances JSONL",
    )
    parser_generate_chains.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/chain_generation_summary.json",
        help="Output path (relative to base-dir) for generation summary JSON",
    )
    parser_generate_chains.set_defaults(func=cmd_generate_chains)

    parser_generate_test_chains = subparsers.add_parser(
        "generate-test-chains",
        parents=[common],
        help="Generate 50 new multihop test chain templates and sampled instances",
    )
    parser_generate_test_chains.add_argument(
        "--instances-per-template",
        type=int,
        default=1,
        help="How many instances to generate per test template (default: 1)",
    )
    parser_generate_test_chains.add_argument(
        "--max-attempts-per-template",
        type=int,
        default=800,
        help="Maximum sampling attempts per test template",
    )
    parser_generate_test_chains.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for category/template sampling",
    )
    parser_generate_test_chains.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category codes or names (e.g., electronics \"Home & Kitchen\")",
    )
    parser_generate_test_chains.add_argument(
        "--templates-out",
        default="artifacts/reproduced/tasks/test_chain_templates.json",
        help="Output path (relative to base-dir) for test template catalog JSON",
    )
    parser_generate_test_chains.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/test_chain_instances.jsonl",
        help="Output path (relative to base-dir) for test chain instances JSONL",
    )
    parser_generate_test_chains.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/test_chain_generation_summary.json",
        help="Output path (relative to base-dir) for generation summary JSON",
    )
    parser_generate_test_chains.set_defaults(func=cmd_generate_test_chains)

    parser_generate_ood_extension = subparsers.add_parser(
        "generate-ood-extension-dataset",
        parents=[common],
        help="Generate the new OOD-extension chain set, questions, and conversational variants",
    )
    parser_generate_ood_extension.add_argument(
        "--target-instances",
        type=int,
        default=50,
        help="Total number of OOD-extension instances to generate, distributed across templates",
    )
    parser_generate_ood_extension.add_argument(
        "--max-attempts-per-template",
        type=int,
        default=800,
        help="Maximum sampling attempts per template",
    )
    parser_generate_ood_extension.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for instance sampling",
    )
    parser_generate_ood_extension.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category codes or names (e.g., electronics \"Home & Kitchen\")",
    )
    parser_generate_ood_extension.add_argument(
        "--collection-prefix",
        default=None,
        help="Optional override for Chroma collection prefix (defaults to config value)",
    )
    parser_generate_ood_extension.add_argument(
        "--templates-out",
        default="artifacts/reproduced/tasks/ood_extension_templates.json",
        help="Output path for the OOD-extension template catalog",
    )
    parser_generate_ood_extension.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/ood_extension_instances.jsonl",
        help="Output path for raw OOD-extension chain instances",
    )
    parser_generate_ood_extension.add_argument(
        "--questions-out",
        default="artifacts/reproduced/tasks/ood_extension_questions.jsonl",
        help="Output path for question-enriched OOD-extension instances",
    )
    parser_generate_ood_extension.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/ood_extension_generation_summary.json",
        help="Output path for the combined generation summary JSON",
    )
    parser_generate_ood_extension.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama model name",
    )
    parser_generate_ood_extension.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_generate_ood_extension.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="Ollama request timeout",
    )
    parser_generate_ood_extension.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for base question generation",
    )
    parser_generate_ood_extension.add_argument(
        "--variant-temperature",
        type=float,
        default=DEFAULT_VARIANT_TEMPERATURE,
        help="Sampling temperature for conversational variant generation",
    )
    parser_generate_ood_extension.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k retrieval target for Chroma-backed question solvability checks",
    )
    parser_generate_ood_extension.add_argument(
        "--max-generation-attempts",
        type=int,
        default=3,
        help="Maximum retries for Chroma-backed question generation",
    )
    parser_generate_ood_extension.set_defaults(func=cmd_generate_ood_extension_dataset)

    parser_redo_alias_chains = subparsers.add_parser(
        "redo-alias-chains",
        parents=[common],
        help="Regenerate only alias-based chain templates with non-canonical aliases",
    )
    parser_redo_alias_chains.add_argument(
        "--instances-in",
        default="data/tasks/in_domain/sql_chains_v3.jsonl",
        help="Input chain instances JSONL path (relative to base-dir)",
    )
    parser_redo_alias_chains.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/sql_chains_aliases_redone.jsonl",
        help="Output chain instances JSONL path (relative to base-dir)",
    )
    parser_redo_alias_chains.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/alias_chain_redo_summary.json",
        help="Output summary JSON path (relative to base-dir)",
    )
    parser_redo_alias_chains.add_argument(
        "--template-ids",
        nargs="*",
        default=list(ALIAS_TEMPLATE_IDS),
        help="Optional explicit alias template ids to regenerate",
    )
    parser_redo_alias_chains.add_argument(
        "--max-attempts-per-instance",
        type=int,
        default=300,
        help="Maximum sampling attempts per row to regenerate",
    )
    parser_redo_alias_chains.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser_redo_alias_chains.add_argument(
        "--keep-questions",
        action="store_true",
        help="Keep existing question/variant/flag fields on regenerated rows",
    )
    parser_redo_alias_chains.set_defaults(func=cmd_redo_alias_chains)

    parser_generate_chroma_chains = subparsers.add_parser(
        "generate-chroma-chains",
        parents=[common],
        help="Generate Chroma-grounded multihop chain instances (Chroma + SQL)",
    )
    parser_generate_chroma_chains.add_argument(
        "--instances-per-template",
        type=int,
        default=10,
        help="How many instances to try to generate per template",
    )
    parser_generate_chroma_chains.add_argument(
        "--max-attempts-per-template",
        type=int,
        default=600,
        help="Maximum sampling attempts per template",
    )
    parser_generate_chroma_chains.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for document/template sampling",
    )
    parser_generate_chroma_chains.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category codes or names (e.g., electronics \"Home & Kitchen\")",
    )
    parser_generate_chroma_chains.add_argument(
        "--template-ids",
        nargs="*",
        default=None,
        help="Optional explicit template ids to generate",
    )
    parser_generate_chroma_chains.add_argument(
        "--review-only",
        action="store_true",
        help="Generate only long-review based Chroma templates",
    )
    parser_generate_chroma_chains.add_argument(
        "--collection-prefix",
        default=None,
        help="Optional override for Chroma collection prefix (defaults to config value)",
    )
    parser_generate_chroma_chains.add_argument(
        "--templates-out",
        default="artifacts/reproduced/tasks/chroma_chain_templates.json",
        help="Output path (relative to base-dir) for Chroma template catalog JSON",
    )
    parser_generate_chroma_chains.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/chroma_chain_instances.jsonl",
        help="Output path (relative to base-dir) for Chroma chain instances JSONL",
    )
    parser_generate_chroma_chains.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/chroma_chain_generation_summary.json",
        help="Output path (relative to base-dir) for generation summary JSON",
    )
    parser_generate_chroma_chains.set_defaults(func=cmd_generate_chroma_chains)

    parser_generate_questions = subparsers.add_parser(
        "generate-questions",
        parents=[common],
        help="Generate one natural-language question per chain instance using Ollama",
    )
    parser_generate_questions.add_argument(
        "--instances-in",
        default="artifacts/reproduced/tasks/chain_instances.jsonl",
        help="Input chain instances JSONL path (relative to base-dir)",
    )
    parser_generate_questions.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/sql_chains_with_questions.jsonl",
        help="Output JSONL with added question field (relative to base-dir)",
    )
    parser_generate_questions.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/question_generation_summary.json",
        help="Output summary JSON path (relative to base-dir)",
    )
    parser_generate_questions.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama model name",
    )
    parser_generate_questions.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_generate_questions.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="Ollama request timeout",
    )
    parser_generate_questions.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature",
    )
    parser_generate_questions.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Optional cap on number of instances to process from top of file",
    )
    parser_generate_questions.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing question fields",
    )
    parser_generate_questions.set_defaults(func=cmd_generate_questions)

    parser_generate_chroma_questions = subparsers.add_parser(
        "generate-chroma-questions",
        parents=[common],
        help="Generate one natural-language question per Chroma-chain instance using Ollama",
    )
    parser_generate_chroma_questions.add_argument(
        "--instances-in",
        default="artifacts/reproduced/tasks/chroma_chain_instances.jsonl",
        help="Input Chroma chain instances JSONL path (relative to base-dir)",
    )
    parser_generate_chroma_questions.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/chroma_chain_questions.jsonl",
        help="Output JSONL with added question field (relative to base-dir)",
    )
    parser_generate_chroma_questions.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/chroma_question_generation_summary.json",
        help="Output summary JSON path (relative to base-dir)",
    )
    parser_generate_chroma_questions.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama model name",
    )
    parser_generate_chroma_questions.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_generate_chroma_questions.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="Ollama request timeout",
    )
    parser_generate_chroma_questions.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature",
    )
    parser_generate_chroma_questions.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Optional cap on number of instances to process from top of file",
    )
    parser_generate_chroma_questions.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Retrieval top-k for solvability validation against target chunk",
    )
    parser_generate_chroma_questions.add_argument(
        "--max-generation-attempts",
        type=int,
        default=3,
        help="How many times to retry question generation until retrieval is solvable",
    )
    parser_generate_chroma_questions.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing question fields",
    )
    parser_generate_chroma_questions.set_defaults(func=cmd_generate_chroma_questions)

    parser_generate_variants = subparsers.add_parser(
        "generate-question-variants",
        parents=[common],
        help="Generate conversational variants from existing question fields using Ollama",
    )
    parser_generate_variants.add_argument(
        "--instances-in",
        default="data/tasks/in_domain/sql_chains_v3.jsonl",
        help="Input chain instances JSONL path with existing question field (relative to base-dir)",
    )
    parser_generate_variants.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/sql_chains_with_variants.jsonl",
        help="Output JSONL with added question variant field (relative to base-dir)",
    )
    parser_generate_variants.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/question_variant_generation_summary.json",
        help="Output summary JSON path (relative to base-dir)",
    )
    parser_generate_variants.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama model name",
    )
    parser_generate_variants.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_generate_variants.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="Ollama request timeout",
    )
    parser_generate_variants.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_VARIANT_TEMPERATURE,
        help="Sampling temperature for conversational variant generation",
    )
    parser_generate_variants.add_argument(
        "--source-field",
        default="question",
        help="Input field containing the base question",
    )
    parser_generate_variants.add_argument(
        "--target-field",
        default="question_variant",
        help="Output field name for the generated conversational variant",
    )
    parser_generate_variants.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Optional cap on number of instances to process from top of file",
    )
    parser_generate_variants.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing variant fields",
    )
    parser_generate_variants.set_defaults(func=cmd_generate_question_variants)

    parser_redo_flagged = subparsers.add_parser(
        "redo-flagged-questions",
        parents=[common],
        help="Regenerate question text only for rows flagged for question quality issues",
    )
    parser_redo_flagged.add_argument(
        "--instances-in",
        default="data/tasks/in_domain/sql_chains_v3.jsonl",
        help="Input JSONL path (relative to base-dir)",
    )
    parser_redo_flagged.add_argument(
        "--instances-glob",
        default=None,
        help=(
            "Optional glob (relative to base-dir) to process multiple input JSONL files, "
            "for example: data/tasks/chain_instances*_questions.jsonl. "
            "When set, each matched file is rewritten in place."
        ),
    )
    parser_redo_flagged.add_argument(
        "--instances-out",
        default="artifacts/reproduced/tasks/sql_chains_questions_corrected.jsonl",
        help="Output JSONL path (relative to base-dir)",
    )
    parser_redo_flagged.add_argument(
        "--summary-out",
        default="artifacts/reproduced/tasks/flagged_question_regeneration_summary.json",
        help="Output summary JSON path (relative to base-dir)",
    )
    parser_redo_flagged.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama model name",
    )
    parser_redo_flagged.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_redo_flagged.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="Ollama request timeout",
    )
    parser_redo_flagged.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for regenerated base question",
    )
    parser_redo_flagged.add_argument(
        "--flag-field",
        default="question_flagged",
        help="Boolean field name indicating flagged question rows",
    )
    parser_redo_flagged.add_argument(
        "--flag-reason-field",
        default="question_flag_reason",
        help="Optional reason field cleared when flag is cleared",
    )
    parser_redo_flagged.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Optional cap on number of instances to scan from top of file",
    )
    parser_redo_flagged.add_argument(
        "--include-pilot-files",
        action="store_true",
        help="When using --instances-glob, include files whose name contains 'pilot'",
    )
    parser_redo_flagged.add_argument(
        "--keep-flags",
        action="store_true",
        help="Keep flag markers even after successful regeneration",
    )
    parser_redo_flagged.add_argument(
        "--regenerate-variant",
        action="store_true",
        help="Also regenerate conversational variant from the new question",
    )
    parser_redo_flagged.add_argument(
        "--variant-target-field",
        default="question_variant",
        help="Variant field name used when --regenerate-variant is enabled",
    )
    parser_redo_flagged.set_defaults(func=cmd_redo_flagged_questions)

    parser_visualize_embeddings = subparsers.add_parser(
        "visualize-question-embeddings",
        parents=[common],
        help="Plot t-SNE and 2D PCA for question embeddings colored by chain-logic category",
    )
    parser_visualize_embeddings.add_argument(
        "--instances-in",
        nargs="*",
        default=None,
        help="Optional explicit JSONL files to read (relative to base-dir unless absolute)",
    )
    parser_visualize_embeddings.add_argument(
        "--instances-glob",
        default="data/tasks/**/*.jsonl",
        help="Glob used when --instances-in is omitted",
    )
    parser_visualize_embeddings.add_argument(
        "--question-fields",
        nargs="*",
        default=["question", "question_variant"],
        help="Ordered fields to use when extracting question text",
    )
    parser_visualize_embeddings.add_argument(
        "--category-mode",
        choices=["template_id", "logic_chain"],
        default="template_id",
        help="Category labeling mode for coloring points",
    )
    parser_visualize_embeddings.add_argument(
        "--embedding-model",
        default=DEFAULT_OLLAMA_MODEL,
        help="Ollama embedding model",
    )
    parser_visualize_embeddings.add_argument(
        "--base-url",
        default=None,
        help="Optional override for Ollama base URL",
    )
    parser_visualize_embeddings.add_argument(
        "--timeout-seconds",
        type=int,
        default=None,
        help="Optional override for Ollama embedding timeout",
    )
    parser_visualize_embeddings.add_argument(
        "--max-batch-size",
        type=int,
        default=None,
        help="Optional override for Ollama embedding batch size",
    )
    parser_visualize_embeddings.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional cap on number of questions to embed",
    )
    parser_visualize_embeddings.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="Requested t-SNE perplexity (auto-clamped by sample count)",
    )
    parser_visualize_embeddings.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used by t-SNE",
    )
    parser_visualize_embeddings.add_argument(
        "--tsne-out",
        default="artifacts/reproduced/figures/question_embeddings_tsne.png",
        help="Output path for t-SNE PNG",
    )
    parser_visualize_embeddings.add_argument(
        "--pca-out",
        default="artifacts/reproduced/figures/question_embeddings_pca.png",
        help="Output path for PCA PNG",
    )
    parser_visualize_embeddings.add_argument(
        "--summary-out",
        default="artifacts/reproduced/figures/question_embedding_viz_summary.json",
        help="Output path for visualization summary JSON",
    )
    parser_visualize_embeddings.set_defaults(func=cmd_visualize_question_embeddings)

    parser_generate_tool_specs = subparsers.add_parser(
        "generate-tool-specs",
        parents=[common],
        help="Generate tool_specs.json from current SQL tables and Chroma collections",
    )
    parser_generate_tool_specs.add_argument(
        "--output",
        default="src/benchmark/tools/tool_specs.json",
        help="Output path for generated tool specs JSON",
    )
    parser_generate_tool_specs.add_argument(
        "--refresh-descriptions",
        action="store_true",
        help="Regenerate src/benchmark/tools/descriptions.md after writing specs",
    )
    parser_generate_tool_specs.set_defaults(func=cmd_generate_tool_specs)

    parser_web = subparsers.add_parser(
        "serve-web",
        parents=[common],
        help="Run a local Flask web app to inspect SQL/Chroma data",
    )
    parser_web.add_argument("--host", default="127.0.0.1", help="Flask bind host")
    parser_web.add_argument("--port", type=int, default=5000, help="Flask bind port")
    parser_web.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    parser_web.set_defaults(func=cmd_serve_web)

    parser_mcp = subparsers.add_parser(
        "serve-mcp",
        parents=[common],
        help="Run stdio MCP server exposing SQL and Chroma collections as tools",
    )
    parser_mcp.add_argument(
        "--tool-specs",
        default=None,
        help="Optional path to tool_specs.json (defaults to src/benchmark/tools/tool_specs.json)",
    )
    parser_mcp.set_defaults(func=cmd_serve_mcp)

    parser_agent_catalog = subparsers.add_parser(
        "write-agent-tool-catalog",
        parents=[common],
        help="Write simplified per-datasource tool metadata markdown for benchmark agents",
    )
    parser_agent_catalog.add_argument(
        "--output",
        default=None,
        help="Output markdown path (defaults to src/benchmark/agents/tool_catalog.md)",
    )
    parser_agent_catalog.add_argument(
        "--tool-specs",
        default="src/benchmark/tools/tool_specs.json",
        help="Path to tool_specs.json (relative to base-dir)",
    )
    parser_agent_catalog.add_argument(
        "--tasks-dir",
        default="data/tasks",
        help="Directory containing QA JSONL files used for datasource usage counts",
    )
    parser_agent_catalog.add_argument(
        "--include-pilot-usage",
        action="store_true",
        help="Include pilot QA files when computing datasource usage",
    )
    parser_agent_catalog.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Max rows/hits per tool call (documented in the markdown catalog)",
    )
    parser_agent_catalog.set_defaults(func=cmd_write_agent_tool_catalog)

    parser_agent_context = subparsers.add_parser(
        "write-agent-context",
        parents=[common],
        help="Write full single/supervisor agent context (prompts, guidelines, and active tools)",
    )
    parser_agent_context.add_argument(
        "--output-md",
        default=None,
        help="Output markdown path (defaults to src/benchmark/agents/agent_context.md)",
    )
    parser_agent_context.add_argument(
        "--output-json",
        default=None,
        help="Output JSON path (defaults to src/benchmark/agents/agent_context.json)",
    )
    parser_agent_context.add_argument(
        "--tool-specs",
        default="src/benchmark/tools/tool_specs.json",
        help="Path to tool_specs.json (relative to base-dir)",
    )
    parser_agent_context.add_argument(
        "--tasks-dir",
        default="data/tasks",
        help="Directory containing QA JSONL files used for datasource usage counts",
    )
    parser_agent_context.add_argument(
        "--include-pilot-usage",
        action="store_true",
        help="Include pilot QA files when computing datasource usage",
    )
    parser_agent_context.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Max rows/hits per tool call documented in the exported context",
    )
    parser_agent_context.set_defaults(func=cmd_write_agent_context)

    parser_run_agent = subparsers.add_parser(
        "run-agent",
        parents=[common],
        help="Run benchmark QA question with LangGraph single-agent or supervisor setting and save JSON run log",
    )
    parser_run_agent.add_argument(
        "--setting",
        choices=["single", "supervisor"],
        default="single",
        help="Agent setting to run",
    )
    parser_run_agent.add_argument(
        "--model",
        default="qwen3.5:9b",
        help="Ollama chat model name",
    )
    parser_run_agent.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_run_agent.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Chat model temperature",
    )
    parser_run_agent.add_argument(
        "--question",
        default=None,
        help="Question text. If omitted, question is loaded from --instance-id",
    )
    parser_run_agent.add_argument(
        "--instance-id",
        default=None,
        help="Optional QA instance id to attach expected metadata and auto-load question",
    )
    parser_run_agent.add_argument(
        "--source-file",
        default=None,
        help="Optional explicit QA JSONL source file for --instance-id lookup",
    )
    parser_run_agent.add_argument(
        "--tasks-dir",
        default="data/tasks",
        help="Directory containing QA JSONL files",
    )
    parser_run_agent.add_argument(
        "--include-pilot-instances",
        action="store_true",
        help="Include pilot files when searching for --instance-id",
    )
    parser_run_agent.add_argument(
        "--include-pilot-usage",
        action="store_true",
        help="Include pilot files when computing active tool usage",
    )
    parser_run_agent.add_argument(
        "--prefer-variant",
        action="store_true",
        help="When loading from --instance-id, prefer question_variant if available",
    )
    parser_run_agent.add_argument(
        "--tool-specs",
        default="src/benchmark/tools/tool_specs.json",
        help="Path to tool_specs.json (relative to base-dir)",
    )
    parser_run_agent.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Max rows/hits per tool call",
    )
    parser_run_agent.add_argument(
        "--log-root",
        default="artifacts/reproduced/runs",
        help="Scratch run-log root (relative to base-dir). Frozen release logs under logs/train and logs/test are never overwritten.",
    )
    parser_run_agent.add_argument(
        "--write-tool-md",
        action="store_true",
        help="Also write simplified tool markdown for active tools used by the run",
    )
    parser_run_agent.add_argument(
        "--tool-md-out",
        default=None,
        help="Output path for tool markdown when --write-tool-md is enabled",
    )
    parser_run_agent.set_defaults(func=cmd_run_agent)

    parser_judge_run = subparsers.add_parser(
        "judge-run",
        parents=[common],
        help="Judge a single agent run log against expected logic chain and expected final answer",
    )
    parser_judge_run.add_argument(
        "--run-log",
        required=True,
        help="Path to one run_*.json log file (relative to base-dir)",
    )
    parser_judge_run.add_argument(
        "--output",
        default=None,
        help="Output JSON path (defaults to <run-log>.judge.json)",
    )
    parser_judge_run.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama judge model name",
    )
    parser_judge_run.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_judge_run.add_argument(
        "--timeout-seconds",
        type=int,
        default=180,
        help="Judge request timeout",
    )
    parser_judge_run.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Judge temperature",
    )
    parser_judge_run.set_defaults(func=cmd_judge_run)

    parser_judge_runs = subparsers.add_parser(
        "judge-runs",
        parents=[common],
        help="Judge multiple run logs under a folder and write one summary JSON",
    )
    parser_judge_runs.add_argument(
        "--logs-root",
        default="logs",
        help="Folder containing run logs",
    )
    parser_judge_runs.add_argument(
        "--pattern",
        default="run_*.json",
        help="Filename pattern for run logs (recursive)",
    )
    parser_judge_runs.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional cap on number of run logs to judge",
    )
    parser_judge_runs.add_argument(
        "--output",
        default=None,
        help="Output summary JSON path (defaults to <logs-root>/judge_summary.json)",
    )
    parser_judge_runs.add_argument(
        "--model",
        default="qwen3:8b",
        help="Ollama judge model name",
    )
    parser_judge_runs.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL",
    )
    parser_judge_runs.add_argument(
        "--timeout-seconds",
        type=int,
        default=180,
        help="Judge request timeout",
    )
    parser_judge_runs.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Judge temperature",
    )
    parser_judge_runs.set_defaults(func=cmd_judge_runs)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
