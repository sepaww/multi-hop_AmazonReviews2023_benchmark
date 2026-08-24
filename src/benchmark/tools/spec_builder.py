from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import SQLAlchemyError

from benchmark.config import get_sql_url, resolve_path
from benchmark.db.models import CATEGORY_CODES
from benchmark.rag.chroma_client import create_persistent_client
from benchmark.rag.collections import DOCUMENT_METADATA_KEYS

DEFAULT_SCHEMA_VERSION = "2.0"

_SQL_CONTEXT: dict[str, str] = {
    "brands": "Brand entity lookup (brand_id, brand_name).",
    "sellers": "Seller entity lookup (seller_id, seller_name, region).",
    "users": "User entity lookup (user_id, user_handle, region, created_at).",
    "product_master": "Canonical product registry (product_id, canonical_name, brand_id).",
    "product_aliases": "Alternative alias mapping to canonical product/brand/seller entities.",
    "catalog_electronics": "Electronics catalog attributes (category_path, category_rank, title_in_category).",
    "catalog_home_kitchen": "Home & Kitchen catalog attributes (category_path, category_rank, title_in_category).",
    "catalog_office_products": "Office Products catalog attributes (category_path, category_rank, title_in_category).",
    "reviews_electronics": "Structured Electronics reviews (review_id, product_id, user_id, rating, summary, timestamps).",
    "reviews_home_kitchen": "Structured Home & Kitchen reviews (review_id, product_id, user_id, rating, summary, timestamps).",
    "reviews_office_products": "Structured Office Products reviews (review_id, product_id, user_id, rating, summary, timestamps).",
    "offers_electronics": "Electronics offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).",
    "offers_home_kitchen": "Home & Kitchen offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).",
    "offers_office_products": "Office Products offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).",
}

_CHROMA_CONTEXT_BY_SUFFIX: dict[str, str] = {
    "product_descriptions": "Semantic/metadata retrieval over long-form product description documents across categories.",
    "long_reviews": (
        "Semantic/metadata retrieval over oversized review texts from all categories; "
        "complements category-specific structured SQL review tables."
    ),
    "policy_docs": "Semantic/metadata retrieval over policy-style documents (returns, shipping, warranty).",
    "faq_general": "Semantic/metadata retrieval over FAQ support documents.",
    "marketing_blurbs": "Semantic/metadata retrieval over short marketing copy snippets.",
    "promo_blog_posts": "Semantic/metadata retrieval over promotional blog-style long-form documents.",
}


def _safe_tool_suffix(name: str) -> str:
    chars: list[str] = []
    for ch in str(name):
        if ch.isalnum() or ch == "_":
            chars.append(ch.lower())
        else:
            chars.append("_")
    return "".join(chars).strip("_")


def _category_from_sql_table(table_name: str) -> str | None:
    for prefix in ("catalog_", "reviews_", "offers_"):
        if table_name.startswith(prefix):
            suffix = table_name[len(prefix) :]
            if suffix in CATEGORY_CODES:
                return suffix
    return None


def _json_type_for_sql(sql_type: Any) -> str:
    type_name = str(sql_type).upper()
    if "INT" in type_name:
        return "integer"
    if any(token in type_name for token in ("FLOAT", "REAL", "NUMERIC", "DECIMAL", "DOUBLE")):
        return "number"
    if "BOOL" in type_name:
        return "boolean"
    return "string"


def _sql_input_schema(columns: list[dict[str, Any]]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    text_cols: list[str] = []
    col_names: list[str] = []

    for col in columns:
        name = str(col["name"])
        col_names.append(name)
        json_type = _json_type_for_sql(col.get("type"))
        if json_type == "string":
            text_cols.append(name)
        type_value: Any = [json_type, "null"] if bool(col.get("nullable", True)) else json_type
        props[name] = {
            "type": type_value,
            "description": f"Exact-match filter for column '{name}'.",
        }

    contains_props = {
        name: {"type": "string", "description": f"Case-insensitive substring filter for '{name}'."}
        for name in text_cols
    }
    props["contains"] = {
        "type": "object",
        "properties": contains_props,
        "additionalProperties": False,
        "description": "Optional text contains filters for string columns.",
    }
    props["columns"] = {
        "type": "array",
        "items": {"type": "string", "enum": col_names},
        "description": "Optional subset of columns to return.",
    }
    props["order_by"] = {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "column": {"type": "string", "enum": col_names},
                "direction": {"type": "string", "enum": ["asc", "desc"]},
            },
            "required": ["column"],
        },
        "description": "Optional sort order specification.",
    }
    props["limit"] = {"type": "integer", "minimum": 1, "maximum": 200, "default": 20}
    props["offset"] = {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0}

    return {"type": "object", "properties": props, "additionalProperties": False}


def _sql_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "source": {"type": "string"},
            "table": {"type": "string"},
            "selected_columns": {"type": "array", "items": {"type": "string"}},
            "limit": {"type": "integer"},
            "offset": {"type": "integer"},
            "total_rows": {"type": "integer"},
            "rows": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["source", "table", "total_rows", "rows"],
        "additionalProperties": True,
    }


def _chroma_input_schema() -> dict[str, Any]:
    props: dict[str, Any] = {
        "query_text": {"type": "string", "description": "Semantic query text."},
        "keyword": {"type": "string", "description": "Optional keyword substring match in document text."},
        "metadata_filters": {
            "type": "object",
            "additionalProperties": True,
            "description": "Optional exact-match metadata filters.",
        },
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
        "offset": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0},
    }
    for key in DOCUMENT_METADATA_KEYS:
        props[key] = {
            "type": ["string", "number", "integer", "boolean", "null"],
            "description": f"Optional top-level metadata filter for '{key}'.",
        }
    return {"type": "object", "properties": props, "additionalProperties": False}


def _chroma_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "source": {"type": "string"},
            "collection": {"type": "string"},
            "mode": {"type": "string"},
            "query_text": {"type": ["string", "null"]},
            "keyword": {"type": ["string", "null"]},
            "limit": {"type": "integer"},
            "offset": {"type": "integer"},
            "total_docs": {"type": "integer"},
            "hits": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["source", "collection", "mode", "total_docs", "hits"],
        "additionalProperties": True,
    }


def _sql_description_for_table(table_name: str) -> str:
    return _SQL_CONTEXT.get(table_name, f"Query structured rows from SQL table '{table_name}'.")


def _chroma_description_for_collection(collection_name: str) -> str:
    for suffix, text in _CHROMA_CONTEXT_BY_SUFFIX.items():
        if collection_name.endswith(suffix):
            return text
    return f"Search Chroma collection '{collection_name}' by semantic query and metadata filters."


def build_tool_specs_bundle(*, config: dict[str, Any], base_dir: str | Path) -> dict[str, Any]:
    root = Path(base_dir).resolve()
    tools: list[dict[str, Any]] = []

    sql_url = get_sql_url(config, root)
    engine = create_engine(sql_url, future=True)
    inspector = inspect(engine)
    table_names = sorted(inspector.get_table_names())

    for table_name in table_names:
        columns = inspector.get_columns(table_name)
        tools.append(
            {
                "tool_name": f"sql_{_safe_tool_suffix(table_name)}_lookup",
                "expert_name": f"Sql{''.join(part.capitalize() for part in table_name.split('_'))}Tool",
                "backend": "sql",
                "category_code": _category_from_sql_table(table_name),
                "source_name": table_name,
                "input_schema": _sql_input_schema(columns),
                "output_schema": _sql_output_schema(),
                "description": _sql_description_for_table(table_name),
            }
        )

    chroma_cfg = config.get("chroma", {})
    chroma_dir = resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), root)
    if chroma_dir.exists():
        try:
            client = create_persistent_client(chroma_dir)
            for item in sorted(client.list_collections(), key=lambda v: str(v if isinstance(v, str) else v.name)):
                name = item if isinstance(item, str) else str(item.name)
                tools.append(
                    {
                        "tool_name": f"chroma_{_safe_tool_suffix(name)}_search",
                        "expert_name": f"Chroma{''.join(part.capitalize() for part in _safe_tool_suffix(name).split('_'))}Tool",
                        "backend": "chroma",
                        "category_code": None,
                        "source_name": name,
                        "input_schema": _chroma_input_schema(),
                        "output_schema": _chroma_output_schema(),
                        "description": _chroma_description_for_collection(name),
                    }
                )
        except Exception as exc:
            raise RuntimeError(f"Failed to inspect Chroma collections for tool-spec generation: {exc}") from exc

    if not tools:
        raise RuntimeError("No tools discovered. Ensure SQL DB and/or Chroma collections are initialized.")

    tools.sort(key=lambda row: (str(row["backend"]), str(row["tool_name"])))
    return {"schema_version": DEFAULT_SCHEMA_VERSION, "tools": tools}


def write_tool_specs_bundle(path: str | Path, bundle: dict[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
