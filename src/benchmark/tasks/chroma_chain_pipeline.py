from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from benchmark.db.models import CATEGORY_CODES

ChromaTemplateBuilder = Callable[[Connection, dict[str, Any], str], dict[str, Any] | None]


@dataclass(frozen=True)
class ChromaChainTemplate:
    template_id: str
    title: str
    group: str
    hop_count: int
    description: str
    collection_name: str
    tables: list[str]
    start_fields: list[str]
    answer_fields: list[str]
    builder: ChromaTemplateBuilder


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _reviews_table(category_code: str) -> str:
    if category_code not in CATEGORY_CODES:
        raise ValueError(f"Invalid category code: {category_code}")
    return f"reviews_{category_code}"


def _offers_table(category_code: str) -> str:
    if category_code not in CATEGORY_CODES:
        raise ValueError(f"Invalid category code: {category_code}")
    return f"offers_{category_code}"


def _catalog_table(category_code: str) -> str:
    if category_code not in CATEGORY_CODES:
        raise ValueError(f"Invalid category code: {category_code}")
    return f"catalog_{category_code}"


def _row(conn: Connection, sql: str, params: Mapping[str, Any] | None = None) -> Mapping[str, Any] | None:
    return conn.execute(text(sql), params or {}).mappings().first()


def _step(step_id: str, table: str, action: str, inputs: Mapping[str, Any], outputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "table": table,
        "action": action,
        "inputs": dict(inputs),
        "outputs": dict(outputs),
    }


def _snippet(raw_text: str, *, marker: str | None = None, max_chars: int = 190) -> str:
    text = str(raw_text or "").strip()
    if not text:
        return ""
    if marker:
        idx = text.lower().find(marker.lower())
        if idx >= 0:
            text = text[idx + len(marker) :]
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "..."
    return text


def _meta_str(metadata: Mapping[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if value is None:
        return None
    text_value = str(value).strip()
    return text_value or None


def _collection_item(collection: Any, offset: int) -> dict[str, Any] | None:
    payload = collection.get(limit=1, offset=int(offset), include=["documents", "metadatas"])
    ids = payload.get("ids") or []
    if not ids:
        return None
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    document = documents[0] if documents else ""
    metadata = metadatas[0] if metadatas else {}
    return {
        "id": str(ids[0]),
        "document": str(document or ""),
        "metadata": metadata if isinstance(metadata, dict) else {},
    }


def _description_quote(doc: dict[str, Any]) -> str:
    description_quote = _snippet(str(doc.get("document") or ""), marker="Description:")
    if not description_quote:
        description_quote = _snippet(str(doc.get("document") or ""), marker="Features:")
    return description_quote


def _brand_name_or_unknown(conn: Connection, brand_id: str | None) -> str:
    if not brand_id:
        return "unknown_brand"
    brand = _row(
        conn,
        """
        SELECT brand_name
        FROM brands
        WHERE brand_id = :brand_id
        """,
        {"brand_id": brand_id},
    )
    if not brand or not brand.get("brand_name"):
        return "unknown_brand"
    return str(brand["brand_name"])


def _build_cr_mh2_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    user_id = _meta_str(metadata, "user_id")
    if category_code not in CATEGORY_CODES or not product_id or not user_id:
        return None

    offers = _offers_table(category_code)
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC
        LIMIT 1
        """,
        {"product_id": product_id},
    )
    if not latest_offer:
        return None

    review_quote = _snippet(str(doc.get("document") or ""), marker="Review Text:")
    if not review_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "review_quote": review_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search review quote -> product_id,user_id",
                {"review_quote": review_quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id, "user_id": user_id},
            ),
            _step(
                "s2",
                offers,
                "latest offer by product_id",
                {"product_id": product_id},
                {
                    "offer_id": latest_offer["offer_id"],
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
        ],
        "final_answer": {
            "product_id": product_id,
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, offers],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_pd_mh2_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    source_product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES:
        return None

    offers = _offers_table(category_code)
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, product_id, seller_id, price, currency
        FROM {offers}
        ORDER BY captured_at DESC
        LIMIT 1
        """
    )
    if not latest_offer:
        return None

    description_quote = _description_quote(doc)
    if not description_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "description_quote": description_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search description quote -> category_code and source product metadata",
                {"description_quote": description_quote, "category_code": category_code},
                {"doc_id": doc["id"], "category_code": category_code, "source_product_id": source_product_id},
            ),
            _step(
                "s2",
                offers,
                "latest offer in category",
                {"category_code": category_code},
                {
                    "offer_id": latest_offer["offer_id"],
                    "product_id": latest_offer["product_id"],
                    "seller_id": latest_offer["seller_id"],
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
        ],
        "final_answer": {
            "source_product_id": source_product_id,
            "product_id": latest_offer["product_id"],
            "seller_id": latest_offer["seller_id"],
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, offers],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_pd_mh3_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    source_product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES:
        return None

    offers = _offers_table(category_code)
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, product_id, price, currency
        FROM {offers}
        ORDER BY captured_at DESC
        LIMIT 1
        """
    )
    if not latest_offer:
        return None

    product_id = str(latest_offer["product_id"])
    product = _row(
        conn,
        """
        SELECT pm.canonical_name, pm.brand_id, COALESCE(b.brand_name, 'unknown_brand') AS brand_name
        FROM product_master pm
        LEFT JOIN brands b ON b.brand_id = pm.brand_id
        WHERE pm.product_id = :product_id
        """,
        {"product_id": product_id},
    )
    if not product:
        return None

    brand_id = str(product["brand_id"]) if product.get("brand_id") else None
    brand_name = str(product["brand_name"] or "unknown_brand")

    description_quote = _description_quote(doc)
    if not description_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "description_quote": description_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search description quote -> category_code and source product metadata",
                {"description_quote": description_quote, "category_code": category_code},
                {"doc_id": doc["id"], "category_code": category_code, "source_product_id": source_product_id},
            ),
            _step(
                "s2",
                offers,
                "latest offer in category -> product_id",
                {"category_code": category_code},
                {
                    "offer_id": latest_offer["offer_id"],
                    "product_id": product_id,
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
            _step(
                "s3",
                "product_master",
                "resolve product_id -> canonical_name,brand_name (brand join fallback unknown_brand)",
                {"product_id": product_id},
                {"canonical_name": product["canonical_name"], "brand_id": brand_id, "brand_name": brand_name},
            ),
        ],
        "final_answer": {
            "source_product_id": source_product_id,
            "product_id": product_id,
            "canonical_name": product["canonical_name"],
            "brand_name": brand_name,
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, offers, "product_master", "brands"],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_pd_mh4_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    source_product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES:
        return None

    offers = _offers_table(category_code)
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, product_id, seller_id, price, currency
        FROM {offers}
        ORDER BY captured_at DESC
        LIMIT 1
        """
    )
    if not latest_offer:
        return None

    product_id = str(latest_offer["product_id"])
    product = _row(
        conn,
        """
        SELECT pm.canonical_name, pm.brand_id, COALESCE(b.brand_name, 'unknown_brand') AS brand_name
        FROM product_master pm
        LEFT JOIN brands b ON b.brand_id = pm.brand_id
        WHERE pm.product_id = :product_id
        """,
        {"product_id": product_id},
    )
    if not product:
        return None

    brand_id = str(product["brand_id"]) if product.get("brand_id") else None

    seller = _row(
        conn,
        """
        SELECT seller_name
        FROM sellers
        WHERE seller_id = :seller_id
        """,
        {"seller_id": latest_offer["seller_id"]},
    )
    if not seller:
        return None

    description_quote = _description_quote(doc)
    if not description_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "description_quote": description_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search description quote -> category_code and source product metadata",
                {"description_quote": description_quote, "category_code": category_code},
                {"doc_id": doc["id"], "category_code": category_code, "source_product_id": source_product_id},
            ),
            _step(
                "s2",
                offers,
                "latest offer in category",
                {"category_code": category_code},
                {
                    "offer_id": latest_offer["offer_id"],
                    "product_id": product_id,
                    "seller_id": latest_offer["seller_id"],
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
            _step(
                "s3",
                "product_master",
                "resolve product_id -> canonical_name,brand_name (brand join fallback unknown_brand)",
                {"product_id": product_id},
                {
                    "canonical_name": product["canonical_name"],
                    "brand_id": brand_id,
                    "brand_name": str(product["brand_name"] or "unknown_brand"),
                },
            ),
            _step(
                "s4",
                "sellers",
                "resolve seller_id -> seller_name",
                {"seller_id": latest_offer["seller_id"]},
                {"seller_name": seller["seller_name"]},
            ),
        ],
        "final_answer": {
            "source_product_id": source_product_id,
            "product_id": product_id,
            "canonical_name": product["canonical_name"],
            "brand_name": str(product["brand_name"] or "unknown_brand"),
            "seller_name": seller["seller_name"],
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, offers, "product_master", "brands", "sellers"],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_pd_mh5_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    source_product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES:
        return None

    offers = _offers_table(category_code)
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, product_id, seller_id, price, currency
        FROM {offers}
        ORDER BY captured_at DESC
        LIMIT 1
        """
    )
    if not latest_offer:
        return None

    product_id = str(latest_offer["product_id"])
    product = _row(
        conn,
        """
        SELECT canonical_name, brand_id
        FROM product_master
        WHERE product_id = :product_id
        """,
        {"product_id": product_id},
    )
    if not product:
        return None

    brand_id = str(product["brand_id"]) if product.get("brand_id") else None
    brand_name = _brand_name_or_unknown(conn, brand_id)

    seller = _row(
        conn,
        """
        SELECT seller_name, region
        FROM sellers
        WHERE seller_id = :seller_id
        """,
        {"seller_id": latest_offer["seller_id"]},
    )
    if not seller:
        return None

    description_quote = _description_quote(doc)
    if not description_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "description_quote": description_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search description quote -> category_code and source product metadata",
                {"description_quote": description_quote, "category_code": category_code},
                {"doc_id": doc["id"], "category_code": category_code, "source_product_id": source_product_id},
            ),
            _step(
                "s2",
                offers,
                "latest offer in category",
                {"category_code": category_code},
                {
                    "offer_id": latest_offer["offer_id"],
                    "product_id": product_id,
                    "seller_id": latest_offer["seller_id"],
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
            _step(
                "s3",
                "product_master",
                "resolve product_id -> canonical_name,brand_id",
                {"product_id": product_id},
                {"canonical_name": product["canonical_name"], "brand_id": brand_id},
            ),
            _step(
                "s4",
                "brands",
                "resolve brand_id -> brand_name (fallback unknown_brand if missing)",
                {"brand_id": brand_id},
                {"brand_name": brand_name},
            ),
            _step(
                "s5",
                "sellers",
                "resolve seller_id -> seller_name,region",
                {"seller_id": latest_offer["seller_id"]},
                {"seller_name": seller["seller_name"], "region": seller["region"]},
            ),
        ],
        "final_answer": {
            "source_product_id": source_product_id,
            "product_id": product_id,
            "canonical_name": product["canonical_name"],
            "brand_name": brand_name,
            "seller_name": seller["seller_name"],
            "region": seller["region"],
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, "product_master", "brands", offers, "sellers"],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_rv_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    _ = conn
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    user_id = _meta_str(metadata, "user_id")
    if category_code not in CATEGORY_CODES or not product_id or not user_id:
        return None

    review_quote = _snippet(str(doc.get("document") or ""), marker="Review Text:")
    if not review_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "review_quote": review_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search review quote -> review doc metadata",
                {"review_quote": review_quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id, "user_id": user_id},
            )
        ],
        "final_answer": {
            "doc_id": doc["id"],
            "product_id": product_id,
            "user_id": user_id,
        },
        "tables_used": [collection_name],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_pd_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    _ = conn
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES or not product_id:
        return None

    description_quote = _description_quote(doc)
    if not description_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "description_quote": description_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search description quote -> product metadata",
                {"description_quote": description_quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id},
            )
        ],
        "final_answer": {
            "doc_id": doc["id"],
            "product_id": product_id,
        },
        "tables_used": [collection_name],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_mh3_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES or not product_id:
        return None

    product = _row(
        conn,
        """
        SELECT canonical_name, brand_id
        FROM product_master
        WHERE product_id = :product_id
        """,
        {"product_id": product_id},
    )
    if not product or not product.get("brand_id"):
        return None

    brand = _row(
        conn,
        """
        SELECT brand_name
        FROM brands
        WHERE brand_id = :brand_id
        """,
        {"brand_id": product["brand_id"]},
    )
    if not brand:
        return None

    review_quote = _snippet(str(doc.get("document") or ""), marker="Review Text:")
    if not review_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "review_quote": review_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search review quote -> product_id",
                {"review_quote": review_quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id},
            ),
            _step(
                "s2",
                "product_master",
                "resolve product_id -> canonical_name,brand_id",
                {"product_id": product_id},
                {"canonical_name": product["canonical_name"], "brand_id": product["brand_id"]},
            ),
            _step(
                "s3",
                "brands",
                "resolve brand_id -> brand_name",
                {"brand_id": product["brand_id"]},
                {"brand_name": brand["brand_name"]},
            ),
        ],
        "final_answer": {
            "product_id": product_id,
            "canonical_name": product["canonical_name"],
            "brand_name": brand["brand_name"],
        },
        "tables_used": [collection_name, "product_master", "brands"],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_mh3_02(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    if category_code not in CATEGORY_CODES or not product_id:
        return None

    catalog = _catalog_table(category_code)
    offers = _offers_table(category_code)

    category_row = _row(
        conn,
        f"""
        SELECT title_in_category, category_path
        FROM {catalog}
        WHERE product_id = :product_id
        LIMIT 1
        """,
        {"product_id": product_id},
    )
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC
        LIMIT 1
        """,
        {"product_id": product_id},
    )
    if not category_row or not latest_offer:
        return None

    description_quote = _description_quote(doc)
    if not description_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "description_quote": description_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search description quote -> product_id",
                {"description_quote": description_quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id},
            ),
            _step(
                "s2",
                catalog,
                "lookup category title/path by product_id",
                {"product_id": product_id},
                {
                    "title_in_category": category_row["title_in_category"],
                    "category_path": category_row["category_path"],
                },
            ),
            _step(
                "s3",
                offers,
                "latest offer by product_id",
                {"product_id": product_id},
                {
                    "offer_id": latest_offer["offer_id"],
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
        ],
        "final_answer": {
            "title_in_category": category_row["title_in_category"],
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, catalog, offers],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_mh4_01(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    user_id = _meta_str(metadata, "user_id")
    if category_code not in CATEGORY_CODES or not product_id or not user_id:
        return None

    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    user = _row(
        conn,
        """
        SELECT user_handle
        FROM users
        WHERE user_id = :user_id
        """,
        {"user_id": user_id},
    )
    review = _row(
        conn,
        f"""
        SELECT review_id, rating
        FROM {reviews}
        WHERE user_id = :user_id
          AND product_id = :product_id
        ORDER BY created_at DESC
        LIMIT 1
        """,
        {"user_id": user_id, "product_id": product_id},
    )
    latest_offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC
        LIMIT 1
        """,
        {"product_id": product_id},
    )
    if not user or not review or not latest_offer:
        return None

    review_quote = _snippet(str(doc.get("document") or ""), marker="Review Text:")
    if not review_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "review_quote": review_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search review quote -> product_id,user_id",
                {"review_quote": review_quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id, "user_id": user_id},
            ),
            _step(
                "s2",
                "users",
                "resolve user_id -> user_handle",
                {"user_id": user_id},
                {"user_handle": user["user_handle"]},
            ),
            _step(
                "s3",
                reviews,
                "latest review by user_id+product_id",
                {"user_id": user_id, "product_id": product_id},
                {"review_id": review["review_id"], "rating": int(review["rating"])},
            ),
            _step(
                "s4",
                offers,
                "latest offer by product_id",
                {"product_id": product_id},
                {
                    "offer_id": latest_offer["offer_id"],
                    "price": float(latest_offer["price"]),
                    "currency": latest_offer["currency"],
                },
            ),
        ],
        "final_answer": {
            "user_handle": user["user_handle"],
            "rating": int(review["rating"]),
            "price": float(latest_offer["price"]),
            "currency": latest_offer["currency"],
        },
        "tables_used": [collection_name, "users", reviews, offers],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def _build_cr_mh4_02(conn: Connection, doc: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    metadata = doc.get("metadata", {})
    if not isinstance(metadata, dict):
        return None
    category_code = _meta_str(metadata, "category_code")
    product_id = _meta_str(metadata, "product_id")
    seller_id = _meta_str(metadata, "seller_id")
    if category_code not in CATEGORY_CODES or not product_id or not seller_id:
        return None

    offers = _offers_table(category_code)
    seller = _row(
        conn,
        """
        SELECT seller_name
        FROM sellers
        WHERE seller_id = :seller_id
        """,
        {"seller_id": seller_id},
    )
    offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE seller_id = :seller_id
          AND product_id = :product_id
        ORDER BY captured_at DESC
        LIMIT 1
        """,
        {"seller_id": seller_id, "product_id": product_id},
    )
    product = _row(
        conn,
        """
        SELECT canonical_name
        FROM product_master
        WHERE product_id = :product_id
        """,
        {"product_id": product_id},
    )
    if not seller or not offer or not product:
        return None

    policy_quote = _snippet(str(doc.get("document") or ""), marker="Policy Notes:")
    if not policy_quote:
        policy_quote = _snippet(str(doc.get("document") or ""))
    if not policy_quote:
        return None

    return {
        "category_code": category_code,
        "start_inputs": {
            "policy_quote": policy_quote,
            "category_code": category_code,
        },
        "logic_chain": [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search policy quote -> seller_id,product_id",
                {"policy_quote": policy_quote, "category_code": category_code},
                {"doc_id": doc["id"], "seller_id": seller_id, "product_id": product_id},
            ),
            _step(
                "s2",
                "sellers",
                "resolve seller_id -> seller_name",
                {"seller_id": seller_id},
                {"seller_name": seller["seller_name"]},
            ),
            _step(
                "s3",
                offers,
                "latest offer by seller_id+product_id",
                {"seller_id": seller_id, "product_id": product_id},
                {
                    "offer_id": offer["offer_id"],
                    "price": float(offer["price"]),
                    "currency": offer["currency"],
                },
            ),
            _step(
                "s4",
                "product_master",
                "resolve product_id -> canonical_name",
                {"product_id": product_id},
                {"canonical_name": product["canonical_name"]},
            ),
        ],
        "final_answer": {
            "seller_name": seller["seller_name"],
            "canonical_name": product["canonical_name"],
            "price": float(offer["price"]),
            "currency": offer["currency"],
        },
        "tables_used": [collection_name, "sellers", offers, "product_master"],
        "rag_context": {
            "collection": collection_name,
            "doc_id": doc["id"],
            "doc_type": _meta_str(metadata, "doc_type"),
        },
    }


def build_chroma_chain_templates(
    *,
    collection_prefix: str,
    review_only: bool = False,
) -> list[ChromaChainTemplate]:
    long_reviews = f"{collection_prefix}long_reviews"
    product_descriptions = f"{collection_prefix}product_descriptions"
    policy_docs = f"{collection_prefix}policy_docs"
    templates = [
        ChromaChainTemplate(
            template_id="cr_rv_01",
            title="Review Quote -> Review Doc Match",
            group="chroma_single_hop",
            hop_count=1,
            description="Find the exact long-review chunk from a distinctive review quote.",
            collection_name=long_reviews,
            tables=[long_reviews],
            start_fields=["review_quote", "category_code"],
            answer_fields=["doc_id", "product_id", "user_id"],
            builder=_build_cr_rv_01,
        ),
        ChromaChainTemplate(
            template_id="cr_pd_01",
            title="Description Quote -> Product Doc Match",
            group="chroma_single_hop",
            hop_count=1,
            description="Find the exact product-description chunk from a distinctive description quote.",
            collection_name=product_descriptions,
            tables=[product_descriptions],
            start_fields=["description_quote", "category_code"],
            answer_fields=["doc_id", "product_id"],
            builder=_build_cr_pd_01,
        ),
        ChromaChainTemplate(
            template_id="cr_mh2_01",
            title="Review Quote -> Latest Product Offer",
            group="multi_hop",
            hop_count=2,
            description="Resolve review quote in Chroma long reviews, then fetch latest offer by product.",
            collection_name=long_reviews,
            tables=[long_reviews, "offers_{category}"],
            start_fields=["review_quote", "category_code"],
            answer_fields=["product_id", "price", "currency"],
            builder=_build_cr_mh2_01,
        ),
        ChromaChainTemplate(
            template_id="cr_pd_mh2_01",
            title="Description Quote -> Latest Product Offer",
            group="multi_hop",
            hop_count=2,
            description="Resolve description quote in Chroma product descriptions, then fetch latest offer by product.",
            collection_name=product_descriptions,
            tables=[product_descriptions, "offers_{category}"],
            start_fields=["description_quote", "category_code"],
            answer_fields=["product_id", "seller_id", "price", "currency"],
            builder=_build_cr_pd_mh2_01,
        ),
        ChromaChainTemplate(
            template_id="cr_mh3_01",
            title="Review Quote -> Product -> Brand",
            group="multi_hop",
            hop_count=3,
            description="Resolve review quote in Chroma long reviews, then resolve product and brand in SQL.",
            collection_name=long_reviews,
            tables=[long_reviews, "product_master", "brands"],
            start_fields=["review_quote", "category_code"],
            answer_fields=["product_id", "canonical_name", "brand_name"],
            builder=_build_cr_mh3_01,
        ),
        ChromaChainTemplate(
            template_id="cr_mh3_02",
            title="Description Quote -> Category Title + Price",
            group="multi_hop",
            hop_count=3,
            description="Resolve description quote in Chroma product descriptions, then fetch SQL catalog and latest offer.",
            collection_name=product_descriptions,
            tables=[product_descriptions, "catalog_{category}", "offers_{category}"],
            start_fields=["description_quote", "category_code"],
            answer_fields=["title_in_category", "price", "currency"],
            builder=_build_cr_mh3_02,
        ),
        ChromaChainTemplate(
            template_id="cr_pd_mh3_01",
            title="Description Quote -> Product -> Brand",
            group="multi_hop",
            hop_count=3,
            description="Resolve description quote in Chroma, then resolve latest category offer product and brand in SQL.",
            collection_name=product_descriptions,
            tables=[product_descriptions, "offers_{category}", "product_master", "brands"],
            start_fields=["description_quote", "category_code"],
            answer_fields=["canonical_name", "brand_name", "price", "currency"],
            builder=_build_cr_pd_mh3_01,
        ),
        ChromaChainTemplate(
            template_id="cr_mh4_01",
            title="Review Quote -> User Rating + Price",
            group="multi_hop",
            hop_count=4,
            description="Resolve review quote in Chroma, then resolve user/rating/offer in SQL.",
            collection_name=long_reviews,
            tables=[long_reviews, "users", "reviews_{category}", "offers_{category}"],
            start_fields=["review_quote", "category_code"],
            answer_fields=["user_handle", "rating", "price", "currency"],
            builder=_build_cr_mh4_01,
        ),
        ChromaChainTemplate(
            template_id="cr_mh4_02",
            title="Policy Quote -> Seller + Product Price",
            group="multi_hop",
            hop_count=4,
            description="Resolve policy quote in Chroma policy docs, then resolve seller, offer, and product in SQL.",
            collection_name=policy_docs,
            tables=[policy_docs, "sellers", "offers_{category}", "product_master"],
            start_fields=["policy_quote", "category_code"],
            answer_fields=["seller_name", "canonical_name", "price", "currency"],
            builder=_build_cr_mh4_02,
        ),
        ChromaChainTemplate(
            template_id="cr_pd_mh4_01",
            title="Description Quote -> Product Brand Seller Price",
            group="multi_hop",
            hop_count=4,
            description="Resolve description quote in Chroma, then resolve latest category offer product, brand, and seller in SQL.",
            collection_name=product_descriptions,
            tables=[product_descriptions, "offers_{category}", "product_master", "brands", "sellers"],
            start_fields=["description_quote", "category_code"],
            answer_fields=["canonical_name", "brand_name", "seller_name", "price", "currency"],
            builder=_build_cr_pd_mh4_01,
        ),
        ChromaChainTemplate(
            template_id="cr_pd_mh5_01",
            title="Description Quote -> Product Brand Seller Price",
            group="multi_hop",
            hop_count=5,
            description="Resolve description quote in Chroma, then resolve product, brand, offer, and seller in SQL.",
            collection_name=product_descriptions,
            tables=[product_descriptions, "product_master", "brands", "offers_{category}", "sellers"],
            start_fields=["description_quote", "category_code"],
            answer_fields=["canonical_name", "brand_name", "seller_name", "region", "price", "currency"],
            builder=_build_cr_pd_mh5_01,
        ),
    ]
    if review_only:
        return [template for template in templates if template.collection_name == long_reviews]
    return templates


def _template_json(template: ChromaChainTemplate) -> dict[str, Any]:
    return {
        "template_id": template.template_id,
        "title": template.title,
        "group": template.group,
        "hop_count": template.hop_count,
        "description": template.description,
        "collection_name": template.collection_name,
        "tables": template.tables,
        "start_fields": template.start_fields,
        "answer_fields": template.answer_fields,
    }


def write_chroma_template_catalog(path: str | Path, templates: Sequence[ChromaChainTemplate]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _utc_now_iso(),
        "template_count": len(templates),
        "templates": [_template_json(template) for template in templates],
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_chroma_chain_instances(path: str | Path, instances: Sequence[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in instances:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_chroma_chain_instances(
    *,
    engine: Engine,
    templates: Sequence[ChromaChainTemplate],
    chroma_client: Any,
    category_codes: Sequence[str] | None,
    instances_per_template: int,
    seed: int,
    max_attempts_per_template: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if instances_per_template <= 0:
        raise ValueError("instances_per_template must be > 0")
    if max_attempts_per_template <= 0:
        raise ValueError("max_attempts_per_template must be > 0")

    categories = list(category_codes) if category_codes else list(CATEGORY_CODES)
    unknown = sorted(set(categories) - set(CATEGORY_CODES))
    if unknown:
        raise ValueError(f"Unsupported category code(s): {', '.join(unknown)}")
    category_set = set(categories)

    rng = random.Random(seed)
    all_rows: list[dict[str, Any]] = []
    per_template: list[dict[str, Any]] = []

    with engine.connect() as conn:
        for template in templates:
            template_rows: list[dict[str, Any]] = []
            seen: set[str] = set()
            attempts = 0

            try:
                collection = chroma_client.get_collection(name=template.collection_name)
                collection_count = int(collection.count())
            except Exception:
                per_template.append(
                    {
                        "template_id": template.template_id,
                        "collection_name": template.collection_name,
                        "requested": instances_per_template,
                        "generated": 0,
                        "attempts": 0,
                        "collection_count": 0,
                        "collection_missing": True,
                    }
                )
                continue

            offsets = list(range(max(0, collection_count)))
            rng.shuffle(offsets)
            for offset in offsets:
                if len(template_rows) >= instances_per_template:
                    break
                if attempts >= max_attempts_per_template:
                    break
                attempts += 1

                item = _collection_item(collection, offset)
                if item is None:
                    continue
                metadata = item.get("metadata", {})
                if not isinstance(metadata, dict):
                    continue
                category_code = _meta_str(metadata, "category_code")
                if category_code not in category_set:
                    continue

                payload = template.builder(conn, item, template.collection_name)
                if payload is None:
                    continue

                category_code = payload.get("category_code")
                if category_code not in category_set:
                    continue

                dedupe_key = json.dumps(
                    {
                        "template_id": template.template_id,
                        "category_code": category_code,
                        "start_inputs": payload["start_inputs"],
                    },
                    sort_keys=True,
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)

                instance_id = f"{template.template_id}_{len(template_rows)+1:04d}"
                row: dict[str, Any] = {
                    "instance_id": instance_id,
                    "template_id": template.template_id,
                    "title": template.title,
                    "group": template.group,
                    "hop_count": template.hop_count,
                    "category_code": category_code,
                    "start_inputs": payload["start_inputs"],
                    "logic_chain": payload["logic_chain"],
                    "final_answer": payload["final_answer"],
                    "tables_used": payload["tables_used"],
                }
                rag_context = payload.get("rag_context")
                if isinstance(rag_context, dict):
                    row["rag_context"] = rag_context
                template_rows.append(row)

            all_rows.extend(template_rows)
            per_template.append(
                {
                    "template_id": template.template_id,
                    "collection_name": template.collection_name,
                    "requested": instances_per_template,
                    "generated": len(template_rows),
                    "attempts": attempts,
                    "collection_count": collection_count,
                    "collection_missing": False,
                }
            )

    summary = {
        "generated_at": _utc_now_iso(),
        "seed": seed,
        "categories": categories,
        "instances_per_template": instances_per_template,
        "templates_total": len(templates),
        "instances_total": len(all_rows),
        "per_template": per_template,
    }
    return all_rows, summary
