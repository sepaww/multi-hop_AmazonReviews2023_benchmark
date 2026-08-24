from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from benchmark.db.models import CATEGORY_CODES

Builder = Callable[[Connection, Any, random.Random, str | None], dict[str, Any] | None]


@dataclass(frozen=True)
class OODExtensionTemplate:
    template_id: str
    title: str
    group: str
    hop_count: int
    description: str
    category_scoped: bool
    tables: list[str]
    start_fields: list[str]
    answer_fields: list[str]
    builder: Builder


OOD_EXTENSION_GROUP = "ood_extension"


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


def _random_row(
    conn: Connection,
    sql: str,
    rng: random.Random,
    params: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    rows = conn.execute(text(sql), params or {}).mappings().all()
    return rng.choice(rows) if rows else None


def _step(step_id: str, table: str, action: str, inputs: Mapping[str, Any], outputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "table": table,
        "action": action,
        "inputs": dict(inputs),
        "outputs": dict(outputs),
    }


def _instance(
    start_inputs: dict[str, Any],
    logic_chain: list[dict[str, Any]],
    final_answer: dict[str, Any],
    tables_used: list[str],
    *,
    rag_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "start_inputs": start_inputs,
        "logic_chain": logic_chain,
        "final_answer": final_answer,
        "tables_used": tables_used,
    }
    if rag_context:
        payload["rag_context"] = rag_context
    return payload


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


def _collection_name(collection_prefix: str, suffix: str) -> str:
    return f"{collection_prefix}{suffix}"


def _collection_item_for_product(
    *,
    chroma_client: Any,
    collection_name: str,
    product_id: str,
    category_code: str,
) -> dict[str, Any] | None:
    try:
        collection = chroma_client.get_collection(name=collection_name)
        payload = collection.get(
            where={"$and": [{"product_id": product_id}, {"category_code": category_code}]},
            limit=1,
            include=["documents", "metadatas"],
        )
    except Exception:
        return None
    ids = payload.get("ids") or []
    if not ids:
        return None
    metadata_list = payload.get("metadatas") or []
    documents = payload.get("documents") or []
    metadata = metadata_list[0] if metadata_list and isinstance(metadata_list[0], dict) else {}
    return {
        "id": str(ids[0]),
        "document": str(documents[0] if documents else ""),
        "metadata": metadata,
    }


def _review_quote(document: str) -> str:
    quote = _snippet(document, marker="Summary:")
    if not quote:
        quote = _snippet(document)
    return quote


def _build_ext_cr_01(
    conn: Connection,
    chroma_client: Any,
    rng: random.Random,
    category_code: str | None,
    *,
    collection_name: str = "amz_bench_long_reviews",
) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    base = _random_row(
        conn,
        f"""
        SELECT DISTINCT o.product_id
        FROM {offers} o
        WHERE EXISTS (
            SELECT 1
            FROM product_master pm
            JOIN brands b ON b.brand_id = pm.brand_id
            WHERE pm.product_id = o.product_id
        )
        """,
        rng,
    )
    product_id = str(base["product_id"]) if base and base.get("product_id") else ""
    if not product_id:
        return None
    doc = _collection_item_for_product(
        chroma_client=chroma_client,
        collection_name=collection_name,
        product_id=product_id,
        category_code=category_code,
    )
    if not doc:
        return None
    metadata = doc["metadata"]
    pm = _row(
        conn,
        """
        SELECT pm.canonical_name, pm.brand_id, b.brand_name
        FROM product_master pm
        LEFT JOIN brands b ON b.brand_id = pm.brand_id
        WHERE pm.product_id = :product_id
        """,
        {"product_id": product_id},
    )
    offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC, offer_id DESC
        LIMIT 1
        """,
        {"product_id": product_id},
    )
    if not pm or not offer or not pm.get("brand_id"):
        return None
    quote = _review_quote(doc["document"])
    if not quote:
        return None
    return _instance(
        {"review_quote": quote, "category_code": category_code},
        [
            _step(
                "s1",
                collection_name,
                "semantic/metadata search review quote -> product_id",
                {"review_quote": quote, "category_code": category_code},
                {"doc_id": doc["id"], "product_id": product_id},
            ),
            _step(
                "s2",
                "product_master",
                "resolve product_id -> canonical_name,brand_id",
                {"product_id": product_id},
                {"canonical_name": pm["canonical_name"], "brand_id": pm["brand_id"]},
            ),
            _step(
                "s3",
                "brands",
                "resolve brand_id -> brand_name",
                {"brand_id": pm["brand_id"]},
                {"brand_name": pm["brand_name"]},
            ),
            _step(
                "s4",
                offers,
                "latest offer by product_id",
                {"product_id": product_id},
                {"offer_id": offer["offer_id"], "price": float(offer["price"]), "currency": offer["currency"]},
            ),
        ],
        {
            "canonical_name": pm["canonical_name"],
            "brand_name": pm["brand_name"],
            "price": float(offer["price"]),
            "currency": offer["currency"],
        },
        [collection_name, "product_master", "brands", offers],
        rag_context={"collection": collection_name, "doc_id": doc["id"], "doc_type": str(metadata.get("doc_type") or "")},
    )


def _build_ext_mh_01(
    conn: Connection,
    _chroma_client: Any,
    rng: random.Random,
    category_code: str | None,
) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    base = _random_row(
        conn,
        f"""
        SELECT pa.alias, pa.entity_id AS product_id
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        WHERE pa.entity_type = 'product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
          AND EXISTS (SELECT 1 FROM {reviews} r WHERE r.product_id = pa.entity_id)
          AND EXISTS (SELECT 1 FROM {offers} o WHERE o.product_id = pa.entity_id)
        """,
        rng,
    )
    if not base:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id = :product_id", {"product_id": base["product_id"]})
    review = _row(
        conn,
        f"""
        SELECT r.review_id, r.user_id, r.rating, u.user_handle
        FROM {reviews} r
        JOIN users u ON u.user_id = r.user_id
        WHERE r.product_id = :product_id
        ORDER BY r.created_at DESC, r.review_id DESC
        LIMIT 1
        """,
        {"product_id": base["product_id"]},
    )
    offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC, offer_id DESC
        LIMIT 1
        """,
        {"product_id": base["product_id"]},
    )
    if not pm or not review or not offer:
        return None
    return _instance(
        {"alias": base["alias"], "category_code": category_code},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": base["alias"]}, {"product_id": base["product_id"]}),
            _step("s2", "product_master", "validate product", {"product_id": base["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step(
                "s3",
                reviews,
                "latest review for product",
                {"product_id": base["product_id"]},
                {"review_id": review["review_id"], "user_id": review["user_id"], "rating": int(review["rating"])},
            ),
            _step("s4", "users", "resolve user_id -> user_handle", {"user_id": review["user_id"]}, {"user_handle": review["user_handle"]}),
            _step(
                "s5",
                offers,
                "latest offer by product_id",
                {"product_id": base["product_id"]},
                {"offer_id": offer["offer_id"], "price": float(offer["price"]), "currency": offer["currency"]},
            ),
        ],
        {
            "canonical_name": pm["canonical_name"],
            "user_handle": review["user_handle"],
            "rating": int(review["rating"]),
            "review_id": review["review_id"],
            "price": float(offer["price"]),
            "currency": offer["currency"],
        },
        ["product_aliases", "product_master", reviews, "users", offers],
    )


def _build_ext_mh_02(
    conn: Connection,
    _chroma_client: Any,
    rng: random.Random,
    category_code: str | None,
) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    catalog = _catalog_table(category_code)
    offers = _offers_table(category_code)
    base = _random_row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle
        FROM users u
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
          AND EXISTS (SELECT 1 FROM {reviews} r WHERE r.user_id = u.user_id)
        """,
        rng,
    )
    if not base:
        return None
    review = _row(
        conn,
        f"""
        SELECT review_id, product_id
        FROM {reviews}
        WHERE user_id = :user_id
        ORDER BY created_at DESC, review_id DESC
        LIMIT 1
        """,
        {"user_id": base["user_id"]},
    )
    pm = _row(
        conn,
        """
        SELECT pm.canonical_name, pm.brand_id, b.brand_name
        FROM product_master pm
        LEFT JOIN brands b ON b.brand_id = pm.brand_id
        WHERE pm.product_id = :product_id
        """,
        {"product_id": review["product_id"] if review else None},
    )
    cat = _row(
        conn,
        f"""
        SELECT title_in_category, category_path
        FROM {catalog}
        WHERE product_id = :product_id
        LIMIT 1
        """,
        {"product_id": review["product_id"] if review else None},
    )
    offer = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC, offer_id DESC
        LIMIT 1
        """,
        {"product_id": review["product_id"] if review else None},
    )
    if not review or not pm or not cat or not offer or not pm.get("brand_id"):
        return None
    return _instance(
        {"user_handle": base["user_handle"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
            _step("s2", reviews, "latest review by user", {"user_id": base["user_id"]}, {"review_id": review["review_id"], "product_id": review["product_id"]}),
            _step("s3", "product_master", "resolve product -> canonical_name,brand_id", {"product_id": review["product_id"]}, {"canonical_name": pm["canonical_name"], "brand_id": pm["brand_id"]}),
            _step("s4", "brands", "resolve brand_id -> brand_name", {"brand_id": pm["brand_id"]}, {"brand_name": pm["brand_name"]}),
            _step("s5", catalog, "lookup category title/path", {"product_id": review["product_id"]}, {"title_in_category": cat["title_in_category"], "category_path": cat["category_path"]}),
            _step("s6", offers, "latest offer by product_id", {"product_id": review["product_id"]}, {"offer_id": offer["offer_id"], "price": float(offer["price"]), "currency": offer["currency"]}),
        ],
        {
            "canonical_name": pm["canonical_name"],
            "brand_name": pm["brand_name"],
            "title_in_category": cat["title_in_category"],
            "price": float(offer["price"]),
            "currency": offer["currency"],
        },
        ["users", reviews, "product_master", "brands", catalog, offers],
    )


def _build_ext_mh_03(
    conn: Connection,
    _chroma_client: Any,
    rng: random.Random,
    category_code: str | None,
) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    catalog = _catalog_table(category_code)
    base = _random_row(
        conn,
        f"""
        SELECT s.seller_id, s.seller_name
        FROM sellers s
        WHERE s.seller_name IS NOT NULL
          AND TRIM(s.seller_name) <> ''
          AND EXISTS (SELECT 1 FROM {offers} o WHERE o.seller_id = s.seller_id)
        """,
        rng,
    )
    if not base:
        return None
    cheapest = _row(
        conn,
        f"""
        SELECT offer_id, product_id, price, currency
        FROM {offers}
        WHERE seller_id = :seller_id
        ORDER BY price ASC, captured_at DESC, offer_id DESC
        LIMIT 1
        """,
        {"seller_id": base["seller_id"]},
    )
    if not cheapest:
        return None
    pm = _row(
        conn,
        """
        SELECT pm.canonical_name, pm.brand_id, b.brand_name
        FROM product_master pm
        LEFT JOIN brands b ON b.brand_id = pm.brand_id
        WHERE pm.product_id = :product_id
        """,
        {"product_id": cheapest["product_id"]},
    )
    cat = _row(
        conn,
        f"""
        SELECT title_in_category, category_path
        FROM {catalog}
        WHERE product_id = :product_id
        LIMIT 1
        """,
        {"product_id": cheapest["product_id"]},
    )
    if not pm or not cat or not pm.get("brand_id"):
        return None
    return _instance(
        {"seller_name": base["seller_name"], "category_code": category_code},
        [
            _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
            _step(
                "s2",
                offers,
                "cheapest offer by seller",
                {"seller_id": base["seller_id"]},
                {
                    "offer_id": cheapest["offer_id"],
                    "product_id": cheapest["product_id"],
                    "price": float(cheapest["price"]),
                    "currency": cheapest["currency"],
                },
            ),
            _step("s3", "product_master", "resolve product -> canonical_name,brand_id", {"product_id": cheapest["product_id"]}, {"canonical_name": pm["canonical_name"], "brand_id": pm["brand_id"]}),
            _step("s4", "brands", "resolve brand_id -> brand_name", {"brand_id": pm["brand_id"]}, {"brand_name": pm["brand_name"]}),
            _step("s5", catalog, "lookup category title/path", {"product_id": cheapest["product_id"]}, {"title_in_category": cat["title_in_category"], "category_path": cat["category_path"]}),
        ],
        {
            "canonical_name": pm["canonical_name"],
            "brand_name": pm["brand_name"],
            "title_in_category": cat["title_in_category"],
            "price": float(cheapest["price"]),
            "currency": cheapest["currency"],
        },
        ["sellers", offers, "product_master", "brands", catalog],
    )


def _build_ext_mh_04(
    conn: Connection,
    _chroma_client: Any,
    rng: random.Random,
    category_code: str | None,
) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    catalog = _catalog_table(category_code)
    base = _random_row(
        conn,
        f"""
        SELECT c.product_id, c.title_in_category, c.category_path
        FROM {catalog} c
        WHERE EXISTS (SELECT 1 FROM {reviews} r WHERE r.product_id = c.product_id)
        """,
        rng,
    )
    if not base:
        return None
    review = _row(
        conn,
        f"""
        SELECT r.review_id, r.user_id, r.rating
        FROM {reviews} r
        WHERE r.product_id = :product_id
        ORDER BY r.created_at DESC, r.review_id DESC
        LIMIT 1
        """,
        {"product_id": base["product_id"]},
    )
    user = _row(
        conn,
        "SELECT user_handle FROM users WHERE user_id = :user_id",
        {"user_id": review["user_id"] if review else None},
    )
    if not review or not user:
        return None
    return _instance(
        {"product_id": base["product_id"], "category_code": category_code},
        [
            _step(
                "s1",
                catalog,
                "lookup category title/path by product_id",
                {"product_id": base["product_id"]},
                {"title_in_category": base["title_in_category"], "category_path": base["category_path"]},
            ),
            _step(
                "s2",
                reviews,
                "latest review for product",
                {"product_id": base["product_id"]},
                {"review_id": review["review_id"], "user_id": review["user_id"], "rating": int(review["rating"])},
            ),
            _step("s3", "users", "resolve user_id -> user_handle", {"user_id": review["user_id"]}, {"user_handle": user["user_handle"]}),
        ],
        {
            "title_in_category": base["title_in_category"],
            "category_path": base["category_path"],
            "review_id": review["review_id"],
            "rating": int(review["rating"]),
            "user_handle": user["user_handle"],
        },
        [catalog, reviews, "users"],
    )


def _build_ext_mh_05(
    conn: Connection,
    _chroma_client: Any,
    rng: random.Random,
    category_code: str | None,
) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    catalog = _catalog_table(category_code)
    base = _random_row(
        conn,
        f"""
        SELECT pa.alias, pa.entity_id AS product_id
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        WHERE pa.entity_type = 'product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
          AND EXISTS (SELECT 1 FROM {offers} o WHERE o.product_id = pa.entity_id)
          AND EXISTS (SELECT 1 FROM {catalog} c WHERE c.product_id = pa.entity_id)
        """,
        rng,
    )
    if not base:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id = :product_id", {"product_id": base["product_id"]})
    offer = _row(
        conn,
        f"""
        SELECT offer_id, seller_id, price, currency
        FROM {offers}
        WHERE product_id = :product_id
        ORDER BY captured_at DESC, offer_id DESC
        LIMIT 1
        """,
        {"product_id": base["product_id"]},
    )
    seller = _row(conn, "SELECT seller_name FROM sellers WHERE seller_id = :seller_id", {"seller_id": offer["seller_id"] if offer else None})
    cat = _row(
        conn,
        f"""
        SELECT title_in_category, category_path
        FROM {catalog}
        WHERE product_id = :product_id
        LIMIT 1
        """,
        {"product_id": base["product_id"]},
    )
    if not pm or not offer or not seller or not cat:
        return None
    return _instance(
        {"alias": base["alias"], "category_code": category_code},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": base["alias"]}, {"product_id": base["product_id"]}),
            _step("s2", "product_master", "validate product", {"product_id": base["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step(
                "s3",
                offers,
                "latest offer by product_id",
                {"product_id": base["product_id"]},
                {"offer_id": offer["offer_id"], "seller_id": offer["seller_id"], "price": float(offer["price"]), "currency": offer["currency"]},
            ),
            _step("s4", "sellers", "resolve seller_id -> seller_name", {"seller_id": offer["seller_id"]}, {"seller_name": seller["seller_name"]}),
            _step("s5", catalog, "lookup category title/path", {"product_id": base["product_id"]}, {"title_in_category": cat["title_in_category"], "category_path": cat["category_path"]}),
        ],
        {
            "canonical_name": pm["canonical_name"],
            "seller_name": seller["seller_name"],
            "title_in_category": cat["title_in_category"],
            "price": float(offer["price"]),
            "currency": offer["currency"],
        },
        ["product_aliases", "product_master", offers, "sellers", catalog],
    )


def build_ood_extension_templates(*, collection_prefix: str) -> list[OODExtensionTemplate]:
    long_reviews = _collection_name(collection_prefix, "long_reviews")
    return [
        OODExtensionTemplate(
            "ext_cr_01",
            "Review Quote -> Brand And Latest Offer",
            OOD_EXTENSION_GROUP,
            3,
            "Resolve a review quote to a product, then fetch its brand and latest offer.",
            True,
            [long_reviews, "product_master", "brands", "offers_{category}"],
            ["review_quote", "category_code"],
            ["canonical_name", "brand_name", "price", "currency"],
            partial(_build_ext_cr_01, collection_name=long_reviews),
        ),
        OODExtensionTemplate(
            "ext_mh_05",
            "Alias Product -> Latest Seller Offer And Category Title",
            OOD_EXTENSION_GROUP,
            4,
            "Resolve an alias to a product, then fetch the latest seller offer and category title.",
            True,
            ["product_aliases", "product_master", "offers_{category}", "sellers", "catalog_{category}"],
            ["alias", "category_code"],
            ["canonical_name", "seller_name", "title_in_category", "price", "currency"],
            _build_ext_mh_05,
        ),
        OODExtensionTemplate(
            "ext_mh_01",
            "Alias Product -> Latest Reviewer And Latest Offer",
            OOD_EXTENSION_GROUP,
            4,
            "Resolve an alias to a product, then recover its latest reviewer and latest offer.",
            True,
            ["product_aliases", "product_master", "reviews_{category}", "users", "offers_{category}"],
            ["alias", "category_code"],
            ["canonical_name", "user_handle", "rating", "review_id", "price", "currency"],
            _build_ext_mh_01,
        ),
        OODExtensionTemplate(
            "ext_mh_02",
            "User Latest Review -> Brand Category Title And Latest Offer",
            OOD_EXTENSION_GROUP,
            5,
            "Follow a user's latest review to the product, then fetch brand, category title, and latest offer.",
            True,
            ["users", "reviews_{category}", "product_master", "brands", "catalog_{category}", "offers_{category}"],
            ["user_handle", "category_code"],
            ["canonical_name", "brand_name", "title_in_category", "price", "currency"],
            _build_ext_mh_02,
        ),
        OODExtensionTemplate(
            "ext_mh_03",
            "Seller Cheapest Product -> Brand And Category Title",
            OOD_EXTENSION_GROUP,
            4,
            "Follow a seller to its cheapest product, then fetch brand and category title.",
            True,
            ["sellers", "offers_{category}", "product_master", "brands", "catalog_{category}"],
            ["seller_name", "category_code"],
            ["canonical_name", "brand_name", "title_in_category", "price", "currency"],
            _build_ext_mh_03,
        ),
        OODExtensionTemplate(
            "ext_mh_04",
            "Product -> Category Title And Latest Reviewer",
            OOD_EXTENSION_GROUP,
            2,
            "Resolve a product's category title, then retrieve its latest reviewer handle.",
            True,
            ["catalog_{category}", "reviews_{category}", "users"],
            ["product_id", "category_code"],
            ["title_in_category", "category_path", "review_id", "rating", "user_handle"],
            _build_ext_mh_04,
        ),
    ]


def _template_json(template: OODExtensionTemplate) -> dict[str, Any]:
    return {
        "template_id": template.template_id,
        "title": template.title,
        "group": template.group,
        "hop_count": template.hop_count,
        "description": template.description,
        "category_scoped": template.category_scoped,
        "tables": template.tables,
        "start_fields": template.start_fields,
        "answer_fields": template.answer_fields,
    }


def write_ood_extension_template_catalog(path: str | Path, templates: Sequence[OODExtensionTemplate]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _utc_now_iso(),
        "template_count": len(templates),
        "templates": [_template_json(template) for template in templates],
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_ood_extension_instances(path: str | Path, instances: Sequence[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in instances:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_ood_extension_instances(
    *,
    engine: Engine,
    chroma_client: Any,
    templates: Sequence[OODExtensionTemplate],
    category_codes: Sequence[str] | None,
    instances_per_template: int,
    target_instances: int | None = None,
    seed: int,
    max_attempts_per_template: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if instances_per_template <= 0:
        raise ValueError("instances_per_template must be > 0")
    if target_instances is not None and target_instances <= 0:
        raise ValueError("target_instances must be > 0 when provided")
    if max_attempts_per_template <= 0:
        raise ValueError("max_attempts_per_template must be > 0")

    categories = list(category_codes) if category_codes else list(CATEGORY_CODES)
    unknown = sorted(set(categories) - set(CATEGORY_CODES))
    if unknown:
        raise ValueError(f"Unsupported category code(s): {', '.join(unknown)}")

    rng = random.Random(seed)
    all_rows: list[dict[str, Any]] = []
    per_template: list[dict[str, Any]] = []
    per_template_targets = [int(instances_per_template)] * len(templates)
    if target_instances is not None and templates:
        base_count, remainder = divmod(int(target_instances), len(templates))
        per_template_targets = [
            base_count + (1 if index < remainder else 0)
            for index in range(len(templates))
        ]

    with engine.connect() as conn:
        for template, template_target in zip(templates, per_template_targets):
            rows: list[dict[str, Any]] = []
            seen: set[str] = set()
            attempts = 0
            while len(rows) < template_target and attempts < max_attempts_per_template:
                attempts += 1
                category = rng.choice(categories) if template.category_scoped else None
                payload = template.builder(conn, chroma_client, rng, category)
                if payload is None:
                    continue
                dedupe_key = json.dumps(
                    {
                        "template_id": template.template_id,
                        "category_code": category,
                        "start_inputs": payload["start_inputs"],
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                instance_id = f"{template.template_id}_{len(rows)+1:04d}"
                row = {
                    "instance_id": instance_id,
                    "template_id": template.template_id,
                    "title": template.title,
                    "group": template.group,
                    "hop_count": template.hop_count,
                    "category_code": category,
                    "start_inputs": payload["start_inputs"],
                    "logic_chain": payload["logic_chain"],
                    "final_answer": payload["final_answer"],
                    "tables_used": payload["tables_used"],
                    "generated_at": _utc_now_iso(),
                    "generator_type": "ood_extension",
                }
                if "rag_context" in payload:
                    row["rag_context"] = payload["rag_context"]
                rows.append(row)
                all_rows.append(row)

            per_template.append(
                {
                    "template_id": template.template_id,
                    "requested": int(template_target),
                    "generated": len(rows),
                    "attempts": attempts,
                }
            )

    summary = {
        "generated_at": _utc_now_iso(),
        "templates_total": len(templates),
        "instances_total": len(all_rows),
        "instances_per_template": int(instances_per_template),
        "target_instances": None if target_instances is None else int(target_instances),
        "seed": int(seed),
        "max_attempts_per_template": int(max_attempts_per_template),
        "per_template": per_template,
    }
    return all_rows, summary
