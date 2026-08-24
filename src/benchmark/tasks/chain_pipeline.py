from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from benchmark.db.models import CATEGORY_CODES

TemplateBuilder = Callable[[Connection, str | None], dict[str, Any] | None]
ALIAS_TEMPLATE_IDS = ("mh1_05", "mh2_04", "mh3_03", "mh4_03", "mh5_02", "sa_07")


@dataclass(frozen=True)
class ChainTemplate:
    template_id: str
    title: str
    group: str
    hop_count: int
    description: str
    category_scoped: bool
    tables: list[str]
    start_fields: list[str]
    answer_fields: list[str]
    builder: TemplateBuilder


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


def _instance(start_inputs: dict[str, Any], logic_chain: list[dict[str, Any]], final_answer: dict[str, Any], tables_used: list[str]) -> dict[str, Any]:
    return {
        "start_inputs": start_inputs,
        "logic_chain": logic_chain,
        "final_answer": final_answer,
        "tables_used": tables_used,
    }


# 1-hop (2 tables)
def _build_mh1_01(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    u = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle
        FROM users u
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
          AND EXISTS (SELECT 1 FROM {reviews} r WHERE r.user_id = u.user_id)
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not u:
        return None
    r = _row(
        conn,
        f"""
        SELECT review_id, product_id, rating
        FROM {reviews}
        WHERE user_id = :user_id
        ORDER BY created_at DESC LIMIT 1
        """,
        {"user_id": u["user_id"]},
    )
    if not r:
        return None
    return _instance(
        {"user_handle": u["user_handle"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": u["user_handle"]}, {"user_id": u["user_id"]}),
            _step("s2", reviews, "latest review by user_id", {"user_id": u["user_id"]}, {"review_id": r["review_id"], "rating": int(r["rating"]), "product_id": r["product_id"]}),
        ],
        {"rating": int(r["rating"]), "review_id": r["review_id"]},
        ["users", reviews],
    )


def _build_mh1_02(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT s.seller_name, s.seller_id, o.product_id
        FROM {offers} o
        JOIN sellers s ON s.seller_id = o.seller_id
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    latest = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE seller_id = :seller_id AND product_id = :product_id
        ORDER BY captured_at DESC LIMIT 1
        """,
        {"seller_id": base["seller_id"], "product_id": base["product_id"]},
    )
    if not latest:
        return None
    return _instance(
        {"seller_name": base["seller_name"], "product_id": base["product_id"], "category_code": category_code},
        [
            _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
            _step("s2", offers, "latest offer for seller_id+product_id", {"seller_id": base["seller_id"], "product_id": base["product_id"]}, {"offer_id": latest["offer_id"], "price": float(latest["price"]), "currency": latest["currency"]}),
        ],
        {"offer_id": latest["offer_id"], "price": float(latest["price"]), "currency": latest["currency"]},
        ["sellers", offers],
    )


def _build_mh1_03(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    b = _row(conn, "SELECT brand_id, brand_name FROM brands ORDER BY RANDOM() LIMIT 1")
    if not b:
        return None
    c = _row(conn, "SELECT COUNT(*) AS n FROM product_master WHERE brand_id = :brand_id", {"brand_id": b["brand_id"]})
    if not c:
        return None
    return _instance(
        {"brand_name": b["brand_name"]},
        [
            _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": b["brand_name"]}, {"brand_id": b["brand_id"]}),
            _step("s2", "product_master", "count products by brand_id", {"brand_id": b["brand_id"]}, {"product_count": int(c["n"])}),
        ],
        {"product_count": int(c["n"])},
        ["brands", "product_master"],
    )


def _build_mh1_04(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    catalog = _catalog_table(category_code)
    row = _row(
        conn,
        f"""
        SELECT c.product_id, c.category_path, c.title_in_category, pm.canonical_name
        FROM {catalog} c
        JOIN product_master pm ON pm.product_id = c.product_id
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not row:
        return None
    return _instance(
        {"product_id": row["product_id"], "category_code": category_code},
        [
            _step("s1", "product_master", "validate product_id", {"product_id": row["product_id"]}, {"canonical_name": row["canonical_name"]}),
            _step("s2", catalog, "lookup catalog row", {"product_id": row["product_id"]}, {"category_path": row["category_path"], "title_in_category": row["title_in_category"]}),
        ],
        {"category_path": row["category_path"], "title_in_category": row["title_in_category"]},
        ["product_master", catalog],
    )


def _build_mh1_05(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    alias = _row(
        conn,
        """
        SELECT pa.alias, pa.entity_id AS product_id
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        WHERE pa.entity_type='product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not alias:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": alias["product_id"]})
    if not pm:
        return None
    return _instance(
        {"alias": alias["alias"]},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": alias["alias"]}, {"product_id": alias["product_id"]}),
            _step("s2", "product_master", "lookup canonical_name", {"product_id": alias["product_id"]}, {"canonical_name": pm["canonical_name"]}),
        ],
        {"product_id": alias["product_id"], "canonical_name": pm["canonical_name"]},
        ["product_aliases", "product_master"],
    )


# 2-hop (3 tables)
def _build_mh2_01(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    u = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle
        FROM users u
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
          AND EXISTS (SELECT 1 FROM {reviews} r WHERE r.user_id = u.user_id)
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not u:
        return None
    r = _row(
        conn,
        f"""
        SELECT review_id, product_id, rating
        FROM {reviews}
        WHERE user_id = :uid
        ORDER BY rating DESC, created_at DESC LIMIT 1
        """,
        {"uid": u["user_id"]},
    )
    if not r:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": r["product_id"]})
    if not pm:
        return None
    return _instance(
        {"user_handle": u["user_handle"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": u["user_handle"]}, {"user_id": u["user_id"]}),
            _step("s2", reviews, "highest-rated review by user", {"user_id": u["user_id"]}, {"review_id": r["review_id"], "product_id": r["product_id"], "rating": int(r["rating"])}),
            _step("s3", "product_master", "lookup canonical_name", {"product_id": r["product_id"]}, {"canonical_name": pm["canonical_name"]}),
        ],
        {"product_id": r["product_id"], "canonical_name": pm["canonical_name"], "rating": int(r["rating"])},
        ["users", reviews, "product_master"],
    )


def _build_mh2_02(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    s = _row(
        conn,
        f"""
        SELECT s.seller_id, s.seller_name
        FROM sellers s
        WHERE EXISTS (SELECT 1 FROM {offers} o WHERE o.seller_id = s.seller_id)
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not s:
        return None
    o = _row(
        conn,
        f"""
        SELECT offer_id, product_id, price, currency
        FROM {offers}
        WHERE seller_id = :sid
        ORDER BY price ASC, captured_at DESC LIMIT 1
        """,
        {"sid": s["seller_id"]},
    )
    if not o:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": o["product_id"]})
    if not pm:
        return None
    return _instance(
        {"seller_name": s["seller_name"], "category_code": category_code},
        [
            _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": s["seller_name"]}, {"seller_id": s["seller_id"]}),
            _step("s2", offers, "cheapest offer by seller", {"seller_id": s["seller_id"]}, {"offer_id": o["offer_id"], "product_id": o["product_id"], "price": float(o["price"]), "currency": o["currency"]}),
            _step("s3", "product_master", "lookup canonical_name", {"product_id": o["product_id"]}, {"canonical_name": pm["canonical_name"]}),
        ],
        {"product_id": o["product_id"], "canonical_name": pm["canonical_name"], "price": float(o["price"]), "currency": o["currency"]},
        ["sellers", offers, "product_master"],
    )


def _build_mh2_03(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    b = _row(
        conn,
        f"""
        SELECT b.brand_id, b.brand_name
        FROM brands b
        WHERE EXISTS (
          SELECT 1
          FROM product_master pm
          JOIN {reviews} r ON r.product_id = pm.product_id
          WHERE pm.brand_id = b.brand_id
        )
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not b:
        return None
    pcount = _row(conn, "SELECT COUNT(*) AS n FROM product_master WHERE brand_id=:bid", {"bid": b["brand_id"]})
    avg = _row(
        conn,
        f"""
        SELECT AVG(r.rating) AS avg_rating, COUNT(*) AS review_count
        FROM {reviews} r
        JOIN product_master pm ON pm.product_id = r.product_id
        WHERE pm.brand_id = :bid
        """,
        {"bid": b["brand_id"]},
    )
    if not avg or avg["avg_rating"] is None:
        return None
    return _instance(
        {"brand_name": b["brand_name"], "category_code": category_code},
        [
            _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": b["brand_name"]}, {"brand_id": b["brand_id"]}),
            _step("s2", "product_master", "count products by brand", {"brand_id": b["brand_id"]}, {"product_count": int(pcount["n"])}),
            _step("s3", reviews, "average rating for brand products", {"brand_id": b["brand_id"]}, {"average_rating": float(avg["avg_rating"]), "review_count": int(avg["review_count"])}),
        ],
        {"average_rating": float(avg["avg_rating"]), "review_count": int(avg["review_count"])},
        ["brands", "product_master", reviews],
    )


def _build_mh2_04(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    a = _row(
        conn,
        f"""
        SELECT pa.alias, pa.entity_id AS product_id
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        WHERE pa.entity_type = 'product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
          AND EXISTS (SELECT 1 FROM {offers} o WHERE o.product_id = pa.entity_id)
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not a:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": a["product_id"]})
    o = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE product_id = :p
        ORDER BY captured_at DESC LIMIT 1
        """,
        {"p": a["product_id"]},
    )
    if not pm or not o:
        return None
    return _instance(
        {"alias": a["alias"], "category_code": category_code},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": a["alias"]}, {"product_id": a["product_id"]}),
            _step("s2", "product_master", "validate product", {"product_id": a["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step("s3", offers, "latest offer for product", {"product_id": a["product_id"]}, {"offer_id": o["offer_id"], "price": float(o["price"]), "currency": o["currency"]}),
        ],
        {"offer_id": o["offer_id"], "price": float(o["price"]), "currency": o["currency"]},
        ["product_aliases", "product_master", offers],
    )


def _build_mh2_05(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    u = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle
        FROM users u
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
          AND EXISTS (
            SELECT 1
            FROM {reviews} r
            JOIN {offers} o ON o.product_id = r.product_id
            WHERE r.user_id = u.user_id
          )
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not u:
        return None
    reviewed = _row(conn, f"SELECT COUNT(DISTINCT product_id) AS n FROM {reviews} WHERE user_id=:uid", {"uid": u["user_id"]})
    summed = _row(
        conn,
        f"""
        SELECT SUM(t.min_price) AS total_min_price, COUNT(*) AS overlap_products
        FROM (
          SELECT r.product_id, MIN(o.price) AS min_price
          FROM {reviews} r
          JOIN {offers} o ON o.product_id = r.product_id
          WHERE r.user_id = :uid
          GROUP BY r.product_id
        ) t
        """,
        {"uid": u["user_id"]},
    )
    if not summed or summed["total_min_price"] is None:
        return None
    return _instance(
        {"user_handle": u["user_handle"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": u["user_handle"]}, {"user_id": u["user_id"]}),
            _step("s2", reviews, "collect reviewed products", {"user_id": u["user_id"]}, {"reviewed_products": int(reviewed["n"])}),
            _step("s3", offers, "sum min offer prices over reviewed products", {"user_id": u["user_id"]}, {"overlap_products": int(summed["overlap_products"]), "total_min_price": float(summed["total_min_price"])}),
        ],
        {"total_min_price": float(summed["total_min_price"]), "overlap_products": int(summed["overlap_products"])},
        ["users", reviews, offers],
    )


# 3-hop (4 tables)
def _build_mh3_01(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    u = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle
        FROM users u
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
          AND EXISTS (
            SELECT 1
            FROM {reviews} r
            JOIN product_master pm ON pm.product_id = r.product_id
            WHERE r.user_id = u.user_id AND pm.brand_id IS NOT NULL
          )
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not u:
        return None
    r = _row(
        conn,
        f"""
        SELECT review_id, product_id
        FROM {reviews}
        WHERE user_id = :uid
        ORDER BY created_at DESC LIMIT 1
        """,
        {"uid": u["user_id"]},
    )
    if not r:
        return None
    pm = _row(conn, "SELECT canonical_name, brand_id FROM product_master WHERE product_id=:p", {"p": r["product_id"]})
    if not pm or pm["brand_id"] is None:
        return None
    b = _row(conn, "SELECT brand_name FROM brands WHERE brand_id=:bid", {"bid": pm["brand_id"]})
    if not b:
        return None
    return _instance(
        {"user_handle": u["user_handle"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": u["user_handle"]}, {"user_id": u["user_id"]}),
            _step("s2", reviews, "latest review by user", {"user_id": u["user_id"]}, {"review_id": r["review_id"], "product_id": r["product_id"]}),
            _step("s3", "product_master", "resolve product -> brand_id", {"product_id": r["product_id"]}, {"brand_id": pm["brand_id"], "canonical_name": pm["canonical_name"]}),
            _step("s4", "brands", "resolve brand_id -> brand_name", {"brand_id": pm["brand_id"]}, {"brand_name": b["brand_name"]}),
        ],
        {"brand_name": b["brand_name"], "product_id": r["product_id"]},
        ["users", reviews, "product_master", "brands"],
    )


def _build_mh3_02(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    catalog = _catalog_table(category_code)
    s = _row(
        conn,
        f"""
        SELECT s.seller_id, s.seller_name
        FROM sellers s
        WHERE EXISTS (
          SELECT 1 FROM {offers} o
          JOIN {catalog} c ON c.product_id = o.product_id
          WHERE o.seller_id = s.seller_id
        )
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not s:
        return None
    o = _row(
        conn,
        f"""
        SELECT offer_id, product_id, price, currency
        FROM {offers}
        WHERE seller_id = :sid
        ORDER BY price ASC, captured_at DESC LIMIT 1
        """,
        {"sid": s["seller_id"]},
    )
    if not o:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": o["product_id"]})
    c = _row(conn, f"SELECT category_path, title_in_category FROM {catalog} WHERE product_id=:p LIMIT 1", {"p": o["product_id"]})
    if not pm or not c:
        return None
    return _instance(
        {"seller_name": s["seller_name"], "category_code": category_code},
        [
            _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": s["seller_name"]}, {"seller_id": s["seller_id"]}),
            _step("s2", offers, "cheapest offer by seller", {"seller_id": s["seller_id"]}, {"offer_id": o["offer_id"], "product_id": o["product_id"], "price": float(o["price"]), "currency": o["currency"]}),
            _step("s3", "product_master", "validate product", {"product_id": o["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step("s4", catalog, "lookup category path/title", {"product_id": o["product_id"]}, {"category_path": c["category_path"], "title_in_category": c["title_in_category"]}),
        ],
        {"category_path": c["category_path"], "title_in_category": c["title_in_category"], "price": float(o["price"])},
        ["sellers", offers, "product_master", catalog],
    )


def _build_mh3_03(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    a = _row(
        conn,
        f"""
        SELECT pa.alias, pa.entity_id AS product_id
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        WHERE pa.entity_type='product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
          AND EXISTS (SELECT 1 FROM {reviews} r WHERE r.product_id = pa.entity_id)
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not a:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": a["product_id"]})
    r = _row(
        conn,
        f"""
        SELECT review_id, user_id, rating
        FROM {reviews}
        WHERE product_id = :p
        ORDER BY created_at DESC LIMIT 1
        """,
        {"p": a["product_id"]},
    )
    if not pm or not r:
        return None
    u = _row(conn, "SELECT user_handle FROM users WHERE user_id=:uid", {"uid": r["user_id"]})
    if not u:
        return None
    return _instance(
        {"alias": a["alias"], "category_code": category_code},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": a["alias"]}, {"product_id": a["product_id"]}),
            _step("s2", "product_master", "validate product", {"product_id": a["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step("s3", reviews, "latest review for product", {"product_id": a["product_id"]}, {"review_id": r["review_id"], "user_id": r["user_id"], "rating": int(r["rating"])}),
            _step("s4", "users", "resolve user_id -> user_handle", {"user_id": r["user_id"]}, {"user_handle": u["user_handle"]}),
        ],
        {"user_handle": u["user_handle"], "rating": int(r["rating"]), "review_id": r["review_id"]},
        ["product_aliases", "product_master", reviews, "users"],
    )


def _build_mh3_04(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    b = _row(
        conn,
        f"""
        SELECT b.brand_id, b.brand_name
        FROM brands b
        WHERE EXISTS (
          SELECT 1
          FROM product_master pm
          JOIN {offers} o ON o.product_id = pm.product_id
          WHERE pm.brand_id = b.brand_id
        )
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not b:
        return None
    p = _row(conn, "SELECT COUNT(*) AS n FROM product_master WHERE brand_id=:bid", {"bid": b["brand_id"]})
    o = _row(
        conn,
        f"""
        SELECT o.offer_id, o.product_id, o.seller_id, o.price, o.currency
        FROM {offers} o
        JOIN product_master pm ON pm.product_id = o.product_id
        WHERE pm.brand_id = :bid
        ORDER BY o.price ASC, o.captured_at DESC LIMIT 1
        """,
        {"bid": b["brand_id"]},
    )
    if not o:
        return None
    s = _row(conn, "SELECT seller_name FROM sellers WHERE seller_id=:sid", {"sid": o["seller_id"]})
    if not s:
        return None
    return _instance(
        {"brand_name": b["brand_name"], "category_code": category_code},
        [
            _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": b["brand_name"]}, {"brand_id": b["brand_id"]}),
            _step("s2", "product_master", "count products by brand", {"brand_id": b["brand_id"]}, {"product_count": int(p["n"])}),
            _step("s3", offers, "lowest offer across brand products", {"brand_id": b["brand_id"]}, {"offer_id": o["offer_id"], "product_id": o["product_id"], "seller_id": o["seller_id"], "price": float(o["price"]), "currency": o["currency"]}),
            _step("s4", "sellers", "resolve seller_id -> seller_name", {"seller_id": o["seller_id"]}, {"seller_name": s["seller_name"]}),
        ],
        {"seller_name": s["seller_name"], "price": float(o["price"]), "currency": o["currency"]},
        ["brands", "product_master", offers, "sellers"],
    )


def _build_mh3_05(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle, s.seller_id, s.seller_name
        FROM users u
        JOIN {reviews} r ON r.user_id = u.user_id
        JOIN {offers} o ON o.product_id = r.product_id
        JOIN sellers s ON s.seller_id = o.seller_id
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
        GROUP BY u.user_id, u.user_handle, s.seller_id, s.seller_name
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    rc = _row(conn, f"SELECT COUNT(DISTINCT product_id) AS n FROM {reviews} WHERE user_id=:uid", {"uid": base["user_id"]})
    ov = _row(
        conn,
        f"""
        SELECT COUNT(DISTINCT r.product_id) AS overlap_products
        FROM {reviews} r
        JOIN {offers} o ON o.product_id = r.product_id
        WHERE r.user_id = :uid AND o.seller_id = :sid
        """,
        {"uid": base["user_id"], "sid": base["seller_id"]},
    )
    if not ov or int(ov["overlap_products"]) <= 0:
        return None
    return _instance(
        {"user_handle": base["user_handle"], "seller_name": base["seller_name"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
            _step("s2", reviews, "collect reviewed products", {"user_id": base["user_id"]}, {"reviewed_products": int(rc["n"])}),
            _step("s3", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
            _step("s4", offers, "count overlap reviewed vs offered", {"user_id": base["user_id"], "seller_id": base["seller_id"]}, {"overlap_products": int(ov["overlap_products"])}),
        ],
        {"overlap_products": int(ov["overlap_products"])},
        ["users", reviews, "sellers", offers],
    )


# 4-hop (5 tables)
def _build_mh4_01(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    catalog = _catalog_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle, c.category_path
        FROM users u
        JOIN {reviews} r ON r.user_id = u.user_id
        JOIN {catalog} c ON c.product_id = r.product_id
        JOIN {offers} o ON o.product_id = r.product_id
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
          AND c.category_path IS NOT NULL
          AND TRIM(c.category_path) <> ''
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    keyword = str(base["category_path"]).split(" > ")[0].strip().lower()
    if not keyword:
        return None
    r = _row(
        conn,
        f"""
        SELECT r.review_id, r.product_id
        FROM {reviews} r
        JOIN {catalog} c ON c.product_id = r.product_id
        WHERE r.user_id = :uid
          AND LOWER(COALESCE(c.category_path,'')) LIKE :needle
        ORDER BY r.created_at DESC LIMIT 1
        """,
        {"uid": base["user_id"], "needle": f"%{keyword}%"},
    )
    if not r:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": r["product_id"]})
    c = _row(conn, f"SELECT category_path, title_in_category FROM {catalog} WHERE product_id=:p LIMIT 1", {"p": r["product_id"]})
    o = _row(conn, f"SELECT offer_id, price, currency FROM {offers} WHERE product_id=:p ORDER BY captured_at DESC LIMIT 1", {"p": r["product_id"]})
    if not pm or not c or not o:
        return None
    return _instance(
        {"user_handle": base["user_handle"], "category_code": category_code, "category_path_keyword": keyword},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
            _step("s2", reviews, "latest review matching category keyword", {"user_id": base["user_id"], "keyword": keyword}, {"review_id": r["review_id"], "product_id": r["product_id"]}),
            _step("s3", "product_master", "validate product", {"product_id": r["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step("s4", catalog, "fetch category row", {"product_id": r["product_id"]}, {"category_path": c["category_path"], "title_in_category": c["title_in_category"]}),
            _step("s5", offers, "latest offer for product", {"product_id": r["product_id"]}, {"offer_id": o["offer_id"], "price": float(o["price"]), "currency": o["currency"]}),
        ],
        {"product_id": r["product_id"], "price": float(o["price"]), "currency": o["currency"]},
        ["users", reviews, "product_master", catalog, offers],
    )


def _build_mh4_02(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT s.seller_id, s.seller_name, b.brand_id, b.brand_name
        FROM sellers s
        JOIN {offers} o ON o.seller_id = s.seller_id
        JOIN product_master pm ON pm.product_id = o.product_id
        JOIN brands b ON b.brand_id = pm.brand_id
        JOIN {reviews} r ON r.product_id = pm.product_id
        GROUP BY s.seller_id, s.seller_name, b.brand_id, b.brand_name
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    pc = _row(conn, "SELECT COUNT(*) AS n FROM product_master WHERE brand_id=:bid", {"bid": base["brand_id"]})
    sc = _row(
        conn,
        f"""
        SELECT COUNT(DISTINCT o.product_id) AS n
        FROM {offers} o
        JOIN product_master pm ON pm.product_id = o.product_id
        WHERE o.seller_id = :sid AND pm.brand_id = :bid
        """,
        {"sid": base["seller_id"], "bid": base["brand_id"]},
    )
    top = _row(
        conn,
        f"""
        SELECT r.product_id, AVG(r.rating) AS avg_rating, COUNT(*) AS review_count
        FROM {reviews} r
        WHERE r.product_id IN (
          SELECT o.product_id
          FROM {offers} o
          JOIN product_master pm ON pm.product_id = o.product_id
          WHERE o.seller_id = :sid AND pm.brand_id = :bid
        )
        GROUP BY r.product_id
        ORDER BY avg_rating DESC, review_count DESC
        LIMIT 1
        """,
        {"sid": base["seller_id"], "bid": base["brand_id"]},
    )
    if not top:
        return None
    return _instance(
        {"seller_name": base["seller_name"], "brand_name": base["brand_name"], "category_code": category_code},
        [
            _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
            _step("s2", "brands", "resolve brand_name -> brand_id", {"brand_name": base["brand_name"]}, {"brand_id": base["brand_id"]}),
            _step("s3", "product_master", "count products in brand", {"brand_id": base["brand_id"]}, {"product_count": int(pc["n"])}),
            _step("s4", offers, "count seller products in brand", {"seller_id": base["seller_id"], "brand_id": base["brand_id"]}, {"seller_brand_products": int(sc["n"])}),
            _step("s5", reviews, "highest rated product in seller-brand intersection", {"seller_id": base["seller_id"], "brand_id": base["brand_id"]}, {"product_id": top["product_id"], "average_rating": float(top["avg_rating"]), "review_count": int(top["review_count"])}),
        ],
        {"product_id": top["product_id"], "average_rating": float(top["avg_rating"]), "review_count": int(top["review_count"])},
        ["sellers", "brands", "product_master", offers, reviews],
    )


def _build_mh4_03(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    catalog = _catalog_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT pa.alias, pa.entity_id AS product_id, u.user_id, u.user_handle
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        JOIN {reviews} r ON r.product_id = pa.entity_id
        JOIN users u ON u.user_id = r.user_id
        JOIN {catalog} c ON c.product_id = pa.entity_id
        WHERE pa.entity_type='product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
          AND u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    pm = _row(conn, "SELECT canonical_name FROM product_master WHERE product_id=:p", {"p": base["product_id"]})
    rv = _row(
        conn,
        f"""
        SELECT review_id, rating
        FROM {reviews}
        WHERE user_id = :uid AND product_id = :p
        ORDER BY created_at DESC LIMIT 1
        """,
        {"uid": base["user_id"], "p": base["product_id"]},
    )
    c = _row(conn, f"SELECT title_in_category, category_path FROM {catalog} WHERE product_id=:p LIMIT 1", {"p": base["product_id"]})
    if not pm or not rv or not c:
        return None
    return _instance(
        {"alias": base["alias"], "user_handle": base["user_handle"], "category_code": category_code},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": base["alias"]}, {"product_id": base["product_id"]}),
            _step("s2", "product_master", "validate product", {"product_id": base["product_id"]}, {"canonical_name": pm["canonical_name"]}),
            _step("s3", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
            _step("s4", reviews, "verify user reviewed product", {"user_id": base["user_id"], "product_id": base["product_id"]}, {"review_id": rv["review_id"], "rating": int(rv["rating"])}),
            _step("s5", catalog, "lookup catalog title/path", {"product_id": base["product_id"]}, {"title_in_category": c["title_in_category"], "category_path": c["category_path"]}),
        ],
        {"reviewed": True, "rating": int(rv["rating"]), "title_in_category": c["title_in_category"]},
        ["product_aliases", "product_master", "users", reviews, catalog],
    )


# 5-hop (6 tables)
def _build_mh5_01(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT u.user_id, u.user_handle, s.seller_id, s.seller_name
        FROM users u
        JOIN {reviews} r ON r.user_id = u.user_id
        JOIN {offers} o ON o.product_id = r.product_id
        JOIN sellers s ON s.seller_id = o.seller_id
        WHERE u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
        GROUP BY u.user_id, u.user_handle, s.seller_id, s.seller_name
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    top = _row(
        conn,
        f"""
        SELECT r.product_id, r.rating, o.offer_id, o.price, o.currency
        FROM {reviews} r
        JOIN {offers} o ON o.product_id = r.product_id
        WHERE r.user_id = :uid AND o.seller_id = :sid
        ORDER BY r.rating DESC, r.created_at DESC, o.captured_at DESC
        LIMIT 1
        """,
        {"uid": base["user_id"], "sid": base["seller_id"]},
    )
    if not top:
        return None
    pm = _row(conn, "SELECT canonical_name, brand_id FROM product_master WHERE product_id=:p", {"p": top["product_id"]})
    if not pm or pm["brand_id"] is None:
        return None
    b = _row(conn, "SELECT brand_name FROM brands WHERE brand_id=:bid", {"bid": pm["brand_id"]})
    if not b:
        return None
    return _instance(
        {"user_handle": base["user_handle"], "seller_name": base["seller_name"], "category_code": category_code},
        [
            _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
            _step("s2", reviews, "pick highest-rated reviewed product", {"user_id": base["user_id"]}, {"product_id": top["product_id"], "rating": int(top["rating"])}),
            _step("s3", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
            _step("s4", offers, "latest seller offer for selected product", {"seller_id": base["seller_id"], "product_id": top["product_id"]}, {"offer_id": top["offer_id"], "price": float(top["price"]), "currency": top["currency"]}),
            _step("s5", "product_master", "resolve product -> brand_id", {"product_id": top["product_id"]}, {"brand_id": pm["brand_id"], "canonical_name": pm["canonical_name"]}),
            _step("s6", "brands", "resolve brand_id -> brand_name", {"brand_id": pm["brand_id"]}, {"brand_name": b["brand_name"]}),
        ],
        {"product_id": top["product_id"], "brand_name": b["brand_name"], "price": float(top["price"]), "currency": top["currency"], "rating": int(top["rating"])},
        ["users", reviews, "sellers", offers, "product_master", "brands"],
    )


def _build_mh5_02(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    offers = _offers_table(category_code)
    catalog = _catalog_table(category_code)
    base = _row(
        conn,
        f"""
        SELECT pa.alias, pa.entity_id AS product_id, u.user_id, u.user_handle, s.seller_id, s.seller_name
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        JOIN {reviews} r ON r.product_id = pa.entity_id
        JOIN users u ON u.user_id = r.user_id
        JOIN {offers} o ON o.product_id = pa.entity_id
        JOIN sellers s ON s.seller_id = o.seller_id
        JOIN {catalog} c ON c.product_id = pa.entity_id
        WHERE pa.entity_type='product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
          AND u.user_handle IS NOT NULL
          AND TRIM(u.user_handle) <> ''
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not base:
        return None
    r = _row(
        conn,
        f"""
        SELECT review_id, rating
        FROM {reviews}
        WHERE user_id = :uid AND product_id = :p
        ORDER BY created_at DESC LIMIT 1
        """,
        {"uid": base["user_id"], "p": base["product_id"]},
    )
    o = _row(
        conn,
        f"""
        SELECT offer_id, price, currency
        FROM {offers}
        WHERE seller_id = :sid AND product_id = :p
        ORDER BY captured_at DESC LIMIT 1
        """,
        {"sid": base["seller_id"], "p": base["product_id"]},
    )
    c = _row(conn, f"SELECT category_path, title_in_category FROM {catalog} WHERE product_id=:p LIMIT 1", {"p": base["product_id"]})
    if not r or not o or not c:
        return None
    return _instance(
        {"alias": base["alias"], "user_handle": base["user_handle"], "seller_name": base["seller_name"], "category_code": category_code},
        [
            _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": base["alias"]}, {"product_id": base["product_id"]}),
            _step("s2", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
            _step("s3", reviews, "verify user reviewed product", {"user_id": base["user_id"], "product_id": base["product_id"]}, {"review_id": r["review_id"], "rating": int(r["rating"])}),
            _step("s4", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
            _step("s5", offers, "latest offer for seller+product", {"seller_id": base["seller_id"], "product_id": base["product_id"]}, {"offer_id": o["offer_id"], "price": float(o["price"]), "currency": o["currency"]}),
            _step("s6", catalog, "lookup category path", {"product_id": base["product_id"]}, {"category_path": c["category_path"], "title_in_category": c["title_in_category"]}),
        ],
        {"verified": True, "category_path": c["category_path"], "price": float(o["price"]), "currency": o["currency"]},
        ["product_aliases", "users", reviews, "sellers", offers, catalog],
    )


# single-answer templates (1 table)
def _build_sa_01(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(conn, "SELECT user_id, user_handle FROM users WHERE user_handle IS NOT NULL AND TRIM(user_handle)<>'' ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"user_handle": row["user_handle"]}, [_step("s1", "users", "lookup user_id by handle", {"user_handle": row["user_handle"]}, {"user_id": row["user_id"]})], {"user_id": row["user_id"]}, ["users"])


def _build_sa_02(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(conn, "SELECT user_id, user_handle FROM users ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"user_id": row["user_id"]}, [_step("s1", "users", "lookup user_handle by id", {"user_id": row["user_id"]}, {"user_handle": row["user_handle"]})], {"user_handle": row["user_handle"]}, ["users"])


def _build_sa_03(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(conn, "SELECT seller_id, seller_name FROM sellers ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"seller_name": row["seller_name"]}, [_step("s1", "sellers", "lookup seller_id by name", {"seller_name": row["seller_name"]}, {"seller_id": row["seller_id"]})], {"seller_id": row["seller_id"]}, ["sellers"])


def _build_sa_04(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(conn, "SELECT brand_id, brand_name FROM brands ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"brand_name": row["brand_name"]}, [_step("s1", "brands", "lookup brand_id by name", {"brand_name": row["brand_name"]}, {"brand_id": row["brand_id"]})], {"brand_id": row["brand_id"]}, ["brands"])


def _build_sa_05(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(conn, "SELECT product_id, canonical_name FROM product_master ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"product_id": row["product_id"]}, [_step("s1", "product_master", "lookup canonical_name by product_id", {"product_id": row["product_id"]}, {"canonical_name": row["canonical_name"]})], {"canonical_name": row["canonical_name"]}, ["product_master"])


def _build_sa_06(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(conn, "SELECT product_id, canonical_name FROM product_master ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"canonical_name": row["canonical_name"]}, [_step("s1", "product_master", "lookup product_id by canonical_name", {"canonical_name": row["canonical_name"]}, {"product_id": row["product_id"]})], {"product_id": row["product_id"]}, ["product_master"])


def _build_sa_07(conn: Connection, _category_code: str | None) -> dict[str, Any] | None:
    row = _row(
        conn,
        """
        SELECT pa.alias, pa.entity_id
        FROM product_aliases pa
        JOIN product_master pm ON pm.product_id = pa.entity_id
        WHERE pa.entity_type='product'
          AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
        ORDER BY RANDOM() LIMIT 1
        """,
    )
    if not row:
        return None
    return _instance({"alias": row["alias"]}, [_step("s1", "product_aliases", "lookup product_id by alias", {"alias": row["alias"]}, {"product_id": row["entity_id"]})], {"product_id": row["entity_id"]}, ["product_aliases"])


def _build_sa_08(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    catalog = _catalog_table(category_code)
    row = _row(conn, f"SELECT product_id, category_path FROM {catalog} ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"product_id": row["product_id"], "category_code": category_code}, [_step("s1", catalog, "lookup category_path by product_id", {"product_id": row["product_id"]}, {"category_path": row["category_path"]})], {"category_path": row["category_path"]}, [catalog])


def _build_sa_09(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    reviews = _reviews_table(category_code)
    row = _row(conn, f"SELECT review_id, rating FROM {reviews} ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"review_id": row["review_id"], "category_code": category_code}, [_step("s1", reviews, "lookup rating by review_id", {"review_id": row["review_id"]}, {"rating": int(row["rating"])})], {"rating": int(row["rating"])}, [reviews])


def _build_sa_10(conn: Connection, category_code: str | None) -> dict[str, Any] | None:
    if category_code is None:
        return None
    offers = _offers_table(category_code)
    row = _row(conn, f"SELECT offer_id, price, currency FROM {offers} ORDER BY RANDOM() LIMIT 1")
    if not row:
        return None
    return _instance({"offer_id": row["offer_id"], "category_code": category_code}, [_step("s1", offers, "lookup price/currency by offer_id", {"offer_id": row["offer_id"]}, {"price": float(row["price"]), "currency": row["currency"]})], {"price": float(row["price"]), "currency": row["currency"]}, [offers])


def build_chain_templates() -> list[ChainTemplate]:
    return [
        ChainTemplate("mh1_01", "Latest Rating By User Handle", "multi_hop", 1, "Resolve user handle to user_id, then find latest review in category.", True, ["users", "reviews_{category}"], ["user_handle", "category_code"], ["rating", "review_id"], _build_mh1_01),
        ChainTemplate("mh1_02", "Latest Offer For Seller+Product", "multi_hop", 1, "Resolve seller name to seller_id, then get latest offer for product.", True, ["sellers", "offers_{category}"], ["seller_name", "product_id", "category_code"], ["offer_id", "price", "currency"], _build_mh1_02),
        ChainTemplate("mh1_03", "Brand Product Count", "multi_hop", 1, "Resolve brand then count products.", False, ["brands", "product_master"], ["brand_name"], ["product_count"], _build_mh1_03),
        ChainTemplate("mh1_04", "Product Category Details", "multi_hop", 1, "Validate product then fetch category row.", True, ["product_master", "catalog_{category}"], ["product_id", "category_code"], ["category_path", "title_in_category"], _build_mh1_04),
        ChainTemplate("mh1_05", "Alias To Canonical Product", "multi_hop", 1, "Resolve product alias then canonical name.", False, ["product_aliases", "product_master"], ["alias"], ["product_id", "canonical_name"], _build_mh1_05),
        ChainTemplate("mh2_01", "User Highest Rated Product", "multi_hop", 2, "User -> best review in category -> canonical product.", True, ["users", "reviews_{category}", "product_master"], ["user_handle", "category_code"], ["product_id", "canonical_name", "rating"], _build_mh2_01),
        ChainTemplate("mh2_02", "Seller Cheapest Product", "multi_hop", 2, "Seller -> cheapest offer in category -> canonical product.", True, ["sellers", "offers_{category}", "product_master"], ["seller_name", "category_code"], ["product_id", "canonical_name", "price", "currency"], _build_mh2_02),
        ChainTemplate("mh2_03", "Brand Average Rating In Category", "multi_hop", 2, "Brand -> products -> avg rating in category reviews.", True, ["brands", "product_master", "reviews_{category}"], ["brand_name", "category_code"], ["average_rating", "review_count"], _build_mh2_03),
        ChainTemplate("mh2_04", "Alias To Latest Offer", "multi_hop", 2, "Alias -> product -> latest category offer.", True, ["product_aliases", "product_master", "offers_{category}"], ["alias", "category_code"], ["offer_id", "price", "currency"], _build_mh2_04),
        ChainTemplate("mh2_05", "User Reviewed Min-Price Sum", "multi_hop", 2, "User -> reviewed products -> sum of per-product min offers.", True, ["users", "reviews_{category}", "offers_{category}"], ["user_handle", "category_code"], ["total_min_price", "overlap_products"], _build_mh2_05),
        ChainTemplate("mh3_01", "Brand Of User Latest Reviewed Product", "multi_hop", 3, "User -> latest review -> product -> brand.", True, ["users", "reviews_{category}", "product_master", "brands"], ["user_handle", "category_code"], ["brand_name", "product_id"], _build_mh3_01),
        ChainTemplate("mh3_02", "Category Path Of Seller Cheapest Product", "multi_hop", 3, "Seller -> cheapest offer -> product -> category row.", True, ["sellers", "offers_{category}", "product_master", "catalog_{category}"], ["seller_name", "category_code"], ["category_path", "title_in_category", "price"], _build_mh3_02),
        ChainTemplate("mh3_03", "Latest Reviewer For Alias Product", "multi_hop", 3, "Alias -> product -> latest review -> user handle.", True, ["product_aliases", "product_master", "reviews_{category}", "users"], ["alias", "category_code"], ["user_handle", "rating", "review_id"], _build_mh3_03),
        ChainTemplate("mh3_04", "Lowest Price Seller For Brand", "multi_hop", 3, "Brand -> brand products -> lowest category offer -> seller.", True, ["brands", "product_master", "offers_{category}", "sellers"], ["brand_name", "category_code"], ["seller_name", "price", "currency"], _build_mh3_04),
        ChainTemplate("mh3_05", "User/Seller Product Overlap", "multi_hop", 3, "User reviews + seller offers intersection count.", True, ["users", "reviews_{category}", "sellers", "offers_{category}"], ["user_handle", "seller_name", "category_code"], ["overlap_products"], _build_mh3_05),
        ChainTemplate("mh4_01", "Latest Offer For User Keyword-Matching Review", "multi_hop", 4, "User -> keyword-matched latest review -> product -> catalog -> offer.", True, ["users", "reviews_{category}", "product_master", "catalog_{category}", "offers_{category}"], ["user_handle", "category_code", "category_path_keyword"], ["product_id", "price", "currency"], _build_mh4_01),
        ChainTemplate("mh4_02", "Top Rated Seller+Brand Product", "multi_hop", 4, "Seller + brand constraints -> top-rated category product.", True, ["sellers", "brands", "product_master", "offers_{category}", "reviews_{category}"], ["seller_name", "brand_name", "category_code"], ["product_id", "average_rating", "review_count"], _build_mh4_02),
        ChainTemplate("mh4_03", "Alias+User Review Verification With Catalog Title", "multi_hop", 4, "Alias + user verification in reviews + category title.", True, ["product_aliases", "product_master", "users", "reviews_{category}", "catalog_{category}"], ["alias", "user_handle", "category_code"], ["reviewed", "rating", "title_in_category"], _build_mh4_03),
        ChainTemplate("mh5_01", "User+Seller Highest-Rated Shared Product", "multi_hop", 5, "User+seller intersection -> top-rated shared product -> brand + offer.", True, ["users", "reviews_{category}", "sellers", "offers_{category}", "product_master", "brands"], ["user_handle", "seller_name", "category_code"], ["product_id", "brand_name", "price", "currency", "rating"], _build_mh5_01),
        ChainTemplate("mh5_02", "Alias+User+Seller Product Consistency", "multi_hop", 5, "Alias + user review + seller offer must match same product then category path.", True, ["product_aliases", "users", "reviews_{category}", "sellers", "offers_{category}", "catalog_{category}"], ["alias", "user_handle", "seller_name", "category_code"], ["verified", "category_path", "price", "currency"], _build_mh5_02),
        ChainTemplate("sa_01", "User Handle -> User ID", "single_answer", 0, "Direct users lookup.", False, ["users"], ["user_handle"], ["user_id"], _build_sa_01),
        ChainTemplate("sa_02", "User ID -> User Handle", "single_answer", 0, "Direct users lookup.", False, ["users"], ["user_id"], ["user_handle"], _build_sa_02),
        ChainTemplate("sa_03", "Seller Name -> Seller ID", "single_answer", 0, "Direct sellers lookup.", False, ["sellers"], ["seller_name"], ["seller_id"], _build_sa_03),
        ChainTemplate("sa_04", "Brand Name -> Brand ID", "single_answer", 0, "Direct brands lookup.", False, ["brands"], ["brand_name"], ["brand_id"], _build_sa_04),
        ChainTemplate("sa_05", "Product ID -> Canonical Name", "single_answer", 0, "Direct product lookup.", False, ["product_master"], ["product_id"], ["canonical_name"], _build_sa_05),
        ChainTemplate("sa_06", "Canonical Name -> Product ID", "single_answer", 0, "Direct product lookup.", False, ["product_master"], ["canonical_name"], ["product_id"], _build_sa_06),
        ChainTemplate("sa_07", "Alias -> Product ID", "single_answer", 0, "Direct alias lookup.", False, ["product_aliases"], ["alias"], ["product_id"], _build_sa_07),
        ChainTemplate("sa_08", "Product -> Category Path", "single_answer", 0, "Direct category catalog lookup.", True, ["catalog_{category}"], ["product_id", "category_code"], ["category_path"], _build_sa_08),
        ChainTemplate("sa_09", "Review ID -> Rating", "single_answer", 0, "Direct review lookup.", True, ["reviews_{category}"], ["review_id", "category_code"], ["rating"], _build_sa_09),
        ChainTemplate("sa_10", "Offer ID -> Price", "single_answer", 0, "Direct offer lookup.", True, ["offers_{category}"], ["offer_id", "category_code"], ["price", "currency"], _build_sa_10),
    ]


def _template_json(template: ChainTemplate) -> dict[str, Any]:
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


def write_template_catalog(path: str | Path, templates: Sequence[ChainTemplate]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _utc_now_iso(),
        "template_count": len(templates),
        "templates": [_template_json(template) for template in templates],
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_chain_instances(path: str | Path, instances: Sequence[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in instances:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_chain_instances(
    *,
    engine: Engine,
    templates: Sequence[ChainTemplate],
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

    rng = random.Random(seed)
    all_rows: list[dict[str, Any]] = []
    per_template: list[dict[str, Any]] = []
    with engine.connect() as conn:
        for template in templates:
            rows: list[dict[str, Any]] = []
            seen: set[str] = set()
            attempts = 0
            while len(rows) < instances_per_template and attempts < max_attempts_per_template:
                attempts += 1
                category = rng.choice(categories) if template.category_scoped else None
                payload = template.builder(conn, category)
                if payload is None:
                    continue
                dedupe_key = json.dumps(
                    {
                        "template_id": template.template_id,
                        "category_code": category,
                        "start_inputs": payload["start_inputs"],
                    },
                    sort_keys=True,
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
                }
                rows.append(row)
            all_rows.extend(rows)
            per_template.append(
                {
                    "template_id": template.template_id,
                    "requested": instances_per_template,
                    "generated": len(rows),
                    "attempts": attempts,
                }
            )
    summary = {
        "generated_at": _utc_now_iso(),
        "seed": seed,
        "instances_per_template": instances_per_template,
        "templates_total": len(templates),
        "instances_total": len(all_rows),
        "per_template": per_template,
    }
    return all_rows, summary


def regenerate_alias_template_instances(
    *,
    engine: Engine,
    rows: Sequence[dict[str, Any]],
    alias_template_ids: Sequence[str] | None = None,
    max_attempts_per_instance: int = 300,
    seed: int = 42,
    clear_question_fields: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if max_attempts_per_instance <= 0:
        raise ValueError("max_attempts_per_instance must be > 0")

    target_templates = set(alias_template_ids or ALIAS_TEMPLATE_IDS)
    template_map = {template.template_id: template for template in build_chain_templates()}
    out_rows: list[dict[str, Any]] = []

    cleared_fields = [
        "question",
        "question_variant",
        "question_generation_error",
        "question_variant_generation_error",
        "question_flagged",
        "question_flag_reason",
        "question_flag_updated_at",
    ]

    regenerated = 0
    failed = 0
    skipped = 0
    total_attempts = 0
    seen_keys: set[str] = set()
    per_template: dict[str, dict[str, int]] = {}

    with engine.connect() as conn:
        for row in rows:
            next_row = dict(row)
            template_id = str(next_row.get("template_id") or "")
            if template_id not in target_templates:
                skipped += 1
                out_rows.append(next_row)
                continue

            template = template_map.get(template_id)
            if template is None:
                failed += 1
                out_rows.append(next_row)
                continue

            category = str(next_row.get("category_code")) if template.category_scoped else None
            template_stats = per_template.setdefault(template_id, {"regenerated": 0, "failed": 0})

            payload: dict[str, Any] | None = None
            attempts = 0
            while attempts < max_attempts_per_instance:
                attempts += 1
                candidate = template.builder(conn, category)
                if candidate is None:
                    continue
                dedupe_key = json.dumps(
                    {
                        "template_id": template_id,
                        "category_code": category,
                        "start_inputs": candidate["start_inputs"],
                    },
                    sort_keys=True,
                )
                if dedupe_key in seen_keys:
                    continue
                payload = candidate
                seen_keys.add(dedupe_key)
                break

            total_attempts += attempts
            if payload is None:
                failed += 1
                template_stats["failed"] += 1
                out_rows.append(next_row)
                continue

            next_row["category_code"] = category
            next_row["start_inputs"] = payload["start_inputs"]
            next_row["logic_chain"] = payload["logic_chain"]
            next_row["final_answer"] = payload["final_answer"]
            next_row["tables_used"] = payload["tables_used"]
            if clear_question_fields:
                for key in cleared_fields:
                    next_row.pop(key, None)

            regenerated += 1
            template_stats["regenerated"] += 1
            out_rows.append(next_row)

    summary = {
        "generated_at": _utc_now_iso(),
        "seed": seed,
        "target_templates": sorted(target_templates),
        "rows_total": len(rows),
        "rows_regenerated": regenerated,
        "rows_failed": failed,
        "rows_skipped": skipped,
        "max_attempts_per_instance": max_attempts_per_instance,
        "total_attempts": total_attempts,
        "clear_question_fields": bool(clear_question_fields),
        "per_template": per_template,
    }
    return out_rows, summary
