from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from benchmark.db.models import CATEGORY_CODES

from .chain_pipeline import ChainTemplate, generate_chain_instances

TEST_GROUP = "test_multi_hop"

REVIEW_ORDER_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("latest", "Latest Review", "r2.created_at DESC, r2.review_id DESC"),
    ("earliest", "Earliest Review", "r2.created_at ASC, r2.review_id ASC"),
    ("highest_rating", "Highest-Rated Review", "r2.rating DESC, r2.created_at DESC, r2.review_id DESC"),
    ("lowest_rating", "Lowest-Rated Review", "r2.rating ASC, r2.created_at DESC, r2.review_id DESC"),
    (
        "longest_summary",
        "Longest-Summary Review",
        "LENGTH(COALESCE(r2.summary, '')) DESC, r2.created_at DESC, r2.review_id DESC",
    ),
)

OFFER_ORDER_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("cheapest", "Cheapest Offer", "o2.price ASC, o2.captured_at DESC, o2.offer_id DESC"),
    ("most_expensive", "Most-Expensive Offer", "o2.price DESC, o2.captured_at DESC, o2.offer_id DESC"),
    ("latest_offer", "Latest Offer", "o2.captured_at DESC, o2.offer_id DESC"),
    ("earliest_offer", "Earliest Offer", "o2.captured_at ASC, o2.offer_id ASC"),
    ("price_time_mix", "Low-Price Early Offer", "o2.price ASC, o2.captured_at ASC, o2.offer_id ASC"),
)

BRAND_PRODUCT_ORDER_VARIANTS: tuple[tuple[str, str, str], ...] = (
    (
        "most_reviewed",
        "Most-Reviewed Brand Product",
        "COUNT(*) DESC, AVG(r2.rating) DESC, MAX(r2.created_at) DESC",
    ),
    (
        "best_rated",
        "Best-Rated Brand Product",
        "AVG(r2.rating) DESC, COUNT(*) DESC, MAX(r2.created_at) DESC",
    ),
    (
        "worst_rated",
        "Worst-Rated Brand Product",
        "AVG(r2.rating) ASC, COUNT(*) DESC, MAX(r2.created_at) DESC",
    ),
    (
        "latest_reviewed",
        "Latest-Reviewed Brand Product",
        "MAX(r2.created_at) DESC, COUNT(*) DESC",
    ),
    (
        "earliest_reviewed",
        "Earliest-Reviewed Brand Product",
        "MIN(r2.created_at) ASC, COUNT(*) DESC",
    ),
)

REGION_METRIC_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("popular", "Most Popular In Region", "review_count DESC, avg_rating DESC"),
    ("best_region_rating", "Best Rated In Region", "avg_rating DESC, review_count DESC"),
    ("lowest_region_rating", "Lowest Rated In Region", "avg_rating ASC, review_count DESC"),
    ("lowest_region_price", "Lowest Min-Price In Region", "min_price ASC, review_count DESC"),
    ("highest_region_price", "Highest Max-Price In Region", "max_price DESC, review_count DESC"),
)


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


def _step(
    step_id: str,
    table: str,
    action: str,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
) -> dict[str, Any]:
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
) -> dict[str, Any]:
    return {
        "start_inputs": start_inputs,
        "logic_chain": logic_chain,
        "final_answer": final_answer,
        "tables_used": tables_used,
    }


def _as_int(value: Any) -> int:
    return int(value)


def _as_float(value: Any) -> float:
    return float(value)


def _family_user_review_to_lowest_offer() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, review_order) in enumerate(REVIEW_ORDER_VARIANTS, start=1):
        template_id = f"tmh3_uao_{index:02d}"
        title = f"User Review To Lowest Offer ({label})"
        description = f"Resolve user handle, pick {label.lower()} in category, then fetch product and lowest offer."

        def builder(conn: Connection, category_code: str | None, *, review_order_sql: str = review_order, review_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    u.user_id,
                    u.user_handle,
                    r.review_id,
                    r.product_id,
                    r.rating,
                    pm.canonical_name,
                    o.offer_id,
                    o.price,
                    o.currency
                FROM users u
                JOIN {reviews} r ON r.user_id = u.user_id
                JOIN product_master pm ON pm.product_id = r.product_id
                JOIN {offers} o ON o.product_id = r.product_id
                WHERE u.user_handle IS NOT NULL
                  AND TRIM(u.user_handle) <> ''
                  AND r.review_id = (
                      SELECT r2.review_id
                      FROM {reviews} r2
                      WHERE r2.user_id = u.user_id
                      ORDER BY {review_order_sql}
                      LIMIT 1
                  )
                  AND o.offer_id = (
                      SELECT o2.offer_id
                      FROM {offers} o2
                      WHERE o2.product_id = r.product_id
                      ORDER BY o2.price ASC, o2.captured_at DESC, o2.offer_id DESC
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"user_handle": base["user_handle"], "category_code": category_code},
                [
                    _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
                    _step(
                        "s2",
                        reviews,
                        f"select {review_label.lower()} for user",
                        {"user_id": base["user_id"]},
                        {"review_id": base["review_id"], "product_id": base["product_id"], "rating": _as_int(base["rating"])} ,
                    ),
                    _step("s3", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                    _step(
                        "s4",
                        offers,
                        "select lowest-price offer for product",
                        {"product_id": base["product_id"]},
                        {"offer_id": base["offer_id"], "price": _as_float(base["price"]), "currency": base["currency"]},
                    ),
                ],
                {
                    "review_id": base["review_id"],
                    "canonical_name": base["canonical_name"],
                    "rating": _as_int(base["rating"]),
                    "min_price": _as_float(base["price"]),
                    "currency": base["currency"],
                },
                ["users", reviews, "product_master", offers],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=3,
                description=description,
                category_scoped=True,
                tables=["users", "reviews_{category}", "product_master", "offers_{category}"],
                start_fields=["user_handle", "category_code"],
                answer_fields=["review_id", "canonical_name", "rating", "min_price", "currency"],
                builder=builder,
            )
        )
    return templates


def _family_seller_offer_to_review_stats() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, offer_order) in enumerate(OFFER_ORDER_VARIANTS, start=1):
        template_id = f"tmh3_sor_{index:02d}"
        title = f"Seller Offer To Product Review Stats ({label})"
        description = f"Resolve seller, pick {label.lower()} in category, then compute product rating stats."

        def builder(conn: Connection, category_code: str | None, *, offer_order_sql: str = offer_order, offer_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            offers = _offers_table(category_code)
            reviews = _reviews_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    s.seller_id,
                    s.seller_name,
                    o.offer_id,
                    o.product_id,
                    o.price,
                    o.currency,
                    pm.canonical_name,
                    ROUND(AVG(r.rating), 3) AS avg_rating,
                    COUNT(r.review_id) AS review_count
                FROM sellers s
                JOIN {offers} o ON o.seller_id = s.seller_id
                JOIN product_master pm ON pm.product_id = o.product_id
                JOIN {reviews} r ON r.product_id = o.product_id
                WHERE o.offer_id = (
                    SELECT o2.offer_id
                    FROM {offers} o2
                    WHERE o2.seller_id = s.seller_id
                    ORDER BY {offer_order_sql}
                    LIMIT 1
                )
                GROUP BY
                    s.seller_id, s.seller_name, o.offer_id, o.product_id, o.price, o.currency, pm.canonical_name
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"seller_name": base["seller_name"], "category_code": category_code},
                [
                    _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
                    _step(
                        "s2",
                        offers,
                        f"select seller {offer_label.lower()}",
                        {"seller_id": base["seller_id"]},
                        {
                            "offer_id": base["offer_id"],
                            "product_id": base["product_id"],
                            "price": _as_float(base["price"]),
                            "currency": base["currency"],
                        },
                    ),
                    _step(
                        "s3",
                        reviews,
                        "aggregate review stats by product_id",
                        {"product_id": base["product_id"]},
                        {"avg_rating": _as_float(base["avg_rating"]), "review_count": _as_int(base["review_count"])} ,
                    ),
                    _step("s4", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                ],
                {
                    "offer_id": base["offer_id"],
                    "canonical_name": base["canonical_name"],
                    "price": _as_float(base["price"]),
                    "currency": base["currency"],
                    "avg_rating": _as_float(base["avg_rating"]),
                    "review_count": _as_int(base["review_count"]),
                },
                ["sellers", offers, reviews, "product_master"],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=3,
                description=description,
                category_scoped=True,
                tables=["sellers", "offers_{category}", "reviews_{category}", "product_master"],
                start_fields=["seller_name", "category_code"],
                answer_fields=["offer_id", "canonical_name", "price", "currency", "avg_rating", "review_count"],
                builder=builder,
            )
        )
    return templates


def _family_brand_to_catalog_review_stats() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, product_order) in enumerate(BRAND_PRODUCT_ORDER_VARIANTS, start=1):
        template_id = f"tmh3_brc_{index:02d}"
        title = f"Brand Product To Catalog Stats ({label})"
        description = f"Resolve brand and select {label.lower()} in category, then return catalog and review stats."

        def builder(conn: Connection, category_code: str | None, *, product_order_sql: str = product_order, product_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            catalog = _catalog_table(category_code)
            reviews = _reviews_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    b.brand_id,
                    b.brand_name,
                    pm.product_id,
                    pm.canonical_name,
                    c.category_path,
                    c.title_in_category,
                    stats.review_count,
                    stats.avg_rating
                FROM brands b
                JOIN product_master pm ON pm.brand_id = b.brand_id
                JOIN {catalog} c ON c.product_id = pm.product_id
                JOIN (
                    SELECT
                        r.product_id,
                        COUNT(*) AS review_count,
                        ROUND(AVG(r.rating), 3) AS avg_rating,
                        MAX(r.created_at) AS latest_review_at,
                        MIN(r.created_at) AS earliest_review_at
                    FROM {reviews} r
                    GROUP BY r.product_id
                ) stats ON stats.product_id = pm.product_id
                WHERE pm.product_id = (
                    SELECT pm2.product_id
                    FROM product_master pm2
                    JOIN {reviews} r2 ON r2.product_id = pm2.product_id
                    WHERE pm2.brand_id = b.brand_id
                    GROUP BY pm2.product_id
                    ORDER BY {product_order_sql}
                    LIMIT 1
                )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"brand_name": base["brand_name"], "category_code": category_code},
                [
                    _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": base["brand_name"]}, {"brand_id": base["brand_id"]}),
                    _step(
                        "s2",
                        reviews,
                        f"select {product_label.lower()} for brand",
                        {"brand_id": base["brand_id"]},
                        {"product_id": base["product_id"], "review_count": _as_int(base["review_count"]), "avg_rating": _as_float(base["avg_rating"])} ,
                    ),
                    _step("s3", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                    _step(
                        "s4",
                        catalog,
                        "lookup catalog row by product_id",
                        {"product_id": base["product_id"]},
                        {"category_path": base["category_path"], "title_in_category": base["title_in_category"]},
                    ),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "category_path": base["category_path"],
                    "title_in_category": base["title_in_category"],
                    "review_count": _as_int(base["review_count"]),
                    "avg_rating": _as_float(base["avg_rating"]),
                },
                ["brands", reviews, "product_master", catalog],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=3,
                description=description,
                category_scoped=True,
                tables=["brands", "reviews_{category}", "product_master", "catalog_{category}"],
                start_fields=["brand_name", "category_code"],
                answer_fields=["canonical_name", "category_path", "title_in_category", "review_count", "avg_rating"],
                builder=builder,
            )
        )
    return templates

def _family_alias_product_seller() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, offer_order) in enumerate(OFFER_ORDER_VARIANTS, start=1):
        template_id = f"tmh4_aps_{index:02d}"
        title = f"Alias Product To Seller Stats ({label})"
        description = f"Resolve product alias, compute review stats, and pick {label.lower()} in category."

        def builder(conn: Connection, category_code: str | None, *, offer_order_sql: str = offer_order, offer_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    pa.alias,
                    pa.entity_id AS product_id,
                    pm.canonical_name,
                    b.brand_name,
                    agg.review_count,
                    agg.avg_rating,
                    s.seller_id,
                    s.seller_name,
                    o.offer_id,
                    o.price,
                    o.currency
                FROM product_aliases pa
                JOIN product_master pm ON pm.product_id = pa.entity_id
                JOIN brands b ON b.brand_id = pm.brand_id
                JOIN (
                    SELECT
                        r.product_id,
                        COUNT(*) AS review_count,
                        ROUND(AVG(r.rating), 3) AS avg_rating
                    FROM {reviews} r
                    GROUP BY r.product_id
                ) agg ON agg.product_id = pa.entity_id
                JOIN {offers} o ON o.product_id = pa.entity_id
                JOIN sellers s ON s.seller_id = o.seller_id
                WHERE pa.entity_type = 'product'
                  AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
                  AND o.offer_id = (
                      SELECT o2.offer_id
                      FROM {offers} o2
                      WHERE o2.product_id = pa.entity_id
                      ORDER BY {offer_order_sql}
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"alias": base["alias"], "category_code": category_code},
                [
                    _step("s1", "product_aliases", "resolve alias -> product_id", {"alias": base["alias"]}, {"product_id": base["product_id"]}),
                    _step(
                        "s2",
                        "product_master",
                        "lookup canonical_name and brand by product_id",
                        {"product_id": base["product_id"]},
                        {"canonical_name": base["canonical_name"], "brand_name": base["brand_name"]},
                    ),
                    _step(
                        "s3",
                        reviews,
                        "aggregate review stats by product_id",
                        {"product_id": base["product_id"]},
                        {"review_count": _as_int(base["review_count"]), "avg_rating": _as_float(base["avg_rating"])} ,
                    ),
                    _step(
                        "s4",
                        offers,
                        f"select {offer_label.lower()} for product",
                        {"product_id": base["product_id"]},
                        {
                            "offer_id": base["offer_id"],
                            "seller_id": base["seller_id"],
                            "price": _as_float(base["price"]),
                            "currency": base["currency"],
                        },
                    ),
                    _step("s5", "sellers", "resolve seller_id -> seller_name", {"seller_id": base["seller_id"]}, {"seller_name": base["seller_name"]}),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "brand_name": base["brand_name"],
                    "seller_name": base["seller_name"],
                    "price": _as_float(base["price"]),
                    "currency": base["currency"],
                    "review_count": _as_int(base["review_count"]),
                    "avg_rating": _as_float(base["avg_rating"]),
                },
                ["product_aliases", "product_master", reviews, offers, "sellers"],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["product_aliases", "product_master", "reviews_{category}", "offers_{category}", "sellers"],
                start_fields=["alias", "category_code"],
                answer_fields=["canonical_name", "brand_name", "seller_name", "price", "currency", "review_count", "avg_rating"],
                builder=builder,
            )
        )
    return templates


def _family_user_seller_overlap() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, review_order) in enumerate(REVIEW_ORDER_VARIANTS, start=1):
        template_id = f"tmh4_uso_{index:02d}"
        title = f"User-Seller Shared Product ({label})"
        description = f"Resolve user and seller, select shared product via {label.lower()}, then return latest seller offer."

        def builder(conn: Connection, category_code: str | None, *, review_order_sql: str = review_order, review_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    u.user_id,
                    u.user_handle,
                    s.seller_id,
                    s.seller_name,
                    r.review_id,
                    r.product_id,
                    r.rating,
                    pm.canonical_name,
                    o.offer_id,
                    o.price,
                    o.currency
                FROM {reviews} r
                JOIN users u ON u.user_id = r.user_id
                JOIN {offers} o ON o.product_id = r.product_id
                JOIN sellers s ON s.seller_id = o.seller_id
                JOIN product_master pm ON pm.product_id = r.product_id
                WHERE u.user_handle IS NOT NULL
                  AND TRIM(u.user_handle) <> ''
                  AND r.review_id = (
                      SELECT r2.review_id
                      FROM {reviews} r2
                      JOIN {offers} o2 ON o2.product_id = r2.product_id
                      WHERE r2.user_id = u.user_id
                        AND o2.seller_id = s.seller_id
                      ORDER BY {review_order_sql}
                      LIMIT 1
                  )
                  AND o.offer_id = (
                      SELECT o3.offer_id
                      FROM {offers} o3
                      WHERE o3.seller_id = s.seller_id
                        AND o3.product_id = r.product_id
                      ORDER BY o3.captured_at DESC, o3.offer_id DESC
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {
                    "user_handle": base["user_handle"],
                    "seller_name": base["seller_name"],
                    "category_code": category_code,
                },
                [
                    _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
                    _step("s2", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
                    _step(
                        "s3",
                        reviews,
                        f"select shared product from user's {review_label.lower()}",
                        {"user_id": base["user_id"], "seller_id": base["seller_id"]},
                        {"review_id": base["review_id"], "product_id": base["product_id"], "rating": _as_int(base["rating"])} ,
                    ),
                    _step(
                        "s4",
                        offers,
                        "select latest seller offer for shared product",
                        {"seller_id": base["seller_id"], "product_id": base["product_id"]},
                        {"offer_id": base["offer_id"], "price": _as_float(base["price"]), "currency": base["currency"]},
                    ),
                    _step("s5", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                ],
                {
                    "review_id": base["review_id"],
                    "canonical_name": base["canonical_name"],
                    "rating": _as_int(base["rating"]),
                    "price": _as_float(base["price"]),
                    "currency": base["currency"],
                },
                ["users", "sellers", reviews, offers, "product_master"],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["users", "sellers", "reviews_{category}", "offers_{category}", "product_master"],
                start_fields=["user_handle", "seller_name", "category_code"],
                answer_fields=["review_id", "canonical_name", "rating", "price", "currency"],
                builder=builder,
            )
        )
    return templates


def _family_user_review_to_brand_stats() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, review_order) in enumerate(REVIEW_ORDER_VARIANTS, start=1):
        template_id = f"tmh4_ubr_{index:02d}"
        title = f"User Review To Brand Price Stats ({label})"
        description = f"Resolve user and {label.lower()} in category, then return brand-level product and offer stats."

        def builder(conn: Connection, category_code: str | None, *, review_order_sql: str = review_order, review_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    u.user_id,
                    u.user_handle,
                    r.review_id,
                    r.product_id,
                    r.rating,
                    pm.canonical_name,
                    pm.brand_id,
                    b.brand_name,
                    bs.product_count,
                    ps.avg_price,
                    ps.min_price,
                    ps.max_price
                FROM users u
                JOIN {reviews} r ON r.user_id = u.user_id
                JOIN product_master pm ON pm.product_id = r.product_id
                JOIN brands b ON b.brand_id = pm.brand_id
                JOIN (
                    SELECT brand_id, COUNT(*) AS product_count
                    FROM product_master
                    WHERE brand_id IS NOT NULL
                    GROUP BY brand_id
                ) bs ON bs.brand_id = pm.brand_id
                JOIN (
                    SELECT
                        pm2.brand_id AS brand_id,
                        ROUND(AVG(o.price), 3) AS avg_price,
                        MIN(o.price) AS min_price,
                        MAX(o.price) AS max_price
                    FROM product_master pm2
                    JOIN {offers} o ON o.product_id = pm2.product_id
                    WHERE pm2.brand_id IS NOT NULL
                    GROUP BY pm2.brand_id
                ) ps ON ps.brand_id = pm.brand_id
                WHERE u.user_handle IS NOT NULL
                  AND TRIM(u.user_handle) <> ''
                  AND r.review_id = (
                      SELECT r2.review_id
                      FROM {reviews} r2
                      WHERE r2.user_id = u.user_id
                      ORDER BY {review_order_sql}
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"user_handle": base["user_handle"], "category_code": category_code},
                [
                    _step("s1", "users", "resolve user_handle -> user_id", {"user_handle": base["user_handle"]}, {"user_id": base["user_id"]}),
                    _step(
                        "s2",
                        reviews,
                        f"select user's {review_label.lower()}",
                        {"user_id": base["user_id"]},
                        {"review_id": base["review_id"], "product_id": base["product_id"], "rating": _as_int(base["rating"])} ,
                    ),
                    _step(
                        "s3",
                        "product_master",
                        "lookup product and brand ids",
                        {"product_id": base["product_id"]},
                        {"canonical_name": base["canonical_name"], "brand_id": base["brand_id"]},
                    ),
                    _step("s4", "brands", "resolve brand_id -> brand_name", {"brand_id": base["brand_id"]}, {"brand_name": base["brand_name"]}),
                    _step(
                        "s5",
                        offers,
                        "aggregate brand-level offer stats",
                        {"brand_id": base["brand_id"]},
                        {
                            "product_count": _as_int(base["product_count"]),
                            "avg_price": _as_float(base["avg_price"]),
                            "min_price": _as_float(base["min_price"]),
                            "max_price": _as_float(base["max_price"]),
                        },
                    ),
                ],
                {
                    "brand_name": base["brand_name"],
                    "canonical_name": base["canonical_name"],
                    "rating": _as_int(base["rating"]),
                    "product_count": _as_int(base["product_count"]),
                    "avg_price": _as_float(base["avg_price"]),
                },
                ["users", reviews, "product_master", "brands", offers],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["users", "reviews_{category}", "product_master", "brands", "offers_{category}"],
                start_fields=["user_handle", "category_code"],
                answer_fields=["brand_name", "canonical_name", "rating", "product_count", "avg_price"],
                builder=builder,
            )
        )
    return templates


def _family_seller_offer_to_brand_rating() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, offer_order) in enumerate(OFFER_ORDER_VARIANTS, start=1):
        template_id = f"tmh4_sbr_{index:02d}"
        title = f"Seller Offer To Brand Rating Stats ({label})"
        description = f"Resolve seller and {label.lower()} in category, then return brand-level review stats."

        def builder(conn: Connection, category_code: str | None, *, offer_order_sql: str = offer_order, offer_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            offers = _offers_table(category_code)
            reviews = _reviews_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    s.seller_id,
                    s.seller_name,
                    o.offer_id,
                    o.product_id,
                    o.price,
                    o.currency,
                    pm.canonical_name,
                    pm.brand_id,
                    b.brand_name,
                    br.brand_review_count,
                    br.brand_avg_rating
                FROM sellers s
                JOIN {offers} o ON o.seller_id = s.seller_id
                JOIN product_master pm ON pm.product_id = o.product_id
                JOIN brands b ON b.brand_id = pm.brand_id
                JOIN (
                    SELECT
                        pm2.brand_id AS brand_id,
                        COUNT(r.review_id) AS brand_review_count,
                        ROUND(AVG(r.rating), 3) AS brand_avg_rating
                    FROM product_master pm2
                    JOIN {reviews} r ON r.product_id = pm2.product_id
                    WHERE pm2.brand_id IS NOT NULL
                    GROUP BY pm2.brand_id
                ) br ON br.brand_id = pm.brand_id
                WHERE o.offer_id = (
                    SELECT o2.offer_id
                    FROM {offers} o2
                    WHERE o2.seller_id = s.seller_id
                    ORDER BY {offer_order_sql}
                    LIMIT 1
                )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"seller_name": base["seller_name"], "category_code": category_code},
                [
                    _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
                    _step(
                        "s2",
                        offers,
                        f"select seller {offer_label.lower()}",
                        {"seller_id": base["seller_id"]},
                        {
                            "offer_id": base["offer_id"],
                            "product_id": base["product_id"],
                            "price": _as_float(base["price"]),
                            "currency": base["currency"],
                        },
                    ),
                    _step(
                        "s3",
                        "product_master",
                        "lookup product canonical_name and brand_id",
                        {"product_id": base["product_id"]},
                        {"canonical_name": base["canonical_name"], "brand_id": base["brand_id"]},
                    ),
                    _step("s4", "brands", "resolve brand_id -> brand_name", {"brand_id": base["brand_id"]}, {"brand_name": base["brand_name"]}),
                    _step(
                        "s5",
                        reviews,
                        "aggregate review stats across brand products",
                        {"brand_id": base["brand_id"]},
                        {"brand_avg_rating": _as_float(base["brand_avg_rating"]), "brand_review_count": _as_int(base["brand_review_count"])} ,
                    ),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "brand_name": base["brand_name"],
                    "price": _as_float(base["price"]),
                    "currency": base["currency"],
                    "brand_avg_rating": _as_float(base["brand_avg_rating"]),
                    "brand_review_count": _as_int(base["brand_review_count"]),
                },
                ["sellers", offers, "product_master", "brands", reviews],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["sellers", "offers_{category}", "product_master", "brands", "reviews_{category}"],
                start_fields=["seller_name", "category_code"],
                answer_fields=["canonical_name", "brand_name", "price", "currency", "brand_avg_rating", "brand_review_count"],
                builder=builder,
            )
        )
    return templates

def _family_canonical_to_user_alias_offer() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, review_order) in enumerate(REVIEW_ORDER_VARIANTS, start=1):
        template_id = f"tmh4_cau_{index:02d}"
        title = f"Canonical Product To User/Alias/Offer ({label})"
        description = f"Resolve canonical product, select {label.lower()} in category, and combine alias + offer details."

        def builder(conn: Connection, category_code: str | None, *, review_order_sql: str = review_order, review_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    pm.product_id,
                    pm.canonical_name,
                    COALESCE(alias_stats.alias_count, 0) AS alias_count,
                    r.review_id,
                    r.user_id,
                    r.rating,
                    u.user_handle,
                    o.offer_id,
                    o.price,
                    o.currency
                FROM product_master pm
                LEFT JOIN (
                    SELECT entity_id AS product_id, COUNT(*) AS alias_count
                    FROM product_aliases
                    WHERE entity_type = 'product'
                    GROUP BY entity_id
                ) alias_stats ON alias_stats.product_id = pm.product_id
                JOIN {reviews} r ON r.product_id = pm.product_id
                JOIN users u ON u.user_id = r.user_id
                JOIN {offers} o ON o.product_id = pm.product_id
                WHERE pm.canonical_name IS NOT NULL
                  AND TRIM(pm.canonical_name) <> ''
                  AND u.user_handle IS NOT NULL
                  AND TRIM(u.user_handle) <> ''
                  AND r.review_id = (
                      SELECT r2.review_id
                      FROM {reviews} r2
                      WHERE r2.product_id = pm.product_id
                      ORDER BY {review_order_sql}
                      LIMIT 1
                  )
                  AND o.offer_id = (
                      SELECT o2.offer_id
                      FROM {offers} o2
                      WHERE o2.product_id = pm.product_id
                      ORDER BY o2.price ASC, o2.captured_at DESC, o2.offer_id DESC
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"canonical_name": base["canonical_name"], "category_code": category_code},
                [
                    _step("s1", "product_master", "resolve canonical_name -> product_id", {"canonical_name": base["canonical_name"]}, {"product_id": base["product_id"]}),
                    _step("s2", "product_aliases", "count aliases for product_id", {"product_id": base["product_id"]}, {"alias_count": _as_int(base["alias_count"])}),
                    _step(
                        "s3",
                        reviews,
                        f"select product {review_label.lower()}",
                        {"product_id": base["product_id"]},
                        {"review_id": base["review_id"], "user_id": base["user_id"], "rating": _as_int(base["rating"])} ,
                    ),
                    _step("s4", "users", "resolve user_id -> user_handle", {"user_id": base["user_id"]}, {"user_handle": base["user_handle"]}),
                    _step(
                        "s5",
                        offers,
                        "select lowest-price offer by product",
                        {"product_id": base["product_id"]},
                        {"offer_id": base["offer_id"], "price": _as_float(base["price"]), "currency": base["currency"]},
                    ),
                ],
                {
                    "user_handle": base["user_handle"],
                    "review_id": base["review_id"],
                    "rating": _as_int(base["rating"]),
                    "alias_count": _as_int(base["alias_count"]),
                    "min_price": _as_float(base["price"]),
                    "currency": base["currency"],
                },
                ["product_master", "product_aliases", reviews, "users", offers],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["product_master", "product_aliases", "reviews_{category}", "users", "offers_{category}"],
                start_fields=["canonical_name", "category_code"],
                answer_fields=["user_handle", "review_id", "rating", "alias_count", "min_price", "currency"],
                builder=builder,
            )
        )
    return templates


def _family_brand_seller_offer_combo() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, offer_order) in enumerate(OFFER_ORDER_VARIANTS, start=1):
        template_id = f"tmh4_bso_{index:02d}"
        title = f"Brand+Seller Offer To Review Stats ({label})"
        description = f"Resolve brand and seller, pick {label.lower()} for matching brand products, then return review stats."

        def builder(conn: Connection, category_code: str | None, *, offer_order_sql: str = offer_order, offer_label: str = label) -> dict[str, Any] | None:
            if category_code is None:
                return None
            offers = _offers_table(category_code)
            reviews = _reviews_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    b.brand_id,
                    b.brand_name,
                    s.seller_id,
                    s.seller_name,
                    o.offer_id,
                    o.product_id,
                    o.price,
                    o.currency,
                    pm.canonical_name,
                    ROUND(AVG(r.rating), 3) AS avg_rating,
                    COUNT(r.review_id) AS review_count
                FROM brands b
                JOIN product_master pm ON pm.brand_id = b.brand_id
                JOIN {offers} o ON o.product_id = pm.product_id
                JOIN sellers s ON s.seller_id = o.seller_id
                JOIN {reviews} r ON r.product_id = pm.product_id
                WHERE o.offer_id = (
                    SELECT o2.offer_id
                    FROM {offers} o2
                    JOIN product_master pm2 ON pm2.product_id = o2.product_id
                    WHERE o2.seller_id = s.seller_id
                      AND pm2.brand_id = b.brand_id
                    ORDER BY {offer_order_sql}
                    LIMIT 1
                )
                GROUP BY
                    b.brand_id, b.brand_name, s.seller_id, s.seller_name,
                    o.offer_id, o.product_id, o.price, o.currency, pm.canonical_name
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"brand_name": base["brand_name"], "seller_name": base["seller_name"], "category_code": category_code},
                [
                    _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": base["brand_name"]}, {"brand_id": base["brand_id"]}),
                    _step("s2", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
                    _step(
                        "s3",
                        offers,
                        f"select {offer_label.lower()} for seller within brand products",
                        {"brand_id": base["brand_id"], "seller_id": base["seller_id"]},
                        {
                            "offer_id": base["offer_id"],
                            "product_id": base["product_id"],
                            "price": _as_float(base["price"]),
                            "currency": base["currency"],
                        },
                    ),
                    _step("s4", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                    _step(
                        "s5",
                        reviews,
                        "aggregate review stats by product_id",
                        {"product_id": base["product_id"]},
                        {"avg_rating": _as_float(base["avg_rating"]), "review_count": _as_int(base["review_count"])} ,
                    ),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "price": _as_float(base["price"]),
                    "currency": base["currency"],
                    "avg_rating": _as_float(base["avg_rating"]),
                    "review_count": _as_int(base["review_count"]),
                },
                ["brands", "sellers", offers, "product_master", reviews],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["brands", "sellers", "offers_{category}", "product_master", "reviews_{category}"],
                start_fields=["brand_name", "seller_name", "category_code"],
                answer_fields=["canonical_name", "price", "currency", "avg_rating", "review_count"],
                builder=builder,
            )
        )
    return templates


def _family_brand_user_alias_offer_bridge() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, review_order) in enumerate(REVIEW_ORDER_VARIANTS, start=1):
        template_id = f"tmh5_bua_{index:02d}"
        title = f"Brand Review To Alias/User/Offer ({label})"
        description = f"Resolve brand, select {label.lower()} review product, then combine alias, user, and offer details."

        def builder(
            conn: Connection,
            category_code: str | None,
            *,
            review_order_sql: str = review_order,
            review_label: str = label,
        ) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    b.brand_id,
                    b.brand_name,
                    pm.product_id,
                    pm.canonical_name,
                    pa.alias,
                    r.review_id,
                    r.user_id,
                    r.rating,
                    u.user_handle,
                    o.offer_id,
                    o.price,
                    o.currency
                FROM brands b
                JOIN product_master pm ON pm.brand_id = b.brand_id
                JOIN product_aliases pa
                  ON pa.entity_type = 'product'
                 AND pa.entity_id = pm.product_id
                JOIN {reviews} r ON r.product_id = pm.product_id
                JOIN users u ON u.user_id = r.user_id
                JOIN {offers} o ON o.product_id = pm.product_id
                WHERE u.user_handle IS NOT NULL
                  AND TRIM(u.user_handle) <> ''
                  AND LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
                  AND r.review_id = (
                      SELECT r2.review_id
                      FROM {reviews} r2
                      JOIN product_master pm2 ON pm2.product_id = r2.product_id
                      WHERE pm2.brand_id = b.brand_id
                      ORDER BY {review_order_sql}
                      LIMIT 1
                  )
                  AND o.offer_id = (
                      SELECT o2.offer_id
                      FROM {offers} o2
                      WHERE o2.product_id = pm.product_id
                      ORDER BY o2.price ASC, o2.captured_at DESC, o2.offer_id DESC
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"brand_name": base["brand_name"], "category_code": category_code},
                [
                    _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": base["brand_name"]}, {"brand_id": base["brand_id"]}),
                    _step(
                        "s2",
                        reviews,
                        f"select brand product via {review_label.lower()} review",
                        {"brand_id": base["brand_id"]},
                        {
                            "product_id": base["product_id"],
                            "review_id": base["review_id"],
                            "user_id": base["user_id"],
                            "rating": _as_int(base["rating"]),
                        },
                    ),
                    _step("s3", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                    _step("s4", "product_aliases", "resolve one alias for product_id", {"product_id": base["product_id"]}, {"alias": base["alias"]}),
                    _step("s5", "users", "resolve user_id -> user_handle", {"user_id": base["user_id"]}, {"user_handle": base["user_handle"]}),
                    _step(
                        "s6",
                        offers,
                        "select lowest-price offer for product",
                        {"product_id": base["product_id"]},
                        {
                            "offer_id": base["offer_id"],
                            "price": _as_float(base["price"]),
                            "currency": base["currency"],
                        },
                    ),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "alias": base["alias"],
                    "user_handle": base["user_handle"],
                    "review_id": base["review_id"],
                    "rating": _as_int(base["rating"]),
                    "min_price": _as_float(base["price"]),
                    "currency": base["currency"],
                },
                ["brands", reviews, "product_master", "product_aliases", "users", offers],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=5,
                description=description,
                category_scoped=True,
                tables=["brands", "reviews_{category}", "product_master", "product_aliases", "users", "offers_{category}"],
                start_fields=["brand_name", "category_code"],
                answer_fields=["canonical_name", "alias", "user_handle", "review_id", "rating", "min_price", "currency"],
                builder=builder,
            )
        )
    return templates


def _family_seller_catalog_alias_bridge() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, offer_order) in enumerate(OFFER_ORDER_VARIANTS, start=1):
        template_id = f"tmh5_sca_{index:02d}"
        title = f"Seller Offer To Alias/Catalog Bridge ({label})"
        description = f"Resolve seller, select {label.lower()} offer in category, then return alias, brand, and catalog metadata."

        def builder(
            conn: Connection,
            category_code: str | None,
            *,
            offer_order_sql: str = offer_order,
            offer_label: str = label,
        ) -> dict[str, Any] | None:
            if category_code is None:
                return None
            offers = _offers_table(category_code)
            catalog = _catalog_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    s.seller_id,
                    s.seller_name,
                    o.offer_id,
                    o.product_id,
                    o.price,
                    o.currency,
                    pm.canonical_name,
                    b.brand_id,
                    b.brand_name,
                    pa.alias,
                    c.category_path,
                    c.title_in_category
                FROM sellers s
                JOIN {offers} o ON o.seller_id = s.seller_id
                JOIN product_master pm ON pm.product_id = o.product_id
                JOIN brands b ON b.brand_id = pm.brand_id
                JOIN product_aliases pa
                  ON pa.entity_type = 'product'
                 AND pa.entity_id = pm.product_id
                JOIN {catalog} c ON c.product_id = pm.product_id
                WHERE LOWER(TRIM(pa.alias)) <> LOWER(TRIM(pm.canonical_name))
                  AND o.offer_id = (
                      SELECT o2.offer_id
                      FROM {offers} o2
                      WHERE o2.seller_id = s.seller_id
                      ORDER BY {offer_order_sql}
                      LIMIT 1
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """,
            )
            if not base:
                return None
            return _instance(
                {"seller_name": base["seller_name"], "category_code": category_code},
                [
                    _step("s1", "sellers", "resolve seller_name -> seller_id", {"seller_name": base["seller_name"]}, {"seller_id": base["seller_id"]}),
                    _step(
                        "s2",
                        offers,
                        f"select seller {offer_label.lower()}",
                        {"seller_id": base["seller_id"]},
                        {
                            "offer_id": base["offer_id"],
                            "product_id": base["product_id"],
                            "price": _as_float(base["price"]),
                            "currency": base["currency"],
                        },
                    ),
                    _step(
                        "s3",
                        "product_master",
                        "lookup canonical_name and brand_id by product_id",
                        {"product_id": base["product_id"]},
                        {"canonical_name": base["canonical_name"], "brand_id": base["brand_id"]},
                    ),
                    _step("s4", "brands", "resolve brand_id -> brand_name", {"brand_id": base["brand_id"]}, {"brand_name": base["brand_name"]}),
                    _step("s5", "product_aliases", "resolve one alias for product_id", {"product_id": base["product_id"]}, {"alias": base["alias"]}),
                    _step(
                        "s6",
                        catalog,
                        "lookup catalog row by product_id",
                        {"product_id": base["product_id"]},
                        {"category_path": base["category_path"], "title_in_category": base["title_in_category"]},
                    ),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "brand_name": base["brand_name"],
                    "alias": base["alias"],
                    "title_in_category": base["title_in_category"],
                    "category_path": base["category_path"],
                    "price": _as_float(base["price"]),
                    "currency": base["currency"],
                },
                ["sellers", offers, "product_master", "brands", "product_aliases", catalog],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=5,
                description=description,
                category_scoped=True,
                tables=["sellers", "offers_{category}", "product_master", "brands", "product_aliases", "catalog_{category}"],
                start_fields=["seller_name", "category_code"],
                answer_fields=["canonical_name", "brand_name", "alias", "title_in_category", "category_path", "price", "currency"],
                builder=builder,
            )
        )
    return templates


def _family_region_brand_product_stats() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    for index, (_key, label, metric_order) in enumerate(REGION_METRIC_VARIANTS, start=1):
        template_id = f"tmh4_rbu_{index:02d}"
        title = f"Brand Product Stats With Rating Floor ({label})"
        description = f"Resolve brand and rating floor, then return product review and offer stats ranked by {label.lower()}."
        rating_threshold = max(1, 6 - index)

        def builder(
            conn: Connection,
            category_code: str | None,
            *,
            metric_sql: str = metric_order,
            metric_label: str = label,
            min_rating: int = rating_threshold,
        ) -> dict[str, Any] | None:
            if category_code is None:
                return None
            reviews = _reviews_table(category_code)
            offers = _offers_table(category_code)
            base = _row(
                conn,
                f"""
                SELECT
                    b.brand_id,
                    b.brand_name,
                    pm.product_id,
                    pm.canonical_name,
                    COUNT(r.review_id) AS review_count,
                    ROUND(AVG(r.rating), 3) AS avg_rating,
                    MIN(o.price) AS min_price,
                    MAX(o.price) AS max_price,
                    MIN(r.rating) AS min_rating_observed,
                    MAX(r.rating) AS max_rating_observed
                FROM {reviews} r
                JOIN product_master pm ON pm.product_id = r.product_id
                JOIN brands b ON b.brand_id = pm.brand_id
                JOIN {offers} o ON o.product_id = pm.product_id
                WHERE r.rating >= :min_rating
                GROUP BY b.brand_id, b.brand_name, pm.product_id, pm.canonical_name
                HAVING COUNT(r.review_id) >= 1
                ORDER BY {metric_sql}
                LIMIT 1
                """,
                {"min_rating": int(min_rating)},
            )
            if not base:
                return None
            return _instance(
                {
                    "brand_name": base["brand_name"],
                    "min_rating": int(min_rating),
                    "category_code": category_code,
                },
                [
                    _step("s1", "brands", "resolve brand_name -> brand_id", {"brand_name": base["brand_name"]}, {"brand_id": base["brand_id"]}),
                    _step(
                        "s2",
                        reviews,
                        f"aggregate brand reviews with rating >= {int(min_rating)} ({metric_label.lower()})",
                        {"brand_id": base["brand_id"], "min_rating": int(min_rating)},
                        {
                            "product_id": base["product_id"],
                            "review_count": _as_int(base["review_count"]),
                            "avg_rating": _as_float(base["avg_rating"]),
                        },
                    ),
                    _step("s3", "product_master", "lookup canonical_name by product_id", {"product_id": base["product_id"]}, {"canonical_name": base["canonical_name"]}),
                    _step(
                        "s4",
                        offers,
                        "aggregate offer range for product",
                        {"product_id": base["product_id"]},
                        {"min_price": _as_float(base["min_price"]), "max_price": _as_float(base["max_price"])} ,
                    ),
                    _step(
                        "s5",
                        reviews,
                        "verify observed rating range for filtered reviews",
                        {"product_id": base["product_id"], "min_rating": int(min_rating)},
                        {
                            "min_rating_observed": _as_int(base["min_rating_observed"]),
                            "max_rating_observed": _as_int(base["max_rating_observed"]),
                        },
                    ),
                ],
                {
                    "canonical_name": base["canonical_name"],
                    "min_rating": int(min_rating),
                    "review_count": _as_int(base["review_count"]),
                    "avg_rating": _as_float(base["avg_rating"]),
                    "min_price": _as_float(base["min_price"]),
                    "max_price": _as_float(base["max_price"]),
                },
                ["brands", reviews, "product_master", offers],
            )

        templates.append(
            ChainTemplate(
                template_id=template_id,
                title=title,
                group=TEST_GROUP,
                hop_count=4,
                description=description,
                category_scoped=True,
                tables=["brands", "reviews_{category}", "product_master", "offers_{category}"],
                start_fields=["brand_name", "min_rating", "category_code"],
                answer_fields=["canonical_name", "min_rating", "review_count", "avg_rating", "min_price", "max_price"],
                builder=builder,
            )
        )
    return templates


def build_test_chain_templates() -> list[ChainTemplate]:
    templates: list[ChainTemplate] = []
    templates.extend(_family_user_review_to_lowest_offer())
    templates.extend(_family_seller_offer_to_review_stats())
    templates.extend(_family_brand_to_catalog_review_stats())
    templates.extend(_family_alias_product_seller())
    templates.extend(_family_user_seller_overlap())
    templates.extend(_family_user_review_to_brand_stats())
    templates.extend(_family_brand_user_alias_offer_bridge())
    templates.extend(_family_canonical_to_user_alias_offer())
    templates.extend(_family_seller_catalog_alias_bridge())
    templates.extend(_family_region_brand_product_stats())

    if len(templates) != 50:
        raise ValueError(f"Expected 50 test templates, got {len(templates)}")

    seen_ids: set[str] = set()
    for template in templates:
        if template.template_id in seen_ids:
            raise ValueError(f"Duplicate test template id: {template.template_id}")
        seen_ids.add(template.template_id)
    return templates


def generate_test_chain_instances(
    *,
    engine: Engine,
    category_codes: Sequence[str] | None,
    instances_per_template: int = 1,
    seed: int = 42,
    max_attempts_per_template: int = 600,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    templates = build_test_chain_templates()
    return generate_chain_instances(
        engine=engine,
        templates=templates,
        category_codes=category_codes,
        instances_per_template=instances_per_template,
        seed=seed,
        max_attempts_per_template=max_attempts_per_template,
    )


def write_test_template_catalog(path: str | Path, templates: Sequence[ChainTemplate]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    import json

    payload = {
        "generated_at": _utc_now_iso(),
        "template_count": len(templates),
        "templates": [
            {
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
            for template in templates
        ],
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
