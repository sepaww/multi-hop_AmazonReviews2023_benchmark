from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from hashlib import sha1
from typing import Any, Iterable, Iterator, Sequence
from urllib.error import HTTPError, URLError

from sqlalchemy import Table
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from benchmark.text.normalize import normalize_text

from .models import (
    CATEGORY_CODES,
    CATEGORY_TABLES,
    brands,
    product_aliases,
    product_master,
    sellers,
    users,
)
from .user_handles import synthetic_user_handle

HF_DATASET_BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"

CATEGORY_CODE_TO_HF_NAME = {
    "electronics": "Electronics",
    "home_kitchen": "Home_and_Kitchen",
    "office_products": "Office_Products",
}

_PRICE_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _hashed_id(prefix: str, *parts: str) -> str:
    payload = "|".join(parts)
    return f"{prefix}_{sha1(payload.encode('utf-8')).hexdigest()[:16]}"


def _coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_timestamp(value: Any, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        return value

    raw_float: float | None = None
    if isinstance(value, (int, float)):
        raw_float = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                raw_float = float(stripped)
            except ValueError:
                raw_float = None

    if raw_float is None:
        return fallback

    if raw_float > 10**12:
        raw_float /= 1000.0
    if raw_float <= 0:
        return fallback

    return datetime.utcfromtimestamp(raw_float)


def _coerce_rating(value: Any) -> int:
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError):
        return 3
    return max(1, min(5, parsed))


def _extract_brand_name(meta: dict[str, Any]) -> str | None:
    details = meta.get("details")
    if isinstance(details, dict):
        for key, raw_value in details.items():
            lowered = str(key).strip().lower()
            if lowered == "brand" or "brand" in lowered:
                brand_name = _coerce_text(raw_value)
                if brand_name:
                    return brand_name
    return None


def _flatten_categories(raw_value: Any) -> list[str]:
    flattened: list[str] = []

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if text:
            flattened.append(text)
        return flattened

    if isinstance(raw_value, list):
        for item in raw_value:
            flattened.extend(_flatten_categories(item))
    return flattened


def _extract_category_path(meta: dict[str, Any]) -> str | None:
    categories = _flatten_categories(meta.get("categories"))
    if not categories:
        return None
    return " > ".join(categories[:12])


def _extract_price_and_currency(raw_price: Any) -> tuple[float | None, str | None]:
    if raw_price is None:
        return (None, None)

    if isinstance(raw_price, (int, float)):
        parsed = float(raw_price)
        if parsed > 0:
            return (parsed, "USD")
        return (None, None)

    text = str(raw_price).strip()
    if not text:
        return (None, None)

    currency = "USD"
    if "\u20ac" in text:
        currency = "EUR"
    elif "\u00a3" in text:
        currency = "GBP"
    elif "\u00a5" in text:
        currency = "JPY"

    cleaned = text.replace(",", "")
    match = _PRICE_RE.search(cleaned)
    if not match:
        return (None, None)

    parsed = float(match.group(0))
    if parsed <= 0:
        return (None, None)
    return (parsed, currency)


def _iter_jsonl_from_url(url: str, timeout_seconds: int) -> Iterator[dict[str, Any]]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    yield payload
    except HTTPError as exc:
        raise RuntimeError(f"Failed to fetch {url} (HTTP {exc.code})") from exc
    except URLError as exc:
        raise RuntimeError(f"Failed to fetch {url}: {exc.reason}") from exc


def _chunk_rows(rows: Sequence[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    step = max(1, size)
    for offset in range(0, len(rows), step):
        yield list(rows[offset : offset + step])


def _insert_rows(conn: Connection, table: Table, rows: Sequence[dict[str, Any]], batch_size: int) -> int:
    if not rows:
        return 0

    inserted = 0
    for chunk in _chunk_rows(rows, batch_size):
        if conn.dialect.name == "sqlite":
            stmt = sqlite_insert(table).values(chunk).prefix_with("OR IGNORE")
            result = conn.execute(stmt)
            if result.rowcount and result.rowcount > 0:
                inserted += result.rowcount
            continue

        try:
            result = conn.execute(table.insert(), chunk)
            if result.rowcount and result.rowcount > 0:
                inserted += result.rowcount
        except IntegrityError:
            for row in chunk:
                try:
                    conn.execute(table.insert(), row)
                    inserted += 1
                except IntegrityError:
                    continue

    return inserted


def _review_url(category_code: str) -> str:
    hf_name = CATEGORY_CODE_TO_HF_NAME[category_code]
    return f"{HF_DATASET_BASE_URL}/raw/review_categories/{hf_name}.jsonl"


def _meta_url(category_code: str) -> str:
    hf_name = CATEGORY_CODE_TO_HF_NAME[category_code]
    return f"{HF_DATASET_BASE_URL}/raw/meta_categories/meta_{hf_name}.jsonl"


def _collect_review_rows(
    category_code: str,
    max_reviews: int,
    timeout_seconds: int,
) -> tuple[list[dict[str, Any]], dict[str, datetime], set[str]]:
    fallback_now = _utc_now_naive()
    rows: list[dict[str, Any]] = []
    earliest_user_ts: dict[str, datetime] = {}
    product_ids: set[str] = set()
    seen_review_ids: set[str] = set()

    for payload in _iter_jsonl_from_url(_review_url(category_code), timeout_seconds=timeout_seconds):
        product_id = _coerce_text(payload.get("parent_asin") or payload.get("asin"))
        user_id = _coerce_text(payload.get("user_id"))
        if not product_id or not user_id:
            continue

        created_at = _coerce_timestamp(payload.get("timestamp"), fallback=fallback_now)
        summary = _coerce_text(payload.get("title"))
        text = _coerce_text(payload.get("text"))
        rating = _coerce_rating(payload.get("rating"))

        review_id = _hashed_id(
            "rv",
            category_code,
            user_id,
            product_id,
            str(payload.get("timestamp") or ""),
            summary or "",
            (text or "")[:120],
        )
        if review_id in seen_review_ids:
            continue
        seen_review_ids.add(review_id)

        rows.append(
            {
                "review_id": review_id,
                "product_id": product_id,
                "user_id": user_id,
                "rating": rating,
                "summary": summary,
                "created_at": created_at,
            }
        )
        product_ids.add(product_id)

        prev = earliest_user_ts.get(user_id)
        if prev is None or created_at < prev:
            earliest_user_ts[user_id] = created_at

        if len(rows) >= max_reviews:
            break

    return (rows, earliest_user_ts, product_ids)


def _collect_meta_for_products(
    category_code: str,
    product_ids: set[str],
    timeout_seconds: int,
) -> dict[str, dict[str, Any]]:
    if not product_ids:
        return {}

    result: dict[str, dict[str, Any]] = {}
    for payload in _iter_jsonl_from_url(_meta_url(category_code), timeout_seconds=timeout_seconds):
        product_id = _coerce_text(payload.get("parent_asin"))
        if not product_id or product_id in result or product_id not in product_ids:
            continue

        result[product_id] = payload
        if len(result) >= len(product_ids):
            break

    return result


def populate_from_amazon_reviews(
    engine: Engine,
    reviews_per_category: int = 1000,
    insert_batch_size: int = 200,
    category_codes: Sequence[str] | None = None,
    timeout_seconds: int = 60,
) -> dict[str, dict[str, int]]:
    if reviews_per_category <= 0:
        raise ValueError("reviews_per_category must be > 0")
    if insert_batch_size <= 0:
        raise ValueError("insert_batch_size must be > 0")

    selected_codes = list(category_codes) if category_codes else list(CATEGORY_CODES)
    unknown = sorted(set(selected_codes) - set(CATEGORY_CODES))
    if unknown:
        raise ValueError(f"Unsupported category code(s): {', '.join(unknown)}")

    stats: dict[str, dict[str, int]] = {}

    for category_code in selected_codes:
        review_rows, earliest_user_ts, product_ids = _collect_review_rows(
            category_code=category_code,
            max_reviews=reviews_per_category,
            timeout_seconds=timeout_seconds,
        )
        meta_by_product = _collect_meta_for_products(
            category_code=category_code,
            product_ids=product_ids,
            timeout_seconds=timeout_seconds,
        )

        created_now = _utc_now_naive()
        brand_rows: dict[str, dict[str, Any]] = {}
        seller_rows: dict[str, dict[str, Any]] = {}
        user_rows: dict[str, dict[str, Any]] = {
            user_id: {
                "user_id": user_id,
                "user_handle": synthetic_user_handle(user_id),
                "region": None,
                "created_at": created_at,
            }
            for user_id, created_at in earliest_user_ts.items()
        }
        product_rows: dict[str, dict[str, Any]] = {}
        catalog_rows: list[dict[str, Any]] = []
        offer_rows: list[dict[str, Any]] = []
        alias_rows: list[dict[str, Any]] = []
        alias_seen: set[tuple[str, str, str]] = set()

        def add_alias(entity_type: str, entity_id: str, alias: str | None) -> None:
            if not alias:
                return
            normalized = normalize_text(alias)
            if not normalized:
                return
            key = (entity_type, entity_id, normalized)
            if key in alias_seen:
                return
            alias_seen.add(key)
            alias_rows.append(
                {
                    "entity_type": entity_type,
                    "entity_id": entity_id,
                    "alias": alias,
                    "normalized_alias": normalized,
                }
            )

        for user_row in user_rows.values():
            add_alias("user", user_row["user_id"], user_row["user_handle"])

        for product_id in sorted(product_ids):
            meta = meta_by_product.get(product_id, {})

            canonical_name = _coerce_text(meta.get("title")) or product_id
            brand_name = _extract_brand_name(meta)
            seller_name = _coerce_text(meta.get("store"))
            category_path = _extract_category_path(meta)

            brand_id: str | None = None
            if brand_name:
                brand_id = _hashed_id("br", normalize_text(brand_name))
                brand_rows.setdefault(
                    brand_id,
                    {
                        "brand_id": brand_id,
                        "brand_name": brand_name,
                        "created_at": created_now,
                    },
                )
                add_alias("brand", brand_id, brand_name)

            seller_id: str | None = None
            if seller_name:
                seller_id = _hashed_id("sl", normalize_text(seller_name))
                seller_rows.setdefault(
                    seller_id,
                    {
                        "seller_id": seller_id,
                        "seller_name": seller_name,
                        "region": None,
                        "created_at": created_now,
                    },
                )
                add_alias("seller", seller_id, seller_name)

            product_rows.setdefault(
                product_id,
                {
                    "product_id": product_id,
                    "canonical_name": canonical_name,
                    "brand_id": brand_id,
                    "created_at": created_now,
                },
            )
            add_alias("product", product_id, canonical_name)

            catalog_rows.append(
                {
                    "product_id": product_id,
                    "category_code": category_code,
                    "category_path": category_path,
                    "category_rank": None,
                    "title_in_category": canonical_name,
                    "created_at": created_now,
                }
            )

            price, currency = _extract_price_and_currency(meta.get("price"))
            if seller_id and price is not None and currency:
                offer_rows.append(
                    {
                        "offer_id": _hashed_id(
                            "of",
                            category_code,
                            product_id,
                            seller_id,
                            f"{price:.6f}",
                        ),
                        "product_id": product_id,
                        "seller_id": seller_id,
                        "currency": currency,
                        "price": price,
                        "captured_at": created_now,
                    }
                )

        category_tables = CATEGORY_TABLES[category_code]
        inserted: dict[str, int] = {}
        with engine.begin() as conn:
            inserted["brands"] = _insert_rows(conn, brands, list(brand_rows.values()), insert_batch_size)
            inserted["sellers"] = _insert_rows(conn, sellers, list(seller_rows.values()), insert_batch_size)
            inserted["users"] = _insert_rows(conn, users, list(user_rows.values()), insert_batch_size)
            inserted["product_master"] = _insert_rows(
                conn,
                product_master,
                list(product_rows.values()),
                insert_batch_size,
            )
            inserted["product_aliases"] = _insert_rows(
                conn,
                product_aliases,
                alias_rows,
                insert_batch_size,
            )
            inserted["catalog"] = _insert_rows(conn, category_tables["catalog"], catalog_rows, insert_batch_size)
            inserted["reviews"] = _insert_rows(conn, category_tables["reviews"], review_rows, insert_batch_size)
            inserted["offers"] = _insert_rows(conn, category_tables["offers"], offer_rows, insert_batch_size)

        stats[category_code] = {
            "reviews_requested": reviews_per_category,
            "reviews_downloaded": len(review_rows),
            "products_seen": len(product_rows),
            "users_seen": len(user_rows),
            "sellers_seen": len(seller_rows),
            "offers_built": len(offer_rows),
            "brands_built": len(brand_rows),
            "inserted_reviews": inserted.get("reviews", 0),
        }

    return stats
