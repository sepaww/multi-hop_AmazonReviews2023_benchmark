from __future__ import annotations

import re
from hashlib import sha1
from typing import Any

from sqlalchemy import bindparam, select
from sqlalchemy.engine import Engine

from .models import product_aliases, product_master

ALIAS_STOPWORDS = {
    "a",
    "an",
    "and",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "set",
    "the",
    "to",
    "with",
}


def normalize_alias_text(value: str) -> str:
    lowered = str(value).strip().lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _tokenize_for_alias(value: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", str(value).lower())
    return [token for token in tokens if token and token not in ALIAS_STOPWORDS]


def _stable_rank(product_id: str, normalized_alias: str) -> str:
    payload = f"{product_id}|{normalized_alias}"
    return sha1(payload.encode("utf-8")).hexdigest()


def generate_product_alias_variants(
    product_id: str,
    canonical_name: str,
    *,
    max_variants: int = 3,
) -> list[dict[str, str]]:
    if max_variants <= 0:
        return []

    canonical_norm = normalize_alias_text(canonical_name)
    tokens = _tokenize_for_alias(canonical_name)
    if len(tokens) < 2:
        return []

    brand = tokens[0]
    tail = tokens[1:]
    model_tokens = [token for token in tokens if re.search(r"[a-z]+\d|\d+[a-z]", token)]
    noun_tokens = [token for token in tokens if token not in model_tokens and len(token) >= 3]

    candidates: set[str] = set()

    # Drop leading brand-like token while keeping meaningful tail.
    if len(tail) >= 2:
        candidates.add(" ".join(tail))

    # Model + last noun tends to keep product identity while shortening.
    if model_tokens and noun_tokens:
        candidates.add(f"{model_tokens[0]} {noun_tokens[-1]}")
        candidates.add(f"{brand} {model_tokens[0]} {noun_tokens[-1]}")

    # Keep a compact prefix when no explicit model token is present.
    if not model_tokens and len(tokens) >= 3:
        candidates.add(" ".join(tokens[:3]))

    # Clean, rank, and keep only non-trivial aliases.
    ranked: list[tuple[str, str, str]] = []
    for alias_raw in candidates:
        alias = re.sub(r"\s+", " ", alias_raw).strip()
        normalized = normalize_alias_text(alias)
        if not normalized or normalized == canonical_norm:
            continue
        if len(normalized.split()) < 2:
            continue
        ranked.append((_stable_rank(str(product_id), normalized), alias, normalized))

    ranked.sort(key=lambda row: row[0])
    return [
        {"alias": alias, "normalized_alias": normalized}
        for _rank, alias, normalized in ranked[:max_variants]
    ]


def backfill_product_alias_variants(
    engine: Engine,
    *,
    max_aliases_per_product: int = 3,
    batch_size: int = 500,
) -> dict[str, Any]:
    if max_aliases_per_product <= 0:
        raise ValueError("max_aliases_per_product must be > 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    scanned = 0
    inserted = 0
    skipped_existing = 0
    rows_to_insert: list[dict[str, str]] = []

    with engine.begin() as connection:
        products = list(
            connection.execute(
                select(product_master.c.product_id, product_master.c.canonical_name)
            )
        )

        existing_aliases: dict[str, set[str]] = {}
        for row in connection.execute(
            select(
                product_aliases.c.entity_id,
                product_aliases.c.normalized_alias,
            ).where(product_aliases.c.entity_type == "product")
        ):
            entity_id = str(row.entity_id)
            norm = str(row.normalized_alias or "").strip().lower()
            if not norm:
                continue
            existing_aliases.setdefault(entity_id, set()).add(norm)

        for row in products:
            scanned += 1
            product_id = str(row.product_id)
            canonical_name = str(row.canonical_name or "")
            variants = generate_product_alias_variants(
                product_id,
                canonical_name,
                max_variants=max_aliases_per_product,
            )
            if not variants:
                continue

            seen_for_product = existing_aliases.setdefault(product_id, set())
            for variant in variants:
                normalized = variant["normalized_alias"].lower()
                if normalized in seen_for_product:
                    skipped_existing += 1
                    continue
                seen_for_product.add(normalized)
                rows_to_insert.append(
                    {
                        "entity_type": "product",
                        "entity_id": product_id,
                        "alias": variant["alias"],
                        "normalized_alias": variant["normalized_alias"],
                    }
                )

        if rows_to_insert:
            insert_stmt = product_aliases.insert().values(
                entity_type=bindparam("entity_type"),
                entity_id=bindparam("entity_id"),
                alias=bindparam("alias"),
                normalized_alias=bindparam("normalized_alias"),
            )
            for start in range(0, len(rows_to_insert), batch_size):
                chunk = rows_to_insert[start : start + batch_size]
                connection.execute(insert_stmt, chunk)
            inserted = len(rows_to_insert)

    return {
        "scanned_products": scanned,
        "inserted_aliases": inserted,
        "skipped_existing": skipped_existing,
        "max_aliases_per_product": max_aliases_per_product,
    }
