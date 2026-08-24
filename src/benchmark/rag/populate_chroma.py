from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.error import HTTPError, URLError

from benchmark.config import resolve_path
from benchmark.db.models import CATEGORY_CODES
from benchmark.text.normalize import normalize_text

from .chroma_client import create_persistent_client
from .embeddings import create_embedder

HF_DATASET_BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"

CATEGORY_CODE_TO_HF_NAME = {
    "electronics": "Electronics",
    "home_kitchen": "Home_and_Kitchen",
    "office_products": "Office_Products",
}

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _iso_from_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).replace(microsecond=0).isoformat()

    parsed: float | None = None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                parsed = float(stripped)
            except ValueError:
                parsed = None

    if parsed is None or parsed <= 0:
        return _utc_now_iso()

    if parsed > 10**12:
        parsed /= 1000.0
    return datetime.fromtimestamp(parsed, tz=timezone.utc).replace(microsecond=0).isoformat()


def _hashed_id(prefix: str, *parts: str) -> str:
    payload = "|".join(parts)
    return f"{prefix}_{sha1(payload.encode('utf-8')).hexdigest()[:16]}"


def _brand_name_from_meta(meta_row: dict[str, Any]) -> str | None:
    details = meta_row.get("details")
    if not isinstance(details, dict):
        return None

    for key, raw_value in details.items():
        lowered = str(key).strip().lower()
        if lowered == "brand" or "brand" in lowered:
            brand_name = _coerce_text(raw_value)
            if brand_name:
                return brand_name
    return None


def _seller_id_from_meta(meta_row: dict[str, Any]) -> str | None:
    store = _coerce_text(meta_row.get("store"))
    if not store:
        return None
    return _hashed_id("sl", normalize_text(store))


def _brand_id_from_meta(meta_row: dict[str, Any]) -> str | None:
    brand_name = _brand_name_from_meta(meta_row)
    if not brand_name:
        return None
    return _hashed_id("br", normalize_text(brand_name))


def _flatten_text_items(raw_value: Any, max_items: int = 20) -> list[str]:
    values: list[str] = []

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if text:
            values.append(text)
        return values

    if isinstance(raw_value, list):
        for item in raw_value:
            values.extend(_flatten_text_items(item, max_items=max_items))
            if len(values) >= max_items:
                return values[:max_items]

    return values[:max_items]


def _metadata_from_row(
    *,
    doc_id: str,
    category_code: str,
    product_id: str | None,
    brand_id: str | None,
    seller_id: str | None,
    user_id: str | None,
    doc_type: str,
    is_authoritative: bool,
    source: str,
    created_at: str,
) -> dict[str, str | int | float | bool]:
    data: dict[str, Any] = {
        "doc_id": doc_id,
        "category_code": category_code,
        "product_id": product_id,
        "brand_id": brand_id,
        "seller_id": seller_id,
        "user_id": user_id,
        "doc_type": doc_type,
        "is_authoritative": is_authoritative,
        "source": source,
        "created_at": created_at,
    }
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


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


def _review_url(category_code: str) -> str:
    return (
        f"{HF_DATASET_BASE_URL}/raw/review_categories/"
        f"{CATEGORY_CODE_TO_HF_NAME[category_code]}.jsonl"
    )


def _meta_url(category_code: str) -> str:
    return (
        f"{HF_DATASET_BASE_URL}/raw/meta_categories/"
        f"meta_{CATEGORY_CODE_TO_HF_NAME[category_code]}.jsonl"
    )


@dataclass
class _CollectionBuffer:
    collection: Any
    embedder: Any
    batch_size: int
    ids: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    metadatas: list[dict[str, str | int | float | bool]] = field(default_factory=list)
    queued: int = 0
    upserted: int = 0

    def add(self, doc_id: str, document: str, metadata: dict[str, str | int | float | bool]) -> None:
        self.ids.append(doc_id)
        self.documents.append(document)
        self.metadatas.append(metadata)
        self.queued += 1
        if len(self.ids) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.ids:
            return
        embeddings = self.embedder.embed_documents(self.documents)
        if len(embeddings) != len(self.documents):
            raise RuntimeError("Embedding provider returned an invalid number of vectors.")
        try:
            self.collection.upsert(
                ids=self.ids,
                documents=self.documents,
                metadatas=self.metadatas,
                embeddings=embeddings,
            )
        except Exception as exc:  # pragma: no cover
            message = str(exc).lower()
            if "expecting embedding with dimension" in message or "dimension" in message:
                raise RuntimeError(
                    "Chroma collection embedding dimension mismatch detected. "
                    "Re-run populate-chroma with --reset-collections to recreate target collections."
                ) from exc
            raise
        self.upserted += len(self.ids)
        self.ids = []
        self.documents = []
        self.metadatas = []


def _add_meta_docs_for_category(
    *,
    category_code: str,
    docs_per_category: int,
    timeout_seconds: int,
    desc_buffer: _CollectionBuffer,
    policy_buffer: _CollectionBuffer,
) -> tuple[int, int]:
    desc_count = 0
    policy_count = 0
    seen_desc_ids: set[str] = set()
    seen_policy_ids: set[str] = set()

    for meta_row in _iter_jsonl_from_url(_meta_url(category_code), timeout_seconds=timeout_seconds):
        product_id = _coerce_text(meta_row.get("parent_asin"))
        if not product_id:
            continue

        brand_id = _brand_id_from_meta(meta_row)
        seller_id = _seller_id_from_meta(meta_row)
        created_at = _utc_now_iso()

        if desc_count < docs_per_category:
            title = _coerce_text(meta_row.get("title")) or product_id
            description_parts = _flatten_text_items(meta_row.get("description"), max_items=8)
            feature_parts = _flatten_text_items(meta_row.get("features"), max_items=10)
            category_parts = _flatten_text_items(meta_row.get("categories"), max_items=10)

            doc_parts: list[str] = [f"Title: {title}"]
            if description_parts:
                doc_parts.append("Description: " + " ".join(description_parts))
            if feature_parts:
                doc_parts.append("Features: " + " | ".join(feature_parts))
            if category_parts:
                doc_parts.append("Category Path: " + " > ".join(category_parts))

            doc_text = "\n".join(doc_parts).strip()
            if len(doc_text) >= 30:
                doc_id = f"pd_{category_code}_{product_id}"
                if doc_id not in seen_desc_ids:
                    seen_desc_ids.add(doc_id)
                    desc_buffer.add(
                        doc_id=doc_id,
                        document=doc_text,
                        metadata=_metadata_from_row(
                            doc_id=doc_id,
                            category_code=category_code,
                            product_id=product_id,
                            brand_id=brand_id,
                            seller_id=seller_id,
                            user_id=None,
                            doc_type="product_description",
                            is_authoritative=True,
                            source="amazon_2023/meta",
                            created_at=created_at,
                        ),
                    )
                    desc_count += 1

        if policy_count < docs_per_category:
            store_name = _coerce_text(meta_row.get("store")) or "Unknown Store"
            title = _coerce_text(meta_row.get("title")) or product_id
            details = meta_row.get("details") if isinstance(meta_row.get("details"), dict) else {}
            policy_clauses: list[str] = []
            if isinstance(details, dict):
                for key, value in details.items():
                    lowered = str(key).lower()
                    if any(
                        token in lowered
                        for token in ("warranty", "return", "refund", "shipping", "support", "guarantee")
                    ):
                        text = _coerce_text(value)
                        if text:
                            policy_clauses.append(f"{key}: {text}")
                    if len(policy_clauses) >= 5:
                        break

            if not policy_clauses:
                policy_clauses.append("Return eligibility and shipping constraints vary by listing and seller.")
                policy_clauses.append("Support and warranty terms are determined by seller and manufacturer records.")

            policy_text = "\n".join(
                [
                    f"Category: {category_code}",
                    f"Seller: {store_name}",
                    f"Product: {title}",
                    "Policy Notes:",
                    *policy_clauses,
                ]
            )

            doc_id = f"pl_{category_code}_{product_id}"
            if doc_id not in seen_policy_ids:
                seen_policy_ids.add(doc_id)
                policy_buffer.add(
                    doc_id=doc_id,
                    document=policy_text,
                    metadata=_metadata_from_row(
                        doc_id=doc_id,
                        category_code=category_code,
                        product_id=product_id,
                        brand_id=brand_id,
                        seller_id=seller_id,
                        user_id=None,
                        doc_type="policy_doc",
                        is_authoritative=False,
                        source="amazon_2023/meta_synth_policy",
                        created_at=created_at,
                    ),
                )
                policy_count += 1

        if desc_count >= docs_per_category and policy_count >= docs_per_category:
            break

    return (desc_count, policy_count)


def _add_long_review_docs_for_category(
    *,
    category_code: str,
    docs_per_category: int,
    timeout_seconds: int,
    reviews_buffer: _CollectionBuffer,
) -> int:
    count = 0
    seen_ids: set[str] = set()

    for review_row in _iter_jsonl_from_url(_review_url(category_code), timeout_seconds=timeout_seconds):
        product_id = _coerce_text(review_row.get("parent_asin") or review_row.get("asin"))
        user_id = _coerce_text(review_row.get("user_id"))
        review_text = _coerce_text(review_row.get("text"))
        if not product_id or not user_id or not review_text:
            continue
        if len(review_text) < 80:
            continue

        title = _coerce_text(review_row.get("title"))
        document = f"Review Title: {title}\nReview Text: {review_text}" if title else review_text
        created_at = _iso_from_timestamp(review_row.get("timestamp"))

        doc_id = _hashed_id(
            "lr",
            category_code,
            user_id,
            product_id,
            str(review_row.get("timestamp") or ""),
            (title or "")[:120],
            review_text[:160],
        )
        if doc_id in seen_ids:
            continue

        seen_ids.add(doc_id)
        reviews_buffer.add(
            doc_id=doc_id,
            document=document,
            metadata=_metadata_from_row(
                doc_id=doc_id,
                category_code=category_code,
                product_id=product_id,
                brand_id=None,
                seller_id=None,
                user_id=user_id,
                doc_type="long_review",
                is_authoritative=False,
                source="amazon_2023/reviews",
                created_at=created_at,
            ),
        )
        count += 1

        if count >= docs_per_category:
            break

    return count


def populate_chroma_from_amazon_reviews(
    *,
    config: dict[str, Any],
    base_dir: str | Path,
    docs_per_category: int = 1000,
    upsert_batch_size: int = 200,
    category_codes: Sequence[str] | None = None,
    timeout_seconds: int = 60,
    reset_collections: bool = False,
) -> dict[str, dict[str, int]]:
    if docs_per_category <= 0:
        raise ValueError("docs_per_category must be > 0")
    if upsert_batch_size <= 0:
        raise ValueError("upsert_batch_size must be > 0")

    selected_codes = list(category_codes) if category_codes else list(CATEGORY_CODES)
    unknown = sorted(set(selected_codes) - set(CATEGORY_CODES))
    if unknown:
        raise ValueError(f"Unsupported category code(s): {', '.join(unknown)}")

    chroma_config = config.get("chroma", {})
    prefix = str(chroma_config.get("collection_prefix", ""))
    persist_dir = resolve_path(chroma_config.get("persist_dir", "data/chroma"), base_dir)
    client = create_persistent_client(persist_dir)
    embedder = create_embedder(chroma_config)

    descriptions_name = f"{prefix}product_descriptions"
    long_reviews_name = f"{prefix}long_reviews"
    policy_docs_name = f"{prefix}policy_docs"

    if reset_collections:
        for collection_name in (descriptions_name, long_reviews_name, policy_docs_name):
            try:
                client.delete_collection(name=collection_name)
            except Exception:
                pass

    descriptions_collection = client.get_or_create_collection(name=descriptions_name)
    long_reviews_collection = client.get_or_create_collection(name=long_reviews_name)
    policy_docs_collection = client.get_or_create_collection(name=policy_docs_name)

    descriptions_buffer = _CollectionBuffer(
        descriptions_collection,
        embedder=embedder,
        batch_size=upsert_batch_size,
    )
    long_reviews_buffer = _CollectionBuffer(
        long_reviews_collection,
        embedder=embedder,
        batch_size=upsert_batch_size,
    )
    policy_docs_buffer = _CollectionBuffer(
        policy_docs_collection,
        embedder=embedder,
        batch_size=upsert_batch_size,
    )

    stats: dict[str, dict[str, int]] = {}
    for category_code in selected_codes:
        descriptions_added, policy_added = _add_meta_docs_for_category(
            category_code=category_code,
            docs_per_category=docs_per_category,
            timeout_seconds=timeout_seconds,
            desc_buffer=descriptions_buffer,
            policy_buffer=policy_docs_buffer,
        )
        long_reviews_added = _add_long_review_docs_for_category(
            category_code=category_code,
            docs_per_category=docs_per_category,
            timeout_seconds=timeout_seconds,
            reviews_buffer=long_reviews_buffer,
        )
        stats[category_code] = {
            "product_descriptions_added": descriptions_added,
            "policy_docs_added": policy_added,
            "long_reviews_added": long_reviews_added,
            "docs_per_category_target": docs_per_category,
        }

    descriptions_buffer.flush()
    long_reviews_buffer.flush()
    policy_docs_buffer.flush()

    total_counts = {
        "product_descriptions_collection_count": int(descriptions_collection.count()),
        "long_reviews_collection_count": int(long_reviews_collection.count()),
        "policy_docs_collection_count": int(policy_docs_collection.count()),
        "product_descriptions_upserted_ops": descriptions_buffer.upserted,
        "long_reviews_upserted_ops": long_reviews_buffer.upserted,
        "policy_docs_upserted_ops": policy_docs_buffer.upserted,
        "embedding_backend": type(embedder).__name__,
        "embedding_model": getattr(embedder, "model", "deterministic-placeholder"),
        "collections_reset": bool(reset_collections),
    }
    stats["_totals"] = total_counts
    return stats
