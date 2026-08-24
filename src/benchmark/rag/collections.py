from __future__ import annotations

REQUIRED_COLLECTIONS = [
    "product_descriptions",
    "long_reviews",
    "policy_docs",
]

OPTIONAL_COLLECTIONS = [
    "faq_general",
    "promo_blog_posts",
    "marketing_blurbs",
]

DOCUMENT_METADATA_KEYS = [
    "doc_id",
    "category_code",
    "product_id",
    "brand_id",
    "seller_id",
    "user_id",
    "doc_type",
    "is_authoritative",
    "source",
    "created_at",
]


def prefixed_collection_names(prefix: str, include_optional: bool = True) -> list[str]:
    base = list(REQUIRED_COLLECTIONS)
    if include_optional:
        base.extend(OPTIONAL_COLLECTIONS)
    return [f"{prefix}{name}" for name in base]
