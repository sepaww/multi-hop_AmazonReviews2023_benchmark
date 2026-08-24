from __future__ import annotations

from sqlalchemy import Column, DateTime, Float, ForeignKey, Index, Integer, MetaData, Table, Text

CATEGORY_NAME_TO_CODE = {
    "Electronics": "electronics",
    "Home & Kitchen": "home_kitchen",
    "Office Products": "office_products",
}
CATEGORY_CODES = tuple(CATEGORY_NAME_TO_CODE.values())

metadata = MetaData()


def category_code_for_name(category_name: str) -> str:
    name = category_name.strip()
    if name in CATEGORY_NAME_TO_CODE:
        return CATEGORY_NAME_TO_CODE[name]

    lowered = name.lower()
    for display_name, code in CATEGORY_NAME_TO_CODE.items():
        if lowered == display_name.lower() or lowered == code:
            return code

    raise KeyError(f"Unknown category name: {category_name}")


brands = Table(
    "brands",
    metadata,
    Column("brand_id", Text, primary_key=True),
    Column("brand_name", Text, nullable=False),
    Column("created_at", DateTime, nullable=False),
)
Index("ix_brands_brand_name", brands.c.brand_name)

sellers = Table(
    "sellers",
    metadata,
    Column("seller_id", Text, primary_key=True),
    Column("seller_name", Text, nullable=False),
    Column("region", Text, nullable=True),
    Column("created_at", DateTime, nullable=False),
)
Index("ix_sellers_seller_name", sellers.c.seller_name)
Index("ix_sellers_region", sellers.c.region)

users = Table(
    "users",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("user_handle", Text, nullable=True),
    Column("region", Text, nullable=True),
    Column("created_at", DateTime, nullable=False),
)
Index("ix_users_region", users.c.region)
Index("ix_users_user_handle", users.c.user_handle)

product_master = Table(
    "product_master",
    metadata,
    Column("product_id", Text, primary_key=True),
    Column("canonical_name", Text, nullable=False),
    Column("brand_id", Text, ForeignKey("brands.brand_id"), nullable=True),
    Column("created_at", DateTime, nullable=False),
)
Index("ix_product_master_canonical_name", product_master.c.canonical_name)
Index("ix_product_master_brand_id", product_master.c.brand_id)

product_aliases = Table(
    "product_aliases",
    metadata,
    Column("alias_id", Integer, primary_key=True, autoincrement=True),
    Column("entity_type", Text, nullable=False),
    Column("entity_id", Text, nullable=False),
    Column("alias", Text, nullable=False),
    Column("normalized_alias", Text, nullable=False),
)
Index("ix_product_aliases_normalized_alias", product_aliases.c.normalized_alias)
Index("ix_product_aliases_entity_type_entity_id", product_aliases.c.entity_type, product_aliases.c.entity_id)


CATEGORY_TABLES: dict[str, dict[str, Table]] = {}


def _define_category_tables(code: str) -> dict[str, Table]:
    catalog = Table(
        f"catalog_{code}",
        metadata,
        Column("product_id", Text, ForeignKey("product_master.product_id"), primary_key=True),
        Column("category_code", Text, nullable=False),
        Column("category_path", Text, nullable=True),
        Column("category_rank", Integer, nullable=True),
        Column("title_in_category", Text, nullable=False),
        Column("created_at", DateTime, nullable=False),
    )
    Index(f"ix_catalog_{code}_category_code", catalog.c.category_code)
    Index(f"ix_catalog_{code}_title_in_category", catalog.c.title_in_category)

    reviews = Table(
        f"reviews_{code}",
        metadata,
        Column("review_id", Text, primary_key=True),
        Column("product_id", Text, ForeignKey("product_master.product_id"), nullable=False),
        Column("user_id", Text, ForeignKey("users.user_id"), nullable=False),
        Column("rating", Integer, nullable=False),
        Column("summary", Text, nullable=True),
        Column("created_at", DateTime, nullable=False),
    )
    Index(f"ix_reviews_{code}_product_id", reviews.c.product_id)
    Index(f"ix_reviews_{code}_user_id", reviews.c.user_id)
    Index(f"ix_reviews_{code}_rating", reviews.c.rating)
    Index(f"ix_reviews_{code}_created_at", reviews.c.created_at)

    offers = Table(
        f"offers_{code}",
        metadata,
        Column("offer_id", Text, primary_key=True),
        Column("product_id", Text, ForeignKey("product_master.product_id"), nullable=False),
        Column("seller_id", Text, ForeignKey("sellers.seller_id"), nullable=False),
        Column("currency", Text, nullable=False),
        Column("price", Float, nullable=False),
        Column("captured_at", DateTime, nullable=False),
    )
    Index(f"ix_offers_{code}_product_id", offers.c.product_id)
    Index(f"ix_offers_{code}_seller_id", offers.c.seller_id)
    Index(f"ix_offers_{code}_captured_at", offers.c.captured_at)

    return {"catalog": catalog, "reviews": reviews, "offers": offers}


for _code in CATEGORY_CODES:
    CATEGORY_TABLES[_code] = _define_category_tables(_code)


def expected_table_names() -> list[str]:
    names = [
        "brands",
        "sellers",
        "users",
        "product_master",
        "product_aliases",
    ]
    for code in CATEGORY_CODES:
        names.extend([f"catalog_{code}", f"reviews_{code}", f"offers_{code}"])
    return names


def expected_index_names() -> dict[str, set[str]]:
    index_map: dict[str, set[str]] = {
        "brands": {"ix_brands_brand_name"},
        "sellers": {"ix_sellers_seller_name", "ix_sellers_region"},
        "users": {"ix_users_region", "ix_users_user_handle"},
        "product_master": {"ix_product_master_canonical_name", "ix_product_master_brand_id"},
        "product_aliases": {
            "ix_product_aliases_normalized_alias",
            "ix_product_aliases_entity_type_entity_id",
        },
    }
    for code in CATEGORY_CODES:
        index_map[f"catalog_{code}"] = {
            f"ix_catalog_{code}_category_code",
            f"ix_catalog_{code}_title_in_category",
        }
        index_map[f"reviews_{code}"] = {
            f"ix_reviews_{code}_product_id",
            f"ix_reviews_{code}_user_id",
            f"ix_reviews_{code}_rating",
            f"ix_reviews_{code}_created_at",
        }
        index_map[f"offers_{code}"] = {
            f"ix_offers_{code}_product_id",
            f"ix_offers_{code}_seller_id",
            f"ix_offers_{code}_captured_at",
        }
    return index_map


def expected_columns() -> dict[str, set[str]]:
    columns: dict[str, set[str]] = {
        "brands": {"brand_id", "brand_name", "created_at"},
        "sellers": {"seller_id", "seller_name", "region", "created_at"},
        "users": {"user_id", "user_handle", "region", "created_at"},
        "product_master": {"product_id", "canonical_name", "brand_id", "created_at"},
        "product_aliases": {"alias_id", "entity_type", "entity_id", "alias", "normalized_alias"},
    }
    for code in CATEGORY_CODES:
        columns[f"catalog_{code}"] = {
            "product_id",
            "category_code",
            "category_path",
            "category_rank",
            "title_in_category",
            "created_at",
        }
        columns[f"reviews_{code}"] = {
            "review_id",
            "product_id",
            "user_id",
            "rating",
            "summary",
            "created_at",
        }
        columns[f"offers_{code}"] = {
            "offer_id",
            "product_id",
            "seller_id",
            "currency",
            "price",
            "captured_at",
        }
    return columns


def expected_foreign_keys() -> dict[str, list[tuple[str, str, str]]]:
    fks: dict[str, list[tuple[str, str, str]]] = {
        "product_master": [("brand_id", "brands", "brand_id")],
    }
    for code in CATEGORY_CODES:
        fks[f"catalog_{code}"] = [("product_id", "product_master", "product_id")]
        fks[f"reviews_{code}"] = [
            ("product_id", "product_master", "product_id"),
            ("user_id", "users", "user_id"),
        ]
        fks[f"offers_{code}"] = [
            ("product_id", "product_master", "product_id"),
            ("seller_id", "sellers", "seller_id"),
        ]
    return fks
