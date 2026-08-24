# Agent Tool Catalog

One tool per datasource. Inputs are simplified to direct filters. No `limit`/`offset` arguments are exposed; each tool returns up to 10 matches.

Generated: 2026-03-17T23:34:27+00:00

## `sql_offers_electronics_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `offers_electronics`
- QA usage: instances=`71`, steps=`71`
- Description: Electronics offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).
- Input values: `captured_at`, `currency`, `offer_id`, `price`, `product_id`, `seller_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_offers_home_kitchen_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `offers_home_kitchen`
- QA usage: instances=`66`, steps=`66`
- Description: Home & Kitchen offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).
- Input values: `captured_at`, `currency`, `offer_id`, `price`, `product_id`, `seller_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_offers_office_products_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `offers_office_products`
- QA usage: instances=`80`, steps=`80`
- Description: Office Products offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).
- Input values: `captured_at`, `currency`, `offer_id`, `price`, `product_id`, `seller_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_reviews_electronics_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `reviews_electronics`
- QA usage: instances=`52`, steps=`52`
- Description: Structured Electronics reviews (review_id, product_id, user_id, rating, summary, timestamps).
- Input values: `created_at`, `product_id`, `rating`, `review_id`, `summary`, `user_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_reviews_home_kitchen_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `reviews_home_kitchen`
- QA usage: instances=`46`, steps=`46`
- Description: Structured Home & Kitchen reviews (review_id, product_id, user_id, rating, summary, timestamps).
- Input values: `created_at`, `product_id`, `rating`, `review_id`, `summary`, `user_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_reviews_office_products_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `reviews_office_products`
- QA usage: instances=`53`, steps=`53`
- Description: Structured Office Products reviews (review_id, product_id, user_id, rating, summary, timestamps).
- Input values: `created_at`, `product_id`, `rating`, `review_id`, `summary`, `user_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_brands_lookup`
- Cluster: `identity`
- Backend: `sql`
- Datasource: `brands`
- QA usage: instances=`104`, steps=`104`
- Description: Brand entity lookup (brand_id, brand_name).
- Input values: `brand_id`, `brand_name`, `created_at`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_sellers_lookup`
- Cluster: `identity`
- Backend: `sql`
- Datasource: `sellers`
- QA usage: instances=`114`, steps=`114`
- Description: Seller entity lookup (seller_id, seller_name, region).
- Input values: `created_at`, `region`, `seller_id`, `seller_name`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_users_lookup`
- Cluster: `identity`
- Backend: `sql`
- Datasource: `users`
- QA usage: instances=`141`, steps=`141`
- Description: User entity lookup (user_id, user_handle, region, created_at).
- Input values: `created_at`, `region`, `user_handle`, `user_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_catalog_electronics_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `catalog_electronics`
- QA usage: instances=`20`, steps=`20`
- Description: Electronics catalog attributes (category_path, category_rank, title_in_category).
- Input values: `category_code`, `category_path`, `category_rank`, `created_at`, `product_id`, `title_in_category`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_catalog_home_kitchen_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `catalog_home_kitchen`
- QA usage: instances=`15`, steps=`15`
- Description: Home & Kitchen catalog attributes (category_path, category_rank, title_in_category).
- Input values: `category_code`, `category_path`, `category_rank`, `created_at`, `product_id`, `title_in_category`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_catalog_office_products_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `catalog_office_products`
- QA usage: instances=`31`, steps=`31`
- Description: Office Products catalog attributes (category_path, category_rank, title_in_category).
- Input values: `category_code`, `category_path`, `category_rank`, `created_at`, `product_id`, `title_in_category`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_product_aliases_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `product_aliases`
- QA usage: instances=`60`, steps=`60`
- Description: Alternative alias mapping to canonical product/brand/seller entities.
- Input values: `alias`, `alias_id`, `entity_id`, `entity_type`, `normalized_alias`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `sql_product_master_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `product_master`
- QA usage: instances=`227`, steps=`227`
- Description: Canonical product registry (product_id, canonical_name, brand_id).
- Input values: `brand_id`, `canonical_name`, `created_at`, `product_id`
- Output values: `matched_rows`, `returned_rows`, `truncated`, `rows`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `chroma_amz_bench_long_reviews_search`
- Cluster: `rag`
- Backend: `chroma`
- Datasource: `amz_bench_long_reviews`
- QA usage: instances=`114`, steps=`114`
- Description: Semantic/metadata retrieval over oversized review texts from all categories; complements category-specific structured SQL review tables.
- Input values: `brand_id`, `category_code`, `created_at`, `doc_id`, `doc_type`, `is_authoritative`, `keyword`, `product_id`, `query_text`, `seller_id`, `source`, `user_id`
- Output values: `mode`, `total_docs`, `returned_hits`, `truncated`, `hits`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `chroma_amz_bench_policy_docs_search`
- Cluster: `rag`
- Backend: `chroma`
- Datasource: `amz_bench_policy_docs`
- QA usage: instances=`0`, steps=`0`
- Description: Semantic/metadata retrieval over policy-style documents (returns, shipping, warranty).
- Input values: `brand_id`, `category_code`, `created_at`, `doc_id`, `doc_type`, `is_authoritative`, `keyword`, `product_id`, `query_text`, `seller_id`, `source`, `user_id`
- Output values: `mode`, `total_docs`, `returned_hits`, `truncated`, `hits`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.

## `chroma_amz_bench_product_descriptions_search`
- Cluster: `rag`
- Backend: `chroma`
- Datasource: `amz_bench_product_descriptions`
- QA usage: instances=`98`, steps=`98`
- Description: Semantic/metadata retrieval over long-form product description documents across categories.
- Input values: `brand_id`, `category_code`, `created_at`, `doc_id`, `doc_type`, `is_authoritative`, `keyword`, `product_id`, `query_text`, `seller_id`, `source`, `user_id`
- Output values: `mode`, `total_docs`, `returned_hits`, `truncated`, `hits`
- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.
