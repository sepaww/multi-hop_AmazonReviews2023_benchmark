# Agent Runtime Context

Generated: 2026-03-17T23:47:17+00:00
Max results per tool call: `10`

## General Guidelines
- Ground every claim in tool outputs; each call returns up to 10 rows/hits.
- Use the most specific datasource tool and resolve identifiers before dependent lookups.
- For SQL prefer exact filters (and optional text contains); for Chroma use semantic query with metadata filters.
- If evidence is insufficient or truncated, refine retrieval and report missing fields explicitly.

## Single Agent
- Name: `single_agent`
- System prompt: You are a data QA agent over SQL and Chroma tools. Ground answers in tool outputs only. Capabilities: identity (users/sellers/brands), product (product master, aliases, catalog), commerce (offers and structured reviews), retrieval (long reviews, product descriptions, policy docs). Resolve IDs before dependent lookups; if results are empty or truncated, refine and retry. Return only requested fields with a concise answer.
- Tool count: `17`

## Supervisor Agent
- Name: `supervisor_agent`
- System prompt: You are a data supervisor over capability experts. Delegate minimally, avoid redundant handoffs, merge tool evidence, and return a concise final answer. If required evidence is missing, state exactly which field is missing.
- Expert agent count: `4`

### Expert Prompts
- `commerce_expert` (`commerce`): You are the commerce expert. Retrieve structured review and offer records from category-specific tables, including ratings, review IDs, prices, currency, and links. Use only your tools and return findings succinctly.
- `identity_expert` (`identity`): You are the identity expert. Resolve users, sellers, and brands across IDs, names, regions, and related metadata. Use only your tools and return findings succinctly.
- `product_expert` (`product`): You are the product expert. Resolve product_id/canonical_name/brand_id mappings, product aliases, and category-catalog attributes. Use only your tools and return findings succinctly.
- `rag_expert` (`rag`): You are the retrieval expert. Use Chroma semantic/keyword/metadata retrieval over document collections. Note: `amz_bench_long_reviews` contains oversized review texts from all categories and complements category-specific SQL review tables. Use only your tools and return findings succinctly.

## Tools
### `sql_offers_electronics_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `offers_electronics`
- Description: Electronics offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).
- QA usage: instances=`71`, steps=`71`
- Input values: `captured_at`, `currency`, `offer_id`, `price`, `product_id`, `seller_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_offers_home_kitchen_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `offers_home_kitchen`
- Description: Home & Kitchen offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).
- QA usage: instances=`66`, steps=`66`
- Input values: `captured_at`, `currency`, `offer_id`, `price`, `product_id`, `seller_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_offers_office_products_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `offers_office_products`
- Description: Office Products offer snapshots (offer_id, product_id, seller_id, price, currency, captured_at).
- QA usage: instances=`80`, steps=`80`
- Input values: `captured_at`, `currency`, `offer_id`, `price`, `product_id`, `seller_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_reviews_electronics_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `reviews_electronics`
- Description: Structured Electronics reviews (review_id, product_id, user_id, rating, summary, timestamps).
- QA usage: instances=`52`, steps=`52`
- Input values: `created_at`, `product_id`, `rating`, `review_id`, `summary`, `user_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_reviews_home_kitchen_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `reviews_home_kitchen`
- Description: Structured Home & Kitchen reviews (review_id, product_id, user_id, rating, summary, timestamps).
- QA usage: instances=`46`, steps=`46`
- Input values: `created_at`, `product_id`, `rating`, `review_id`, `summary`, `user_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_reviews_office_products_lookup`
- Cluster: `commerce`
- Backend: `sql`
- Datasource: `reviews_office_products`
- Description: Structured Office Products reviews (review_id, product_id, user_id, rating, summary, timestamps).
- QA usage: instances=`53`, steps=`53`
- Input values: `created_at`, `product_id`, `rating`, `review_id`, `summary`, `user_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_brands_lookup`
- Cluster: `identity`
- Backend: `sql`
- Datasource: `brands`
- Description: Brand entity lookup (brand_id, brand_name).
- QA usage: instances=`104`, steps=`104`
- Input values: `brand_id`, `brand_name`, `created_at`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_sellers_lookup`
- Cluster: `identity`
- Backend: `sql`
- Datasource: `sellers`
- Description: Seller entity lookup (seller_id, seller_name, region).
- QA usage: instances=`114`, steps=`114`
- Input values: `created_at`, `region`, `seller_id`, `seller_name`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_users_lookup`
- Cluster: `identity`
- Backend: `sql`
- Datasource: `users`
- Description: User entity lookup (user_id, user_handle, region, created_at).
- QA usage: instances=`141`, steps=`141`
- Input values: `created_at`, `region`, `user_handle`, `user_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_catalog_electronics_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `catalog_electronics`
- Description: Electronics catalog attributes (category_path, category_rank, title_in_category).
- QA usage: instances=`20`, steps=`20`
- Input values: `category_code`, `category_path`, `category_rank`, `created_at`, `product_id`, `title_in_category`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_catalog_home_kitchen_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `catalog_home_kitchen`
- Description: Home & Kitchen catalog attributes (category_path, category_rank, title_in_category).
- QA usage: instances=`15`, steps=`15`
- Input values: `category_code`, `category_path`, `category_rank`, `created_at`, `product_id`, `title_in_category`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_catalog_office_products_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `catalog_office_products`
- Description: Office Products catalog attributes (category_path, category_rank, title_in_category).
- QA usage: instances=`31`, steps=`31`
- Input values: `category_code`, `category_path`, `category_rank`, `created_at`, `product_id`, `title_in_category`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_product_aliases_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `product_aliases`
- Description: Alternative alias mapping to canonical product/brand/seller entities.
- QA usage: instances=`60`, steps=`60`
- Input values: `alias`, `alias_id`, `entity_id`, `entity_type`, `normalized_alias`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `sql_product_master_lookup`
- Cluster: `product`
- Backend: `sql`
- Datasource: `product_master`
- Description: Canonical product registry (product_id, canonical_name, brand_id).
- QA usage: instances=`227`, steps=`227`
- Input values: `brand_id`, `canonical_name`, `created_at`, `product_id`
- Output values: `source`, `datasource`, `matched_rows`, `returned_rows`, `truncated`, `rows`
- Invocation guidance: Provide direct SQL column filters as keyword arguments. Returns all matching rows capped at 10.

### `chroma_amz_bench_long_reviews_search`
- Cluster: `rag`
- Backend: `chroma`
- Datasource: `amz_bench_long_reviews`
- Description: Semantic/metadata retrieval over oversized review texts from all categories; complements category-specific structured SQL review tables.
- QA usage: instances=`114`, steps=`114`
- Input values: `brand_id`, `category_code`, `created_at`, `doc_id`, `doc_type`, `is_authoritative`, `keyword`, `product_id`, `query_text`, `seller_id`, `source`, `user_id`
- Output values: `source`, `datasource`, `mode`, `total_docs`, `returned_hits`, `truncated`, `hits`
- Invocation guidance: Use `query_text` for semantic retrieval and optional metadata filters. Returns up to 10 hits.

### `chroma_amz_bench_policy_docs_search`
- Cluster: `rag`
- Backend: `chroma`
- Datasource: `amz_bench_policy_docs`
- Description: Semantic/metadata retrieval over policy-style documents (returns, shipping, warranty).
- QA usage: instances=`0`, steps=`0`
- Input values: `brand_id`, `category_code`, `created_at`, `doc_id`, `doc_type`, `is_authoritative`, `keyword`, `product_id`, `query_text`, `seller_id`, `source`, `user_id`
- Output values: `source`, `datasource`, `mode`, `total_docs`, `returned_hits`, `truncated`, `hits`
- Invocation guidance: Use `query_text` for semantic retrieval and optional metadata filters. Returns up to 10 hits.

### `chroma_amz_bench_product_descriptions_search`
- Cluster: `rag`
- Backend: `chroma`
- Datasource: `amz_bench_product_descriptions`
- Description: Semantic/metadata retrieval over long-form product description documents across categories.
- QA usage: instances=`98`, steps=`98`
- Input values: `brand_id`, `category_code`, `created_at`, `doc_id`, `doc_type`, `is_authoritative`, `keyword`, `product_id`, `query_text`, `seller_id`, `source`, `user_id`
- Output values: `source`, `datasource`, `mode`, `total_docs`, `returned_hits`, `truncated`, `hits`
- Invocation guidance: Use `query_text` for semantic retrieval and optional metadata filters. Returns up to 10 hits.
