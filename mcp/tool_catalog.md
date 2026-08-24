# MCP Tool Catalog

This project serves MCP tools from curated specs in:

- `src/benchmark/tools/tool_specs.json`

Tools are generated from live SQL tables and Chroma collections via:

- `python -m benchmark.cli generate-tool-specs --refresh-descriptions`

And served over stdio via:

- `python -m benchmark.cli serve-mcp`

## Spec Shape (Current)

Each tool in `tool_specs.json` includes:

- `tool_name`: unique MCP tool name
- `expert_name`: stable internal label
- `backend`: `sql` or `chroma`
- `category_code`: `electronics` | `home_kitchen` | `office_products` | `null`
- `source_name`: SQL table name or Chroma collection name
- `description`: single descriptive text shown to the model
- `input_schema`: available input variables
- `output_schema`: returned structure

The old structured guidance blocks (`when_to_use`, `when_not_to_use`, `common_confusions`, `examples`, `negative_examples`) are intentionally removed from tool specs.

## SQL Tool Behavior

For SQL tools, agents can pass top-level column filters directly, e.g.:

```json
{
  "name": "sql_users_lookup",
  "arguments": {
    "user_handle": "happy_folk7899",
    "limit": 10
  }
}
```

Supported query controls (when present in schema):

- direct column equals filters (top-level keys)
- `contains` (substring filters)
- `columns` (return subset)
- `order_by`
- `limit`, `offset`

No raw SQL is accepted.

## Chroma Tool Behavior

For Chroma tools, agents can use:

- `query_text` for semantic search
- `keyword` for keyword filtering
- metadata filters either in `metadata_filters` or via top-level metadata keys
- `limit`, `offset`

Example:

```json
{
  "name": "chroma_amz_bench_long_reviews_search",
  "arguments": {
    "query_text": "battery drains quickly",
    "category_code": "electronics",
    "limit": 5
  }
}
```
