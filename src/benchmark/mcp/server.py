from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from benchmark.config import get_sql_url, resolve_path
from benchmark.rag.chroma_client import create_persistent_client
from benchmark.rag.collections import DOCUMENT_METADATA_KEYS
from benchmark.rag.embeddings import create_embedder
from benchmark.tools.registry import load_and_validate_tool_specs

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "benchmark-db-mcp"
SERVER_VERSION = "0.1.0"
DEFAULT_SQL_LIMIT = 20
MAX_SQL_LIMIT = 200
DEFAULT_CHROMA_LIMIT = 5
MAX_CHROMA_LIMIT = 50


def _quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:  # pragma: no cover - defensive fallback
            return str(value)
    return str(value)


def _parse_positive_int(value: Any, *, default: int, maximum: int) -> int:
    if value is None:
        return default
    n = int(value)
    if n < 1:
        raise ValueError("Value must be >= 1")
    return min(n, maximum)


def _parse_nonnegative_int(value: Any, *, default: int, maximum: int) -> int:
    if value is None:
        return default
    n = int(value)
    if n < 0:
        raise ValueError("Value must be >= 0")
    return min(n, maximum)


@dataclass(frozen=True)
class SqlTableTool:
    tool_name: str
    table_name: str
    columns: tuple[str, ...]
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


@dataclass(frozen=True)
class ChromaCollectionTool:
    tool_name: str
    collection_name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class ToolCatalog:
    def __init__(
        self,
        *,
        config: dict[str, Any],
        base_dir: str | Path,
        tool_specs_path: str | Path | None = None,
    ):
        self._config = config
        self._base_dir = Path(base_dir).resolve()
        self._tool_specs_path = Path(tool_specs_path) if tool_specs_path else None
        self._sql_engine = self._build_sql_engine()
        self._query_embedder = self._build_query_embedder()
        self._sql_tables = self._inspect_sql_tables()
        self._chroma_collections = self._inspect_chroma_collections()
        self._sql_table_tools, self._chroma_collection_tools = self._build_tools_from_specs()

    def _build_sql_engine(self) -> Engine:
        sql_url = get_sql_url(self._config, self._base_dir)
        return create_engine(sql_url, future=True)

    def _build_query_embedder(self) -> Any:
        chroma_cfg = self._config.get("chroma", {})
        try:
            return create_embedder(chroma_cfg)
        except Exception as exc:
            raise RuntimeError(f"Unable to initialize query embedder for MCP tools: {exc}") from exc

    def _inspect_sql_tables(self) -> dict[str, tuple[str, ...]]:
        tables: dict[str, tuple[str, ...]] = {}
        try:
            inspector = inspect(self._sql_engine)
            for table_name in sorted(inspector.get_table_names()):
                cols = tuple(column["name"] for column in inspector.get_columns(table_name))
                tables[table_name] = cols
        except SQLAlchemyError as exc:
            raise RuntimeError(f"Unable to inspect SQL database for MCP tools: {exc}") from exc
        return tables

    def _inspect_chroma_collections(self) -> set[str]:
        chroma_cfg = self._config.get("chroma", {})
        chroma_dir = resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), self._base_dir)
        if not chroma_dir.exists():
            return set()

        try:
            client = create_persistent_client(chroma_dir)
            names: set[str] = set()
            for item in client.list_collections():
                name = item if isinstance(item, str) else str(item.name)
                names.add(name)
        except Exception as exc:
            raise RuntimeError(f"Unable to inspect Chroma collections for MCP tools: {exc}") from exc
        return names

    def _build_tools_from_specs(self) -> tuple[dict[str, SqlTableTool], dict[str, ChromaCollectionTool]]:
        descriptors = load_and_validate_tool_specs(tool_specs_path=self._tool_specs_path)
        sql_tools: dict[str, SqlTableTool] = {}
        chroma_tools: dict[str, ChromaCollectionTool] = {}
        missing: list[str] = []

        for spec in descriptors:
            if spec.backend == "sql":
                columns = self._sql_tables.get(spec.source_name)
                if columns is None:
                    missing.append(f"{spec.tool_name} -> SQL table '{spec.source_name}'")
                    continue
                sql_tools[spec.tool_name] = SqlTableTool(
                    tool_name=spec.tool_name,
                    table_name=spec.source_name,
                    columns=columns,
                    description=spec.description,
                    input_schema=spec.input_schema,
                    output_schema=spec.output_schema,
                )
            elif spec.backend == "chroma":
                if spec.source_name not in self._chroma_collections:
                    missing.append(f"{spec.tool_name} -> Chroma collection '{spec.source_name}'")
                    continue
                chroma_tools[spec.tool_name] = ChromaCollectionTool(
                    tool_name=spec.tool_name,
                    collection_name=spec.source_name,
                    description=spec.description,
                    input_schema=spec.input_schema,
                    output_schema=spec.output_schema,
                )

        if missing:
            raise RuntimeError(
                "tool_specs.json references missing runtime sources: " + "; ".join(missing)
            )
        return sql_tools, chroma_tools

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for tool in self._sql_table_tools.values():
            tools.append(
                {
                    "name": tool.tool_name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                }
            )
        for tool in self._chroma_collection_tools.values():
            tools.append(
                {
                    "name": tool.tool_name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                }
            )
        return tools

    @staticmethod
    def _extract_sql_filters(tool: SqlTableTool, arguments: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        filters = arguments.get("filters") or {}
        contains = arguments.get("contains") or {}
        if not isinstance(filters, dict):
            raise ValueError("filters must be an object")
        if not isinstance(contains, dict):
            raise ValueError("contains must be an object")

        reserved = {"filters", "contains", "columns", "order_by", "limit", "offset"}
        col_set = set(tool.columns)
        for key, value in arguments.items():
            if key in reserved:
                continue
            if key in col_set:
                filters.setdefault(key, value)
            else:
                raise ValueError(
                    f"Unknown argument for {tool.tool_name}: {key}. "
                    f"Allowed columns: {', '.join(sorted(col_set))}"
                )
        return filters, contains

    @staticmethod
    def _extract_chroma_metadata_filters(arguments: dict[str, Any]) -> dict[str, Any]:
        metadata_filters = arguments.get("metadata_filters") or {}
        if not isinstance(metadata_filters, dict):
            raise ValueError("metadata_filters must be an object")

        reserved = {"query_text", "keyword", "metadata_filters", "limit", "offset"}
        for key, value in arguments.items():
            if key in reserved:
                continue
            if key in DOCUMENT_METADATA_KEYS:
                metadata_filters.setdefault(key, value)
            else:
                raise ValueError(
                    f"Unknown argument: {key}. Use metadata_filters or known metadata keys."
                )
        return metadata_filters

    def _call_sql_tool(self, tool: SqlTableTool, arguments: dict[str, Any]) -> dict[str, Any]:
        filters, contains = self._extract_sql_filters(tool, arguments)
        columns = arguments.get("columns") or list(tool.columns)
        order_by = arguments.get("order_by") or []

        if not isinstance(columns, list) or not all(isinstance(v, str) for v in columns):
            raise ValueError("columns must be an array of strings")
        if not columns:
            raise ValueError("columns cannot be empty")
        if not isinstance(order_by, list):
            raise ValueError("order_by must be an array")

        column_set = set(tool.columns)
        for col in columns:
            if col not in column_set:
                raise ValueError(f"Unknown column for {tool.table_name}: {col}")

        where_parts: list[str] = []
        params: dict[str, Any] = {}
        bind_index = 0

        for key, value in filters.items():
            if key not in column_set:
                raise ValueError(f"Unknown filter column for {tool.table_name}: {key}")
            quoted = _quote_identifier(key)
            if value is None:
                where_parts.append(f"{quoted} IS NULL")
            else:
                bind_name = f"p{bind_index}"
                bind_index += 1
                where_parts.append(f"{quoted} = :{bind_name}")
                params[bind_name] = value

        for key, value in contains.items():
            if key not in column_set:
                raise ValueError(f"Unknown contains column for {tool.table_name}: {key}")
            bind_name = f"p{bind_index}"
            bind_index += 1
            quoted = _quote_identifier(key)
            where_parts.append(f"LOWER(CAST({quoted} AS TEXT)) LIKE :{bind_name}")
            params[bind_name] = f"%{str(value).lower()}%"

        order_parts: list[str] = []
        for item in order_by:
            if not isinstance(item, dict):
                raise ValueError("Each order_by entry must be an object")
            col = item.get("column")
            if not isinstance(col, str) or col not in column_set:
                raise ValueError(f"Invalid order_by column for {tool.table_name}: {col}")
            direction_raw = str(item.get("direction", "asc")).lower()
            direction = "DESC" if direction_raw == "desc" else "ASC"
            order_parts.append(f"{_quote_identifier(col)} {direction}")

        limit = _parse_positive_int(arguments.get("limit"), default=DEFAULT_SQL_LIMIT, maximum=MAX_SQL_LIMIT)
        offset = _parse_nonnegative_int(arguments.get("offset"), default=0, maximum=1_000_000)
        params["limit"] = limit
        params["offset"] = offset

        table_quoted = _quote_identifier(tool.table_name)
        select_cols = ", ".join(_quote_identifier(col) for col in columns)
        where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        order_clause = f" ORDER BY {', '.join(order_parts)}" if order_parts else ""

        rows_sql = f"SELECT {select_cols} FROM {table_quoted}{where_clause}{order_clause} LIMIT :limit OFFSET :offset"
        count_sql = f"SELECT COUNT(*) AS c FROM {table_quoted}{where_clause}"

        try:
            with self._sql_engine.connect() as connection:
                result_rows = list(connection.execute(text(rows_sql), params).mappings())
                count_params = {k: v for k, v in params.items() if k not in {"limit", "offset"}}
                total_count = int(connection.execute(text(count_sql), count_params).scalar_one())
        except SQLAlchemyError as exc:
            raise RuntimeError(f"SQL tool '{tool.tool_name}' failed: {exc}") from exc

        return {
            "source": "sql",
            "table": tool.table_name,
            "selected_columns": columns,
            "filters": _json_safe(filters),
            "contains": _json_safe(contains),
            "order_by": _json_safe(order_by),
            "limit": limit,
            "offset": offset,
            "total_rows": total_count,
            "rows": [_json_safe(dict(row)) for row in result_rows],
        }

    def _call_chroma_tool(self, tool: ChromaCollectionTool, arguments: dict[str, Any]) -> dict[str, Any]:
        chroma_cfg = self._config.get("chroma", {})
        chroma_dir = resolve_path(chroma_cfg.get("persist_dir", "data/chroma"), self._base_dir)
        if not chroma_dir.exists():
            raise FileNotFoundError(f"Chroma directory does not exist: {chroma_dir}")

        query_text_raw = arguments.get("query_text")
        keyword_raw = arguments.get("keyword")
        metadata_filters = self._extract_chroma_metadata_filters(arguments)

        query_text = str(query_text_raw).strip() if query_text_raw is not None else ""
        keyword = str(keyword_raw).strip() if keyword_raw is not None else ""
        limit = _parse_positive_int(arguments.get("limit"), default=DEFAULT_CHROMA_LIMIT, maximum=MAX_CHROMA_LIMIT)
        offset = _parse_nonnegative_int(arguments.get("offset"), default=0, maximum=1_000_000)

        where = metadata_filters if metadata_filters else None
        where_document = {"$contains": keyword} if keyword else None

        client = create_persistent_client(chroma_dir)
        collection = client.get_collection(name=tool.collection_name)

        if query_text:
            payload: dict[str, Any]
            if self._query_embedder is not None:
                vector = self._query_embedder.embed_documents([query_text])[0]
                payload = collection.query(
                    query_embeddings=[vector],
                    n_results=limit,
                    where=where,
                    where_document=where_document,
                    include=["documents", "metadatas", "distances"],
                )
            else:
                payload = collection.query(
                    query_texts=[query_text],
                    n_results=limit,
                    where=where,
                    where_document=where_document,
                    include=["documents", "metadatas", "distances"],
                )
            ids = (payload.get("ids") or [[]])[0]
            docs = (payload.get("documents") or [[]])[0]
            metas = (payload.get("metadatas") or [[]])[0]
            distances = (payload.get("distances") or [[]])[0]
            hits: list[dict[str, Any]] = []
            for idx, doc_id in enumerate(ids):
                hits.append(
                    {
                        "id": _json_safe(doc_id),
                        "document": _json_safe(docs[idx] if idx < len(docs) else None),
                        "metadata": _json_safe(metas[idx] if idx < len(metas) else {}),
                        "distance": _json_safe(distances[idx] if idx < len(distances) else None),
                    }
                )
            return {
                "source": "chroma",
                "collection": tool.collection_name,
                "mode": "semantic",
                "query_text": query_text,
                "keyword": keyword or None,
                "metadata_filters": _json_safe(metadata_filters),
                "limit": limit,
                "offset": 0,
                "total_docs": int(collection.count()),
                "hits": hits,
            }

        payload = collection.get(
            limit=limit,
            offset=offset,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas"],
        )
        ids = payload.get("ids") or []
        docs = payload.get("documents") or []
        metas = payload.get("metadatas") or []
        hits = []
        for idx, doc_id in enumerate(ids):
            hits.append(
                {
                    "id": _json_safe(doc_id),
                    "document": _json_safe(docs[idx] if idx < len(docs) else None),
                    "metadata": _json_safe(metas[idx] if idx < len(metas) else {}),
                    "distance": None,
                }
            )
        return {
            "source": "chroma",
            "collection": tool.collection_name,
            "mode": "keyword_or_browse",
            "query_text": None,
            "keyword": keyword or None,
            "metadata_filters": _json_safe(metadata_filters),
            "limit": limit,
            "offset": offset,
            "total_docs": int(collection.count()),
            "hits": hits,
        }

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments or {}
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be an object")

        sql_tool = self._sql_table_tools.get(name)
        if sql_tool is not None:
            return self._call_sql_tool(sql_tool, args)

        chroma_tool = self._chroma_collection_tools.get(name)
        if chroma_tool is not None:
            return self._call_chroma_tool(chroma_tool, args)

        raise KeyError(f"Unknown tool: {name}")


class StdioJSONRPC:
    def __init__(self, *, in_stream: Any = None, out_stream: Any = None):
        self._in = in_stream if in_stream is not None else sys.stdin.buffer
        self._out = out_stream if out_stream is not None else sys.stdout.buffer

    def read_message(self) -> dict[str, Any] | None:
        headers: dict[str, str] = {}
        while True:
            line = self._in.readline()
            if not line:
                return None
            if line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("utf-8", errors="replace").strip()
            if not decoded:
                break
            if ":" not in decoded:
                continue
            key, value = decoded.split(":", 1)
            headers[key.strip().lower()] = value.strip()

        content_length_raw = headers.get("content-length")
        if not content_length_raw:
            return None
        content_length = int(content_length_raw)
        payload = self._in.read(content_length)
        if not payload:
            return None
        return json.loads(payload.decode("utf-8", errors="replace"))

    def write_message(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header = f"Content-Length: {len(encoded)}\r\nContent-Type: application/json\r\n\r\n".encode("ascii")
        self._out.write(header)
        self._out.write(encoded)
        self._out.flush()


class BenchmarkMCPServer:
    def __init__(self, *, config: dict[str, Any], base_dir: str | Path, tool_specs_path: str | Path | None = None):
        self._catalog = ToolCatalog(config=config, base_dir=base_dir, tool_specs_path=tool_specs_path)
        self._rpc = StdioJSONRPC()

    @staticmethod
    def _success(message_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": message_id, "result": result}

    @staticmethod
    def _error(message_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": message}}

    def _handle_initialize(self, message_id: Any) -> dict[str, Any]:
        return self._success(
            message_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        )

    def _handle_tools_list(self, message_id: Any) -> dict[str, Any]:
        return self._success(message_id, {"tools": self._catalog.list_tools()})

    def _handle_tools_call(self, message_id: Any, params: dict[str, Any] | None) -> dict[str, Any]:
        payload = params or {}
        tool_name = payload.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return self._error(message_id, -32602, "tools/call requires a non-empty string 'name'")
        tool_args = payload.get("arguments")
        try:
            result = self._catalog.call_tool(tool_name, tool_args if isinstance(tool_args, dict) else {})
            return self._success(
                message_id,
                {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "isError": False,
                },
            )
        except Exception as exc:
            return self._success(
                message_id,
                {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            )

    def run_forever(self) -> None:
        while True:
            request = self._rpc.read_message()
            if request is None:
                break
            if not isinstance(request, dict):
                continue

            method = request.get("method")
            message_id = request.get("id")
            params = request.get("params")

            if method == "notifications/initialized":
                continue

            if message_id is None:
                continue

            if method == "initialize":
                response = self._handle_initialize(message_id)
            elif method == "tools/list":
                response = self._handle_tools_list(message_id)
            elif method == "tools/call":
                response = self._handle_tools_call(message_id, params if isinstance(params, dict) else None)
            elif method == "ping":
                response = self._success(message_id, {})
            else:
                response = self._error(message_id, -32601, f"Method not found: {method}")

            self._rpc.write_message(response)


def run_mcp_server(
    *,
    config: dict[str, Any],
    base_dir: str | Path,
    tool_specs_path: str | Path | None = None,
) -> None:
    server = BenchmarkMCPServer(config=config, base_dir=base_dir, tool_specs_path=tool_specs_path)
    server.run_forever()


def main() -> int:
    from benchmark.config import load_config

    base_dir = Path(".").resolve()
    config = load_config(base_dir=base_dir)
    run_mcp_server(config=config, base_dir=base_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
