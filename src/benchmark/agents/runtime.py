from __future__ import annotations

import json
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from pydantic import BaseModel, Field, create_model

from .thinkingOllamaChat import OllamaThinkingChat as ChatOllama
from benchmark.mcp.server import ToolCatalog
from benchmark.rag.collections import DOCUMENT_METADATA_KEYS
from benchmark.tools.registry import ToolDescriptor, load_and_validate_tool_specs

MAX_TOOL_RESULTS_DEFAULT = 10
OLLAMA_REQUEST_TIMEOUT_SECONDS = 120.0
SQL_TITLE_FALLBACK_LIMIT = 3
SQL_TITLE_LIKE_MIN_QUERY_LENGTH = 5
SQL_TITLE_LIKE_MIN_SINGLE_TOKEN_COVERAGE = 0.35
SQL_TITLE_LIKE_MIN_MULTI_TOKEN_COVERAGE = 0.20
KEEP_UNUSED_SOURCES = {"amz_bench_policy_docs"}
TOOL_MD_DEFAULT_PATH = Path("artifacts/generated/agent_tool_catalog.md")
AGENT_CONTEXT_MD_DEFAULT_PATH = Path("artifacts/generated/agent_context.md")
AGENT_CONTEXT_JSON_DEFAULT_PATH = Path("artifacts/generated/agent_context.json")

SINGLE_AGENT_PROMPT = (
    "You are a benchmark QA agent over SQL and Chroma tools. "
    "Ground answers in tool outputs only. "
    "Capabilities: identity (users/sellers/brands), product (product master, aliases, catalog), "
    "commerce (offers and structured reviews), retrieval (long reviews, product descriptions, policy docs). "
    "Resolve IDs before dependent lookups; if results are empty or truncated, refine and retry. "
    "Category-code values are exactly `electronics`, `home_kitchen`, and `office_products`; "
    "translate human-readable category names to these codes. "
    "Return only requested fields with a concise answer. "
    "IMPORTANT: Never write tool calls or function calls inside your reasoning. "
    "Always emit tool calls as structured function calls in your response, not as text or XML."
)
SUPERVISOR_PROMPT = (
    "You are a benchmark supervisor over capability experts. "
    "Delegate minimally, avoid redundant handoffs, merge tool evidence, and return a concise final answer. "
    "If required evidence is missing, state exactly which field is missing."
)
CLUSTER_PROMPTS = {
    "identity": (
        "You are the identity expert. Resolve users, sellers, and brands across IDs, names, "
        "regions, and related metadata."
    ),
    "product": (
        "You are the product expert. Resolve product_id/canonical_name/brand_id mappings, "
        "product aliases, and category-catalog attributes."
    ),
    "commerce": (
        "You are the commerce expert. Retrieve structured review and offer records from "
        "category-specific tables, including ratings, review IDs, prices, currency, and links."
    ),
    "rag": (
        "You are the retrieval expert. Use Chroma semantic/keyword/metadata retrieval over "
        "document collections. Note: `amz_bench_long_reviews` contains oversized review texts "
        "from all categories and complements category-specific SQL review tables."
    ),
    "misc": "You are a general datasource expert focused on exact evidence retrieval.",
}
@dataclass(frozen=True)
class SourceUsage:
    instance_count: int
    step_count: int


@dataclass(frozen=True)
class ActiveTool:
    descriptor: ToolDescriptor
    cluster: str
    usage: SourceUsage


@dataclass(frozen=True)
class InstanceContext:
    source_file: str
    row: dict[str, Any]


class ToolCallTracker:
    def __init__(self) -> None:
        self._calls: list[dict[str, Any]] = []
        self._index = 0

    def record(
        self,
        *,
        tool_name: str,
        source_name: str,
        backend: str,
        arguments: dict[str, Any],
        result: dict[str, Any] | None = None,
        error: str | None = None,
        started_at: str,
        finished_at: str,
    ) -> None:
        self._index += 1
        payload: dict[str, Any] = {
            "step_index": self._index,
            "tool_name": tool_name,
            "source_name": source_name,
            "backend": backend,
            "arguments": _json_safe(arguments),
            "started_at": started_at,
            "finished_at": finished_at,
        }
        if result is not None:
            payload["result"] = _json_safe(result)
        if error:
            payload["error"] = str(error)
        self._calls.append(payload)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return list(self._calls)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _slugify(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value).strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "value"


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
        except Exception:
            return str(value)
    return str(value)


def _message_type(value: Any) -> str:
    msg_type = getattr(value, "type", None)
    if isinstance(msg_type, str) and msg_type:
        return msg_type.lower()
    return value.__class__.__name__.lower()


def _is_ai_message_like(value: Any) -> bool:
    msg_type = _message_type(value)
    return msg_type == "ai" or "aimessage" in msg_type


def _content_fragments(content: Any) -> list[str]:
    out: list[str] = []
    if isinstance(content, str):
        if content:
            out.append(content)
        return out
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                if item:
                    out.append(item)
                continue
            if not isinstance(item, dict):
                continue
            for key in ("text", "content"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    out.append(value)
                    break
        return out
    if isinstance(content, dict):
        for key in ("text", "content"):
            value = content.get(key)
            if isinstance(value, str) and value:
                out.append(value)
                break
    return out

def _has_thinking_content(chunk: Any) -> bool:
    """Return True if chunk carries any reasoning/thinking content blocks."""
    content = getattr(chunk, "content", None)
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                t = str(item.get("type") or "").lower()
                if t in {"thinking", "reasoning", "thought"}:
                    return True
                if any(item.get(k) for k in ("thinking", "reasoning_content", "reasoning")):
                    return True
    additional_kwargs = getattr(chunk, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        return any(additional_kwargs.get(k) for k in
                   ("reasoning_content", "reasoning", "thinking", "thought"))
    return False

def _typed_content_fragments(content: Any) -> list[tuple[str, str]]:
    def _kind_from_type(type_value: Any) -> str:
        text = str(type_value or "").strip().lower()
        if text in {"reasoning", "thinking", "thought", "think"}:
            return "reasoning"
        return "text"

    out: list[tuple[str, str]] = []
    if isinstance(content, str):
        if content:
            out.append(("text", content))
        return out
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                if item:
                    out.append(("text", item))
                continue
            if not isinstance(item, dict):
                continue
            kind = _kind_from_type(item.get("type"))
            text_value: str | None = None
            for key in ("text", "content", "reasoning_content", "reasoning", "thinking", "thought"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    text_value = value
                    break
            if text_value:
                out.append((kind, text_value))
        return out
    if isinstance(content, dict):
        kind = _kind_from_type(content.get("type"))
        for key in ("text", "content", "reasoning_content", "reasoning", "thinking", "thought"):
            value = content.get(key)
            if isinstance(value, str) and value:
                out.append((kind, value))
                break
    return out


def _compact_tool_calls_text(tool_calls: Any) -> list[str]:
    if not isinstance(tool_calls, list):
        return []
    rendered: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or "").strip() or "unknown_tool"
        args = call.get("args")
        args_text = json.dumps(_json_safe(args), ensure_ascii=False, separators=(",", ":"))
        rendered.append(f"[tool_call] name={name} args={args_text}")
    return rendered


def _extract_ai_output_fragments(message_like: Any) -> list[tuple[str, str]]:
    fragments: list[tuple[str, str]] = []
    content = getattr(message_like, "content", None)
    for kind, text in _typed_content_fragments(content):
        if text:
            fragments.append((kind, text))

    additional_kwargs = getattr(message_like, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        for key in ("reasoning_content", "reasoning", "thinking", "thought"):
            value = additional_kwargs.get(key)
            for text in _content_fragments(value):
                if text:
                    fragments.append(("reasoning", text))

    tool_calls = getattr(message_like, "tool_calls", None)
    if not tool_calls:
        if isinstance(additional_kwargs, dict):
            tool_calls = additional_kwargs.get("tool_calls")
    for text in _compact_tool_calls_text(tool_calls):
        fragments.append(("tool_call", text))
    return fragments


def _coalesce_output_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for item in chunks:
        kind = str(item.get("kind") or "text")
        node = str(item.get("node") or "unknown")
        text = str(item.get("content") or "")
        if not text:
            continue
        if compact and compact[-1].get("kind") == kind and compact[-1].get("node") == node:
            compact[-1]["content"] = str(compact[-1].get("content") or "") + text
            continue
        compact.append({"index": len(compact) + 1, "kind": kind, "node": node, "content": text})
    return compact


def _iter_stream_parts(graph: Any, stream_input: dict[str, Any]):
    stream_modes = ["messages", "updates"]
    iterator: Any
    try:
        iterator = graph.stream(stream_input, stream_mode=stream_modes, version="v2")
    except TypeError:
        iterator = graph.stream(stream_input, stream_mode=stream_modes)

    for part in iterator:
        if isinstance(part, dict) and "type" in part and "data" in part:
            yield str(part.get("type") or ""), part.get("data")
            continue
        if isinstance(part, tuple) and len(part) == 2:
            mode, data = part
            yield str(mode), data


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def collect_datasource_usage(
    *, tasks_dir: Path, include_pilot: bool = False
) -> dict[str, SourceUsage]:
    files = sorted(tasks_dir.rglob("*_v3.jsonl"))
    if not files:
        files = sorted(tasks_dir.rglob("chain_instances*_questions.jsonl"))
    usage_steps: Counter[str] = Counter()
    usage_instances: Counter[str] = Counter()

    for path in files:
        if not include_pilot and "pilot" in path.stem.lower():
            continue
        rows = _read_jsonl(path)
        for row in rows:
            seen: set[str] = set()
            for step in row.get("logic_chain") or []:
                if not isinstance(step, dict):
                    continue
                table = step.get("table")
                if isinstance(table, str) and table:
                    usage_steps[table] += 1
                    seen.add(table)
            rag_context = row.get("rag_context")
            if isinstance(rag_context, dict):
                coll = rag_context.get("collection")
                if isinstance(coll, str) and coll:
                    seen.add(coll)
            for source in seen:
                usage_instances[source] += 1

    all_sources = set(usage_steps.keys()) | set(usage_instances.keys())
    return {
        source: SourceUsage(
            instance_count=int(usage_instances.get(source, 0)),
            step_count=int(usage_steps.get(source, 0)),
        )
        for source in sorted(all_sources)
    }


def _tool_cluster(descriptor: ToolDescriptor) -> str:
    source = descriptor.source_name
    if descriptor.backend == "chroma":
        return "rag"
    if source in {"users", "sellers", "brands"}:
        return "identity"
    if source in {"product_master", "product_aliases"} or source.startswith("catalog_"):
        return "product"
    if source.startswith("reviews_") or source.startswith("offers_"):
        return "commerce"
    return "misc"


def select_tool_descriptors_for_benchmark(
    *,
    descriptors: list[ToolDescriptor],
    usage_by_source: dict[str, SourceUsage],
    keep_unused_sources: set[str] | None = None,
) -> list[ActiveTool]:
    keep_unused = keep_unused_sources if keep_unused_sources is not None else KEEP_UNUSED_SOURCES
    active: list[ActiveTool] = []
    seen_sources: set[str] = set()

    for descriptor in descriptors:
        source = descriptor.source_name
        usage = usage_by_source.get(source, SourceUsage(instance_count=0, step_count=0))
        if usage.instance_count <= 0 and source not in keep_unused:
            continue
        if source in seen_sources:
            # One tool per datasource.
            continue
        seen_sources.add(source)
        active.append(
            ActiveTool(
                descriptor=descriptor,
                cluster=_tool_cluster(descriptor),
                usage=usage,
            )
        )

    active.sort(key=lambda item: (item.descriptor.backend, item.cluster, item.descriptor.source_name))
    return active


def _sql_input_fields(descriptor: ToolDescriptor) -> dict[str, dict[str, Any]]:
    props = descriptor.input_schema.get("properties") or {}
    # Keep pagination and low-level projection controls internal, but expose
    # ordering: benchmark questions explicitly ask for latest/highest/cheapest
    # rows and those answers are not recoverable from an arbitrary first page.
    reserved = {"contains", "columns", "limit", "offset"}
    out: dict[str, dict[str, Any]] = {}
    for key, schema in props.items():
        if key in reserved:
            continue
        if not isinstance(schema, dict):
            continue
        out[str(key)] = schema
    return out


def _chroma_input_fields(descriptor: ToolDescriptor) -> dict[str, dict[str, Any]]:
    props = descriptor.input_schema.get("properties") or {}
    out: dict[str, dict[str, Any]] = {}
    for key in ["query_text", "keyword", *DOCUMENT_METADATA_KEYS]:
        schema = props.get(key)
        if isinstance(schema, dict):
            out[str(key)] = schema
    return out


def _args_model_for_tool(active_tool: ActiveTool) -> type[BaseModel]:
    descriptor = active_tool.descriptor
    if descriptor.backend == "sql":
        fields = _sql_input_fields(descriptor)
    else:
        fields = _chroma_input_fields(descriptor)

    model_fields: dict[str, tuple[type[Any], Any]] = {}
    for name, schema in fields.items():
        desc = str(schema.get("description") or f"Filter for {name}.")
        if name == "order_by":
            desc += (
                ' Pass an array such as [{"column": "captured_at", "direction": "desc"}]; '
                "direction is `asc` or `desc`."
            )
            model_fields[name] = (list[dict[str, str]] | None, Field(default=None, description=desc))
        else:
            model_fields[name] = (Any, Field(default=None, description=desc))

    model_name = f"{''.join(part.capitalize() for part in _slugify(descriptor.tool_name).split('_'))}Input"
    return create_model(model_name, **model_fields)  # type: ignore[call-overload]


def _simplify_sql_result(result: dict[str, Any]) -> dict[str, Any]:
    rows = result.get("rows") or []
    total_rows = int(result.get("total_rows") or 0)
    return {
        "source": "sql",
        "datasource": result.get("table"),
        "matched_rows": total_rows,
        "returned_rows": len(rows),
        "truncated": total_rows > len(rows),
        "rows": rows,
    }


def _simplify_chroma_result(result: dict[str, Any]) -> dict[str, Any]:
    hits = result.get("hits") or []
    return {
        "source": "chroma",
        "datasource": result.get("collection"),
        "mode": result.get("mode"),
        "total_docs": int(result.get("total_docs") or 0),
        "returned_hits": len(hits),
        "truncated": len(hits) >= int(result.get("limit") or len(hits)),
        "hits": hits,
    }


def _normalized_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _title_fields_from_arguments(arguments: dict[str, Any]) -> dict[str, str]:
    title_filters: dict[str, str] = {}
    for key, value in arguments.items():
        if "title" not in str(key).lower():
            continue
        if not isinstance(value, str):
            continue
        cleaned = " ".join(value.split())
        if cleaned:
            title_filters[str(key)] = cleaned
    return title_filters


def _title_like_match_is_strong_enough(query: str, candidate: Any) -> bool:
    normalized_query = _normalized_text(query)
    normalized_candidate = _normalized_text(candidate)
    if not normalized_query or not normalized_candidate:
        return False
    if len(normalized_query) < SQL_TITLE_LIKE_MIN_QUERY_LENGTH:
        return False
    if normalized_query == normalized_candidate:
        return True
    if normalized_query not in normalized_candidate:
        return False

    coverage = len(normalized_query) / max(len(normalized_candidate), 1)
    token_count = len(re.findall(r"[a-z0-9]+", normalized_query))
    min_coverage = (
        SQL_TITLE_LIKE_MIN_MULTI_TOKEN_COVERAGE
        if token_count >= 2
        else SQL_TITLE_LIKE_MIN_SINGLE_TOKEN_COVERAGE
    )
    return coverage >= min_coverage


def _apply_title_quality_threshold(rows: list[Any], title_filters: dict[str, str]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        strong_match = True
        for field, query in title_filters.items():
            if not _title_like_match_is_strong_enough(query, row.get(field)):
                strong_match = False
                break
        if strong_match:
            filtered.append(row)
    return filtered


def _build_sql_title_fallback_args(
    *,
    base_arguments: dict[str, Any],
    title_filters: dict[str, str],
    max_results: int,
) -> dict[str, Any]:
    fallback_args = {k: v for k, v in base_arguments.items() if k not in title_filters}
    contains = dict(title_filters)
    existing_contains = base_arguments.get("contains")
    if isinstance(existing_contains, dict):
        contains.update({str(k): v for k, v in existing_contains.items()})
    fallback_args["contains"] = contains
    fallback_args["limit"] = min(int(max_results), SQL_TITLE_FALLBACK_LIMIT)
    fallback_args["offset"] = 0
    return fallback_args


def _build_sql_tool(
    *,
    active_tool: ActiveTool,
    catalog: ToolCatalog,
    tracker: ToolCallTracker,
    max_results: int,
) -> StructuredTool:
    descriptor = active_tool.descriptor
    args_schema = _args_model_for_tool(active_tool)

    def _fn(**kwargs: Any) -> dict[str, Any]:
        started = _now_utc_iso()
        arguments = {k: v for k, v in kwargs.items() if v is not None and str(v) != ""}
        tool_args = dict(arguments)
        tool_args["limit"] = int(max_results)
        tool_args["offset"] = 0
        try:
            raw = catalog.call_tool(descriptor.tool_name, tool_args)
            title_filters = _title_fields_from_arguments(arguments)
            exact_rows = raw.get("rows")
            exact_count = int(raw.get("total_rows") or 0)
            if (
                exact_count == 0
                and isinstance(exact_rows, list)
                and title_filters
            ):
                fallback_args = _build_sql_title_fallback_args(
                    base_arguments=tool_args,
                    title_filters=title_filters,
                    max_results=max_results,
                )
                fallback_raw = catalog.call_tool(descriptor.tool_name, fallback_args)
                fallback_rows = fallback_raw.get("rows") or []
                filtered_rows = _apply_title_quality_threshold(
                    fallback_rows if isinstance(fallback_rows, list) else [],
                    title_filters,
                )
                capped_rows = filtered_rows[: min(int(max_results), SQL_TITLE_FALLBACK_LIMIT)]
                fallback_raw = dict(fallback_raw)
                fallback_raw["rows"] = capped_rows
                fallback_raw["total_rows"] = len(capped_rows)
                raw = fallback_raw
            result = _simplify_sql_result(raw)
            tracker.record(
                tool_name=descriptor.tool_name,
                source_name=descriptor.source_name,
                backend=descriptor.backend,
                arguments=tool_args,
                result=result,
                started_at=started,
                finished_at=_now_utc_iso(),
            )
            return result
        except Exception as exc:
            tracker.record(
                tool_name=descriptor.tool_name,
                source_name=descriptor.source_name,
                backend=descriptor.backend,
                arguments=tool_args,
                error=str(exc),
                started_at=started,
                finished_at=_now_utc_iso(),
            )
            raise

    desc = (
        f"{descriptor.description} "
        "Provide exact column filters as arguments. Use `order_by` when the question asks for "
        "the latest, earliest, highest, lowest, cheapest, or most expensive matching row. "
        f"Returns all matching rows up to {max_results} rows."
    )
    return StructuredTool.from_function(
        name=descriptor.tool_name,
        description=desc,
        args_schema=args_schema,
        func=_fn,
    )


def _build_chroma_tool(
    *,
    active_tool: ActiveTool,
    catalog: ToolCatalog,
    tracker: ToolCallTracker,
    max_results: int,
) -> StructuredTool:
    descriptor = active_tool.descriptor
    args_schema = _args_model_for_tool(active_tool)

    def _fn(**kwargs: Any) -> dict[str, Any]:
        started = _now_utc_iso()
        arguments = {k: v for k, v in kwargs.items() if v is not None and str(v) != ""}
        tool_args = dict(arguments)
        tool_args["limit"] = int(max_results)
        tool_args["offset"] = 0
        try:
            raw = catalog.call_tool(descriptor.tool_name, tool_args)
            result = _simplify_chroma_result(raw)
            tracker.record(
                tool_name=descriptor.tool_name,
                source_name=descriptor.source_name,
                backend=descriptor.backend,
                arguments=tool_args,
                result=result,
                started_at=started,
                finished_at=_now_utc_iso(),
            )
            return result
        except Exception as exc:
            tracker.record(
                tool_name=descriptor.tool_name,
                source_name=descriptor.source_name,
                backend=descriptor.backend,
                arguments=tool_args,
                error=str(exc),
                started_at=started,
                finished_at=_now_utc_iso(),
            )
            raise

    desc = (
        f"{descriptor.description} "
        f"Use `query_text` for semantic search, optional metadata filters, and returns up to {max_results} hits."
    )
    return StructuredTool.from_function(
        name=descriptor.tool_name,
        description=desc,
        args_schema=args_schema,
        func=_fn,
    )


def build_runtime_tools(
    *,
    catalog: ToolCatalog,
    active_tools: list[ActiveTool],
    max_results: int,
    tracker: ToolCallTracker,
) -> tuple[list[StructuredTool], dict[str, list[StructuredTool]]]:
    available_runtime = {item["name"] for item in catalog.list_tools()}
    tools: list[StructuredTool] = []
    by_cluster: dict[str, list[StructuredTool]] = defaultdict(list)

    for active in active_tools:
        descriptor = active.descriptor
        if descriptor.tool_name not in available_runtime:
            continue
        if descriptor.backend == "sql":
            tool = _build_sql_tool(
                active_tool=active,
                catalog=catalog,
                tracker=tracker,
                max_results=max_results,
            )
        else:
            tool = _build_chroma_tool(
                active_tool=active,
                catalog=catalog,
                tracker=tracker,
                max_results=max_results,
            )
        tools.append(tool)
        by_cluster[active.cluster].append(tool)

    tools.sort(key=lambda item: item.name)
    for cluster in by_cluster:
        by_cluster[cluster].sort(key=lambda item: item.name)
    return tools, dict(by_cluster)


def build_single_agent_graph(*, model: ChatOllama, tools: list[StructuredTool]):
    return create_react_agent(
        model=model,
        tools=tools,
        prompt=SINGLE_AGENT_PROMPT,
        name="single_agent",
    )


def build_supervisor_agent_graph(
    *,
    model: ChatOllama,
    tools_by_cluster: dict[str, list[StructuredTool]],
):
    experts = []
    for cluster_name, tools in sorted(tools_by_cluster.items()):
        if not tools:
            continue
        prompt = (
            f"{CLUSTER_PROMPTS.get(cluster_name, CLUSTER_PROMPTS['misc'])} "
            "Use only your tools and return findings succinctly."
        )
        experts.append(
            create_react_agent(
                model=model,
                tools=tools,
                prompt=prompt,
                name=f"{cluster_name}_expert",
            )
        )

    if not experts:
        raise RuntimeError("No expert agents could be created because no tools are available.")

    supervisor_graph = create_supervisor(
        experts,
        model=model,
        prompt=SUPERVISOR_PROMPT,
        output_mode="full_history",
        supervisor_name="supervisor",
    )
    return supervisor_graph.compile(name="supervisor_agent")


def _serialize_message(message: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": getattr(message, "type", message.__class__.__name__.lower()),
        "content": _json_safe(getattr(message, "content", None)),
    }
    msg_id = getattr(message, "id", None)
    if msg_id is not None:
        payload["id"] = _json_safe(msg_id)
    name = getattr(message, "name", None)
    if name is not None:
        payload["name"] = _json_safe(name)
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        payload["tool_calls"] = _json_safe(tool_calls)
    additional_kwargs = getattr(message, "additional_kwargs", None)
    if additional_kwargs:
        payload["additional_kwargs"] = _json_safe(additional_kwargs)
    response_metadata = getattr(message, "response_metadata", None)
    if response_metadata:
        payload["response_metadata"] = _json_safe(response_metadata)
    usage_metadata = getattr(message, "usage_metadata", None)
    if usage_metadata:
        payload["usage_metadata"] = _json_safe(usage_metadata)
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        payload["tool_call_id"] = _json_safe(tool_call_id)
    return payload


def _serialize_stream_chunk(chunk: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python_type": chunk.__class__.__name__,
    }
    if isinstance(chunk, BaseMessage):
        payload["message"] = _serialize_message(chunk)
        return payload

    for attr_name in (
        "content",
        "id",
        "name",
        "tool_calls",
        "tool_call_chunks",
        "tool_call_id",
        "additional_kwargs",
        "response_metadata",
        "usage_metadata",
    ):
        try:
            value = getattr(chunk, attr_name, None)
        except Exception:
            value = None
        if value is not None and value != "":
            payload[attr_name] = _json_safe(value)
    return payload


def _aggregate_token_usage(messages: list[dict[str, Any]]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for item in messages:
        msg = item.get("message")
        if not isinstance(msg, dict):
            continue
        usage = msg.get("usage_metadata")
        if isinstance(usage, dict):
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    totals[key] += value
        response_meta = msg.get("response_metadata")
        if isinstance(response_meta, dict):
            # Ollama specific fallback fields
            for key in ("prompt_eval_count", "eval_count"):
                value = response_meta.get(key)
                if isinstance(value, int):
                    totals[key] += value
    return dict(totals)


def _extract_final_answer(messages: list[dict[str, Any]]) -> str:
    for item in reversed(messages):
        msg = item.get("message")
        if not isinstance(msg, dict):
            continue
        msg_type = str(msg.get("type") or "").lower()
        if msg_type != "ai" and "aimessage" not in msg_type:
            continue
        for fragment in _content_fragments(msg.get("content")):
            if fragment.strip():
                return fragment.strip()
    return ""


def load_instance_context(
    *,
    instance_id: str,
    tasks_dir: Path,
    source_file: str | None = None,
    include_pilot: bool = False,
) -> InstanceContext:
    if source_file:
        files = [Path(source_file)]
    else:
        files = sorted(tasks_dir.rglob("*_v3.jsonl"))
        if not files:
            files = sorted(tasks_dir.rglob("chain_instances*_questions.jsonl"))
        if not include_pilot:
            files = [path for path in files if "pilot" not in path.stem.lower()]

    for path in files:
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            if str(row.get("instance_id")) == str(instance_id):
                return InstanceContext(source_file=path.as_posix(), row=row)
    raise KeyError(f"instance_id not found: {instance_id}")


def _log_dir_for_run(*, log_root: Path, model_name: str, setting: str, date_str: str) -> Path:
    folder = f"{_slugify(model_name)}__{_slugify(setting)}__{date_str}"
    output = log_root / folder
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_agent_tool_catalog_markdown(
    *,
    path: Path,
    active_tools: list[ActiveTool],
    max_results: int,
) -> Path:
    lines: list[str] = []
    lines.append("# Agent Tool Catalog")
    lines.append("")
    lines.append(
        "One tool per datasource. Inputs are simplified to direct filters. "
        f"No `limit`/`offset` arguments are exposed; each tool returns up to {max_results} matches."
    )
    lines.append("")
    lines.append(f"Generated: {_now_utc_iso()}")
    lines.append("")

    for active in sorted(active_tools, key=lambda item: (item.cluster, item.descriptor.backend, item.descriptor.source_name)):
        descriptor = active.descriptor
        if descriptor.backend == "sql":
            input_fields = sorted(_sql_input_fields(descriptor).keys())
            output_fields = ["matched_rows", "returned_rows", "truncated", "rows"]
        else:
            input_fields = sorted(_chroma_input_fields(descriptor).keys())
            output_fields = ["mode", "total_docs", "returned_hits", "truncated", "hits"]
        lines.append(f"## `{descriptor.tool_name}`")
        lines.append(f"- Cluster: `{active.cluster}`")
        lines.append(f"- Backend: `{descriptor.backend}`")
        lines.append(f"- Datasource: `{descriptor.source_name}`")
        lines.append(f"- QA usage: instances=`{active.usage.instance_count}`, steps=`{active.usage.step_count}`")
        lines.append(f"- Description: {descriptor.description}")
        lines.append(
            f"- Input values: {', '.join(f'`{name}`' for name in input_fields) if input_fields else '(none)'}"
        )
        lines.append(f"- Output values: {', '.join(f'`{name}`' for name in output_fields)}")
        lines.append("- Notes: Exact filters are preferred. If matches exceed cap, results are truncated.")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _context_tool_payload(active: ActiveTool, *, max_results: int) -> dict[str, Any]:
    descriptor = active.descriptor
    if descriptor.backend == "sql":
        input_schemas = _sql_input_fields(descriptor)
        output_values = ["source", "datasource", "matched_rows", "returned_rows", "truncated", "rows"]
        invocation = (
            "Provide direct SQL column filters as keyword arguments. "
            f"Returns all matching rows capped at {max_results}."
        )
    else:
        input_schemas = _chroma_input_fields(descriptor)
        output_values = ["source", "datasource", "mode", "total_docs", "returned_hits", "truncated", "hits"]
        invocation = (
            "Use `query_text` for semantic retrieval and optional metadata filters. "
            f"Returns up to {max_results} hits."
        )

    inputs = [
        {
            "name": name,
            "description": str(schema.get("description") or ""),
            "type": _json_safe(schema.get("type")),
        }
        for name, schema in sorted(input_schemas.items())
    ]
    return {
        "tool_name": descriptor.tool_name,
        "cluster": active.cluster,
        "backend": descriptor.backend,
        "datasource": descriptor.source_name,
        "description": descriptor.description,
        "qa_usage": {
            "instance_count": int(active.usage.instance_count),
            "step_count": int(active.usage.step_count),
        },
        "inputs": inputs,
        "outputs": [{"name": name} for name in output_values],
        "invocation_guidance": invocation,
    }


def build_agent_context_snapshot(
    *,
    active_tools: list[ActiveTool],
    max_results: int,
) -> dict[str, Any]:
    tool_payloads = sorted(
        [_context_tool_payload(item, max_results=max_results) for item in active_tools],
        key=lambda item: (str(item.get("cluster")), str(item.get("backend")), str(item.get("datasource"))),
    )
    tools_by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in tool_payloads:
        tools_by_cluster[str(item.get("cluster"))].append(item)

    return {
        "generated_at": _now_utc_iso(),
        "max_results_per_tool_call": int(max_results),
        "general_guidelines": [
            f"Ground every claim in tool outputs; each call returns up to {max_results} rows/hits.",
            "Use the most specific datasource tool and resolve identifiers before dependent lookups.",
            "For SQL prefer exact filters (and optional text contains); for Chroma use semantic query with metadata filters.",
            "If evidence is insufficient or truncated, refine retrieval and report missing fields explicitly.",
        ],
        "single_agent": {
            "name": "single_agent",
            "system_prompt": SINGLE_AGENT_PROMPT,
            "tool_count": len(tool_payloads),
            "tool_names": [str(item["tool_name"]) for item in tool_payloads],
            "tools": tool_payloads,
        },
        "supervisor": {
            "name": "supervisor_agent",
            "system_prompt": SUPERVISOR_PROMPT,
            "expert_agents": [
                {
                    "name": f"{cluster}_expert",
                    "cluster": cluster,
                    "system_prompt": (
                        f"{CLUSTER_PROMPTS.get(cluster, CLUSTER_PROMPTS['misc'])} "
                        "Use only your tools and return findings succinctly."
                    ),
                    "tool_count": len(cluster_tools),
                    "tool_names": [str(item["tool_name"]) for item in cluster_tools],
                }
                for cluster, cluster_tools in sorted(tools_by_cluster.items())
            ],
        },
    }


def write_agent_context_markdown(*, path: Path, snapshot: dict[str, Any]) -> Path:
    lines: list[str] = []
    lines.append("# Agent Runtime Context")
    lines.append("")
    lines.append(f"Generated: {snapshot.get('generated_at')}")
    lines.append(f"Max results per tool call: `{snapshot.get('max_results_per_tool_call')}`")
    lines.append("")
    lines.append("## General Guidelines")
    guidelines = snapshot.get("general_guidelines") or []
    for item in guidelines:
        lines.append(f"- {item}")
    lines.append("")

    single = snapshot.get("single_agent") or {}
    lines.append("## Single Agent")
    lines.append(f"- Name: `{single.get('name')}`")
    lines.append(f"- System prompt: {single.get('system_prompt')}")
    lines.append(f"- Tool count: `{single.get('tool_count')}`")
    lines.append("")

    supervisor = snapshot.get("supervisor") or {}
    lines.append("## Supervisor Agent")
    lines.append(f"- Name: `{supervisor.get('name')}`")
    lines.append(f"- System prompt: {supervisor.get('system_prompt')}")
    experts = supervisor.get("expert_agents") or []
    lines.append(f"- Expert agent count: `{len(experts)}`")
    lines.append("")
    lines.append("### Expert Prompts")
    for expert in experts:
        lines.append(
            f"- `{expert.get('name')}` (`{expert.get('cluster')}`): {expert.get('system_prompt')}"
        )
    lines.append("")

    lines.append("## Tools")
    for tool in (single.get("tools") or []):
        lines.append(f"### `{tool.get('tool_name')}`")
        lines.append(f"- Cluster: `{tool.get('cluster')}`")
        lines.append(f"- Backend: `{tool.get('backend')}`")
        lines.append(f"- Datasource: `{tool.get('datasource')}`")
        lines.append(f"- Description: {tool.get('description')}")
        usage = tool.get("qa_usage") or {}
        lines.append(
            f"- QA usage: instances=`{usage.get('instance_count', 0)}`, steps=`{usage.get('step_count', 0)}`"
        )
        inputs = tool.get("inputs") or []
        if inputs:
            rendered_inputs = ", ".join(f"`{item.get('name')}`" for item in inputs)
        else:
            rendered_inputs = "(none)"
        lines.append(f"- Input values: {rendered_inputs}")
        outputs = tool.get("outputs") or []
        rendered_outputs = ", ".join(f"`{item.get('name')}`" for item in outputs) if outputs else "(none)"
        lines.append(f"- Output values: {rendered_outputs}")
        lines.append(f"- Invocation guidance: {tool.get('invocation_guidance')}")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_agent_context_json(*, path: Path, snapshot: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_agent_benchmark(
    *,
    config: dict[str, Any],
    base_dir: Path,
    setting: str,
    model_name: str,
    model_base_url: str,
    question: str,
    max_results: int = MAX_TOOL_RESULTS_DEFAULT,
    tool_specs_path: str | Path | None = None,
    tasks_dir: Path | None = None,
    include_pilot_usage: bool = False,
    expected_instance: InstanceContext | None = None,
    log_root: Path = Path("logs"),
    tool_md_out: Path | None = None,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], Path]:
    if not question.strip():
        raise ValueError("question must be non-empty")
    if setting not in {"single", "supervisor"}:
        raise ValueError("setting must be one of: single, supervisor")

    resolved_tasks_dir = (tasks_dir or (base_dir / "data" / "tasks")).resolve()
    descriptors = load_and_validate_tool_specs(tool_specs_path=tool_specs_path)
    usage_by_source = collect_datasource_usage(tasks_dir=resolved_tasks_dir, include_pilot=include_pilot_usage)
    active_tools = select_tool_descriptors_for_benchmark(
        descriptors=descriptors,
        usage_by_source=usage_by_source,
        keep_unused_sources=KEEP_UNUSED_SOURCES,
    )
    catalog = ToolCatalog(config=config, base_dir=base_dir, tool_specs_path=tool_specs_path)
    tracker = ToolCallTracker()
    tools, tools_by_cluster = build_runtime_tools(
        catalog=catalog,
        active_tools=active_tools,
        max_results=max_results,
        tracker=tracker,
    )
    if not tools:
        raise RuntimeError("No active tools available after filtering.")

    if tool_md_out is not None:
        write_agent_tool_catalog_markdown(path=tool_md_out, active_tools=active_tools, max_results=max_results)

    model = ChatOllama(
        model=model_name,
        base_url=model_base_url,
        temperature=float(temperature),
        think=True,
        request_timeout_seconds=float(OLLAMA_REQUEST_TIMEOUT_SECONDS),
    )
    if setting == "single":
        graph = build_single_agent_graph(model=model, tools=tools)
    else:
        graph = build_supervisor_agent_graph(model=model, tools_by_cluster=tools_by_cluster)

    started_at = _now_utc_iso()
    raw_output_chunks: list[dict[str, Any]] = []
    stream_events: list[dict[str, Any]] = []
    all_messages: list[dict[str, Any]] = []
    ai_messages: list[dict[str, Any]] = []
    model_stream_text_chunks: list[dict[str, str]] = []
    token_index = 0

    stream_input = {"messages": [HumanMessage(content=question)]}
    for mode, payload in _iter_stream_parts(graph, stream_input):
        event: dict[str, Any] = {"mode": mode}

        if mode == "messages" and isinstance(payload, tuple) and len(payload) == 2:
            chunk, metadata = payload
            event["chunk"] = _serialize_stream_chunk(chunk)
            event["metadata"] = _json_safe(metadata)
            stream_events.append(event)

            has_thinking = _has_thinking_content(chunk)
            if not _is_ai_message_like(chunk) and not has_thinking:
                continue

            node_name = str(_json_safe(metadata.get("langgraph_node") if isinstance(metadata, dict) else "unknown"))
            for kind, text in _extract_ai_output_fragments(chunk):
                if not text:
                    continue
                token_index += 1
                raw_output_chunks.append(
                    {
                        "index": token_index,
                        "kind": kind,
                        "content": text,
                        "node": node_name,
                    }
                )
                if kind in {"text", "reasoning"}:
                    model_stream_text_chunks.append({"node": node_name, "content": text})

        elif mode == "updates":
            event["payload"] = _json_safe(payload)
            stream_events.append(event)

            if isinstance(payload, dict):
                for node_name, node_payload in payload.items():
                    if not isinstance(node_payload, dict):
                        continue
                    messages = node_payload.get("messages")
                    if not isinstance(messages, list):
                        continue
                    for message in messages:
                        if not isinstance(message, BaseMessage):
                            continue
                        serialized = {
                            "node": str(node_name),
                            "message": _serialize_message(message),
                        }
                        all_messages.append(serialized)
                        if _is_ai_message_like(message):
                            ai_messages.append(serialized)

    finished_at = _now_utc_iso()
    if not raw_output_chunks:
        for item in ai_messages:
            msg = item.get("message")
            if not isinstance(msg, dict):
                continue
            for kind, fragment in _typed_content_fragments(msg.get("content")):
                fragment = fragment.strip()
                if not fragment:
                    continue
                token_index += 1
                raw_output_chunks.append(
                    {
                        "index": token_index,
                        "kind": kind,
                        "content": fragment,
                        "node": item.get("node"),
                    }
                )
                if kind in {"text", "reasoning"}:
                    model_stream_text_chunks.append(
                        {
                            "node": str(item.get("node") or "unknown"),
                            "content": fragment,
                        }
                    )

    model_output_chunks = _coalesce_output_chunks(raw_output_chunks)

    model_stream_text_by_node: dict[str, str] = {}
    for item in model_stream_text_chunks:
        node_name = str(item.get("node") or "unknown")
        text = str(item.get("content") or "")
        if not text:
            continue
        model_stream_text_by_node[node_name] = model_stream_text_by_node.get(node_name, "") + text
    model_stream_text = "".join(item["content"] for item in model_stream_text_chunks if item.get("content"))
    model_reasoning_text = "".join(
        item.get("content", "") for item in model_output_chunks if item.get("kind") == "reasoning"
    )
    model_answer_text = "".join(item.get("content", "") for item in model_output_chunks if item.get("kind") == "text")

    final_answer = _extract_final_answer(ai_messages)
    if not final_answer:
        final_answer = model_answer_text.strip()
    reasoning_chunks = [item.get("content", "") for item in model_output_chunks if item.get("kind") == "reasoning"]
    token_usage = _aggregate_token_usage(ai_messages)

    expected: dict[str, Any] | None = None
    if expected_instance is not None:
        row = expected_instance.row
        expected_tools = list(row.get("tables_used") or [])
        rag_context = row.get("rag_context")
        if isinstance(rag_context, dict):
            collection = rag_context.get("collection")
            if isinstance(collection, str) and collection and collection not in expected_tools:
                expected_tools.append(collection)
        expected = {
            "source_file": expected_instance.source_file,
            "instance_id": row.get("instance_id"),
            "template_id": row.get("template_id"),
            "group": row.get("group"),
            "hop_count": row.get("hop_count"),
            "category_code": row.get("category_code"),
            "expected_answer": _json_safe(row.get("final_answer")),
            "expected_tools": _json_safe(expected_tools),
            "expected_logic_chain": _json_safe(row.get("logic_chain")),
        }

    date_str = datetime.now().date().isoformat()
    run_dir = _log_dir_for_run(
        log_root=base_dir / log_root,
        model_name=model_name,
        setting=setting,
        date_str=date_str,
    )
    run_id = str(uuid.uuid4())
    instance_slug = _slugify(str(expected.get("instance_id"))) if expected else "manual"
    filename = f"run_{datetime.now().strftime('%H%M%S')}_{instance_slug}_{run_id[:8]}.json"
    log_path = run_dir / filename

    payload = {
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "setting": setting,
        "model": {
            "name": model_name,
            "base_url": model_base_url,
            "temperature": float(temperature),
        },
        "question": question,
        "final_answer": final_answer,
        "reasoning_chunks": reasoning_chunks,
        "model_output_chunks": model_output_chunks,
        "tool_call_chain": tracker.calls,
        "token_usage": token_usage,
        "tool_settings": {
            "max_results_per_tool_call": int(max_results),
            "active_tool_count": len(tools),
            "active_tool_names": [item.descriptor.tool_name for item in active_tools],
        },
        "expected": expected,
    }

    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, log_path
