import httpx
import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class OllamaThinkingChat(BaseChatModel):
    model: str
    base_url: str
    temperature: float = 0.0
    think: bool = True
    request_timeout_seconds: float = 120.0
    num_ctx: int = 200000

    @property
    def _llm_type(self) -> str:
        return "ollama-thinking"

    @staticmethod
    def _flatten_content(content: Any, text_only: bool = False) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    block_type = str(block.get("type") or "").lower()
                    if text_only and block_type in {"thinking", "reasoning", "thought"}:
                        continue
                    for key in ("text", "content", "thinking"):
                        val = block.get(key)
                        if isinstance(val, str) and val:
                            parts.append(val)
                            break
            return "".join(parts)
        return str(content) if content else ""

    def _convert_messages(self, messages: list[BaseMessage]) -> list[dict]:
        result = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": self._flatten_content(msg.content)})
            elif isinstance(msg, AIMessage):
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": self._flatten_content(msg.content, text_only=True),
                }
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["args"],
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                result.append(entry)
            elif isinstance(msg, ToolMessage):
                result.append({
                    "role": "tool",
                    "content": self._flatten_content(msg.content),
                    "tool_call_id": msg.tool_call_id,
                })
            elif hasattr(msg, "type") and msg.type == "system":
                result.append({"role": "system", "content": self._flatten_content(msg.content)})
        return result

    def _build_tools_payload(self, tools: list) -> list[dict] | None:
        if not tools:
            return None
        out = []
        for t in tools:
            schema = t.args_schema.model_json_schema() if t.args_schema else {"type": "object", "properties": {}}
            out.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": schema,
                },
            })
        return out

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        has_tool_results = any(isinstance(m, ToolMessage) for m in messages)
        think_this_turn = self.think and not has_tool_results
        
        tools = kwargs.get("tools") or []
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._convert_messages(messages),
            "stream": False,
            "think": think_this_turn,
            "options": {"temperature": self.temperature, "num_ctx":self.num_ctx},
        }
        tools_payload = self._build_tools_payload(tools)
        if tools_payload:
            payload["tools"] = tools_payload

        resp = httpx.post(
            f"{self.base_url.rstrip('/')}/api/chat",
            json=payload,
            timeout=float(self.request_timeout_seconds),
        )
        if not resp.is_success:
            import sys
            print(f"\n[DEBUG 400] request payload:\n{json.dumps(payload, indent=2, ensure_ascii=False)}", file=sys.stderr)
            print(f"[DEBUG 400] response body: {resp.text}", file=sys.stderr)
            resp.raise_for_status()
        resp.raise_for_status()
        data = resp.json()
        msg = data["message"]

        thinking = msg.get("thinking", "")
        content = msg.get("content", "")

        content_blocks: list[dict[str, Any]] = []
        if thinking:
            content_blocks.append({"type": "thinking", "thinking": thinking})
        if content:
            content_blocks.append({"type": "text", "text": content})

        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            tool_calls.append({
                "name": fn.get("name", ""),
                "args": args,
                "id": tc.get("id") or f"call_{i}",
                "type": "tool_call",
            })

        ai_msg = AIMessage(
            content=content_blocks if content_blocks else content,
            tool_calls=tool_calls,
            response_metadata={
                "model": data.get("model"),
                "done": data.get("done"),
                "total_duration": data.get("total_duration"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
            },
            usage_metadata={
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
                "total_tokens": (data.get("prompt_eval_count", 0) + data.get("eval_count", 0)),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        msg = result.generations[0].message
        yield ChatGenerationChunk(message=AIMessageChunk(
            content=msg.content,
            tool_calls=msg.tool_calls,
            response_metadata=msg.response_metadata,
            usage_metadata=msg.usage_metadata,
        ))

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)
