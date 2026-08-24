from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError

DEFAULT_JUDGE_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_TEMPERATURE = 0.8


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = _strip_code_fences(text)
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    first = stripped.find("{")
    last = stripped.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None
    candidate = stripped[first : last + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict):
        return parsed
    return None


def _sanitize_yes_no(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"yes", "true", "pass", "correct"}:
        return "yes"
    if text in {"no", "false", "fail", "incorrect"}:
        return "no"
    return "unknown"


def _sanitize_float_01(value: Any) -> float:
    try:
        f = float(value)
    except Exception:
        return 0.0
    if f < 0.0:
        return 0.0
    if f > 1.0:
        return 1.0
    return f


def _ensure_list_of_str(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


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


def _expected_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    expected = payload.get("expected")
    if not isinstance(expected, dict):
        expected = {}
    return {
        "instance_id": expected.get("instance_id"),
        "template_id": expected.get("template_id"),
        "expected_answer": expected.get("expected_answer"),
        "expected_logic_chain": expected.get("expected_logic_chain"),
        "expected_tools": expected.get("expected_tools"),
    }


def build_judge_prompt(run_payload: Mapping[str, Any]) -> str:
    question = str(run_payload.get("question") or "").strip()
    final_answer = str(run_payload.get("final_answer") or "").strip()
    reasoning_chunks = run_payload.get("reasoning_chunks")
    tool_chain = run_payload.get("tool_call_chain")
    expected = _expected_from_payload(run_payload)

    compact_tool_chain: list[dict[str, Any]] = []
    if isinstance(tool_chain, list):
        for item in tool_chain:
            if not isinstance(item, dict):
                continue
            compact_tool_chain.append(
                {
                    "step_index": item.get("step_index"),
                    "tool_name": item.get("tool_name"),
                    "source_name": item.get("source_name"),
                    "arguments": item.get("arguments"),
                    "error": item.get("error"),
                }
            )

    payload = {
        "question": question,
        "agent_final_answer": final_answer,
        "agent_reasoning_chunks": reasoning_chunks if isinstance(reasoning_chunks, list) else [],
        "agent_tool_call_chain": compact_tool_chain,
        "expected_logic_chain": expected.get("expected_logic_chain"),
        "expected_final_answer": expected.get("expected_answer"),
        "expected_tools": expected.get("expected_tools"),
    }

    return (
        "You are a strict benchmark judge.\n"
        "Decide whether the agent successfully answered ALL requested information in the question.\n"
        "Use expected final answer and expected logic chain as ground truth.\n"
        "Assess factual correctness and completeness only.\n"
        "Ignore writing style.\n\n"
        "Return exactly one JSON object with keys:\n"
        "- verdict: \"pass\" or \"fail\"\n"
        "- answered_all_requested_info: \"yes\" or \"no\"\n"
        "- final_answer_correct: \"yes\" or \"no\"\n"
        "- logic_chain_alignment: \"full\" | \"partial\" | \"none\"\n"
        "- missing_information: list of strings\n"
        "- incorrect_information: list of strings\n"
        "- rationale: short string\n"
        "- confidence: float between 0 and 1\n\n"
        f"Run:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def parse_judge_output(output_text: str) -> dict[str, Any]:
    parsed = _extract_json_object(output_text)
    if parsed is None:
        raise ValueError("Judge output was not valid JSON.")

    verdict_raw = str(parsed.get("verdict") or "").strip().lower()
    if verdict_raw not in {"pass", "fail"}:
        verdict_raw = "fail"

    chain_raw = str(parsed.get("logic_chain_alignment") or "").strip().lower()
    if chain_raw not in {"full", "partial", "none"}:
        chain_raw = "none"

    result = {
        "verdict": verdict_raw,
        "answered_all_requested_info": _sanitize_yes_no(parsed.get("answered_all_requested_info")),
        "final_answer_correct": _sanitize_yes_no(parsed.get("final_answer_correct")),
        "logic_chain_alignment": chain_raw,
        "missing_information": _ensure_list_of_str(parsed.get("missing_information")),
        "incorrect_information": _ensure_list_of_str(parsed.get("incorrect_information")),
        "rationale": str(parsed.get("rationale") or "").strip(),
        "confidence": _sanitize_float_01(parsed.get("confidence")),
    }
    if not result["rationale"]:
        result["rationale"] = "No rationale provided."
    return result


@dataclass
class OllamaRunJudge:
    model: str = DEFAULT_JUDGE_MODEL
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    temperature: float = DEFAULT_TEMPERATURE

    def _request_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}{path}"
        request = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=int(self.timeout_seconds)) as response:
                body = response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed ({exc.code}) at {url}: {details}") from exc
        except URLError as exc:
            raise RuntimeError(f"Unable to reach Ollama at {url}: {exc.reason}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Ollama returned invalid JSON at {url}: {body[:300]}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Ollama response at {url} was not a JSON object.")
        return parsed

    def judge(self, run_payload: Mapping[str, Any]) -> dict[str, Any]:
        prompt = build_judge_prompt(run_payload)
        response = self._request_json(
            "/api/generate",
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": float(self.temperature)},
            },
        )
        text = str(response.get("response") or "").strip()
        if not text:
            raise RuntimeError("Judge model returned empty response.")
        return parse_judge_output(text)


def evaluate_run_payload(
    *,
    run_payload: Mapping[str, Any],
    judge: OllamaRunJudge,
    run_path: str | None = None,
) -> dict[str, Any]:
    started = _utc_now_iso()
    result = judge.judge(run_payload)
    ended = _utc_now_iso()

    output: dict[str, Any] = {
        "judged_at": ended,
        "started_at": started,
        "finished_at": ended,
        "judge_model": judge.model,
        "judge_base_url": judge.base_url,
        "judge_temperature": float(judge.temperature),
        "run_id": run_payload.get("run_id"),
        "setting": run_payload.get("setting"),
        "question": run_payload.get("question"),
        "agent_final_answer": run_payload.get("final_answer"),
        "expected": _expected_from_payload(run_payload),
        "result": result,
    }
    if run_path:
        output["run_log_path"] = str(run_path)
    return output


def evaluate_run_file(
    *,
    run_log_path: Path,
    judge: OllamaRunJudge,
) -> dict[str, Any]:
    payload = json.loads(run_log_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Run log is not a JSON object: {run_log_path}")
    return evaluate_run_payload(run_payload=payload, judge=judge, run_path=str(run_log_path))


def evaluate_run_files(
    *,
    run_log_paths: Sequence[Path],
    judge: OllamaRunJudge,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    errored = 0

    for path in run_log_paths:
        try:
            judged = evaluate_run_file(run_log_path=path, judge=judge)
            verdict = str((judged.get("result") or {}).get("verdict") or "").lower()
            if verdict == "pass":
                passed += 1
            else:
                failed += 1
            results.append(judged)
        except Exception as exc:
            errored += 1
            results.append(
                {
                    "judged_at": _utc_now_iso(),
                    "run_log_path": str(path),
                    "error": str(exc),
                }
            )

    return {
        "generated_at": _utc_now_iso(),
        "judge_model": judge.model,
        "judge_base_url": judge.base_url,
        "judge_temperature": float(judge.temperature),
        "total_runs": len(run_log_paths),
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "results": results,
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def discover_run_logs(log_root: Path, pattern: str = "run_*.json") -> list[Path]:
    return sorted(path for path in log_root.rglob(pattern) if path.is_file())
