from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_QUESTION_MODEL = "qwen3:8b"
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_TEMPERATURE = 0.2
DEFAULT_VARIANT_TEMPERATURE = 0.8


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


def _sanitize_question_text(raw: str) -> str:
    text = str(raw)
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.strip()
    text = _strip_code_fences(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" \"'")
    if not text:
        raise ValueError("Question text is empty after sanitization.")
    if not text.endswith("?"):
        text = text.rstrip(".") + "?"
    return text


def _parse_question_like_output(output_text: str, preferred_keys: tuple[str, ...]) -> str:
    parsed = _extract_json_object(output_text)
    if parsed:
        for key in preferred_keys:
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return _sanitize_question_text(value)

    lines = [line.strip() for line in output_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Model output contained no parseable text.")
    for line in lines:
        try:
            return _sanitize_question_text(line)
        except ValueError:
            continue
    return _sanitize_question_text(output_text)


def parse_question_from_output(output_text: str) -> str:
    return _parse_question_like_output(output_text, ("question", "query", "text"))


def parse_question_variant_from_output(output_text: str) -> str:
    return _parse_question_like_output(
        output_text,
        ("question_variant", "conversational_question", "question", "query", "text"),
    )


def build_question_prompt(instance: dict[str, Any]) -> str:
    start_inputs = instance.get("start_inputs", {})
    if not isinstance(start_inputs, dict):
        start_inputs = {}
    final_answer = instance.get("final_answer", {})
    answer_fields = sorted(list(final_answer.keys())) if isinstance(final_answer, dict) else []
    chain = instance.get("logic_chain", [])
    actions = [step.get("action", "") for step in chain if isinstance(step, dict)]

    payload = {
        "template_id": instance.get("template_id"),
        "title": instance.get("title"),
        "group": instance.get("group"),
        "hop_count": instance.get("hop_count"),
        "category_code": instance.get("category_code"),
        "start_inputs": start_inputs,
        "desired_answer_fields": answer_fields,
        "logic_chain_actions": actions,
    }

    return (
        "You create benchmark questions for tool-using agents.\n"
        "Return exactly one JSON object with key 'question'.\n"
        "Rules:\n"
        "1) Ask for the desired answer fields using only the provided start inputs.\n"
        "2) Mention start-input values naturally in the question.\n"
        "3) Do not reveal answer values.\n"
        "4) Do not mention SQL, tables, tools, chain steps, or internal IDs unless already in start inputs.\n"
        "5) The question should contain the same information as the starting values, exact matches, unless the input is a long text snippet, where a good summary is enough."
        "6) Output JSON only: {\"question\":\"...\"}\n\n"
        f"Instance:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def build_chroma_question_prompt(instance: dict[str, Any]) -> str:
    start_inputs = instance.get("start_inputs", {})
    if not isinstance(start_inputs, dict):
        start_inputs = {}
    final_answer = instance.get("final_answer", {})
    answer_fields = sorted(list(final_answer.keys())) if isinstance(final_answer, dict) else []
    chain = instance.get("logic_chain", [])
    actions = [step.get("action", "") for step in chain if isinstance(step, dict)]
    rag_context = instance.get("rag_context", {})
    if not isinstance(rag_context, dict):
        rag_context = {}

    payload = {
        "template_id": instance.get("template_id"),
        "title": instance.get("title"),
        "group": instance.get("group"),
        "hop_count": instance.get("hop_count"),
        "category_code": instance.get("category_code"),
        "start_inputs": start_inputs,
        "desired_answer_fields": answer_fields,
        "logic_chain_actions": actions,
        "rag_context": {
            "collection": rag_context.get("collection"),
            "doc_type": rag_context.get("doc_type"),
        },
    }

    clue_text = ""
    for key in ("review_quote", "description_quote", "policy_quote"):
        raw = start_inputs.get(key)
        if isinstance(raw, str) and raw.strip():
            clue_text = raw.strip()
            break

    return (
        "You create benchmark questions for retrieval + tool-use agents.\n"
        "Return exactly one JSON object with key 'question'.\n"
        "Rules:\n"
        "1) Make the question specific enough to retrieve the right Chroma chunk.\n"
        "2) Use only provided start_inputs; do not invent new facts.\n"
        "3) If a *_quote input exists, include a distinctive phrase from it in the question.\n"
        "4) Ask for the desired answer fields only; do not reveal answer values.\n"
        "5) Do not mention SQL, tables, tools, chain steps, or internal IDs unless already in start inputs.\n"
        "6) Style it like a user recalling a specific source chunk (review or product description).\n"
        "7) Keep one clear ask in a single question.\n"
        "8) The question should contain the same information as the starting values, exact matches, unless the input is a long text snippet, where a good summary is enough."
        "9) Output JSON only: {\"question\":\"...\"}\n\n"
        f"Retrieval clue to preserve:\n{json.dumps({'review_quote': clue_text}, ensure_ascii=False)}\n\n"
        f"Instance:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def build_conversational_variant_prompt(
    instance: dict[str, Any],
    *,
    source_field: str = "question",
    target_field: str = "question_variant",
) -> str:
    start_inputs = instance.get("start_inputs", {})
    if not isinstance(start_inputs, dict):
        start_inputs = {}
    final_answer = instance.get("final_answer", {})
    answer_fields = sorted(list(final_answer.keys())) if isinstance(final_answer, dict) else []
    chain = instance.get("logic_chain", [])
    actions = [step.get("action", "") for step in chain if isinstance(step, dict)]

    source_question = instance.get(source_field)
    if not isinstance(source_question, str):
        source_question = ""

    payload = {
        "template_id": instance.get("template_id"),
        "title": instance.get("title"),
        "group": instance.get("group"),
        "hop_count": instance.get("hop_count"),
        "category_code": instance.get("category_code"),
        "start_inputs": start_inputs,
        "desired_answer_fields": answer_fields,
        "logic_chain_actions": actions,
        "source_question": source_question,
    }

    return (
        "You rewrite benchmark questions into natural conversational variants for tool-using agents.\n"
        f"Return exactly one JSON object with key '{target_field}'.\n"
        "Rules:\n"
        "1) Preserve the same task intent and expected answer fields as the source question.\n"
        "2) Keep all required start-input values present in the wording.\n"
        "3) Make it sound like a real user message in a conversation.\n"
        "4) You may add light conversational noise/context, but keep one clear answerable ask.\n"
        "5) Do not reveal answer values.\n"
        "6) Do not mention SQL, tables, tools, chain steps, or internal IDs unless already in start inputs.\n"
        "7) The question should contain the same information as the starting values, exact matches, unless the input is a long text snippet, where a good summary is enough."
        f"8) Output JSON only: {{\"{target_field}\":\"...\"}}\n\n"
        f"Instance:\n{json.dumps(payload, ensure_ascii=False)}"
    )


@dataclass
class OllamaQuestionGenerator:
    model: str = DEFAULT_QUESTION_MODEL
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

    def _generate_from_prompt(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": float(self.temperature),
            },
        }
        response = self._request_json("/api/generate", payload)
        text_out = str(response.get("response") or "").strip()
        if not text_out:
            raise RuntimeError("Ollama returned an empty response.")
        return text_out

    def generate_question(self, instance: dict[str, Any]) -> str:
        prompt = build_question_prompt(instance)
        return parse_question_from_output(self._generate_from_prompt(prompt))

    def generate_chroma_question(self, instance: dict[str, Any]) -> str:
        prompt = build_chroma_question_prompt(instance)
        return parse_question_from_output(self._generate_from_prompt(prompt))

    def generate_conversational_variant(
        self,
        instance: dict[str, Any],
        *,
        source_field: str = "question",
        target_field: str = "question_variant",
    ) -> str:
        prompt = build_conversational_variant_prompt(
            instance,
            source_field=source_field,
            target_field=target_field,
        )
        return parse_question_variant_from_output(self._generate_from_prompt(prompt))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_questions_for_instances(
    *,
    instances: list[dict[str, Any]],
    generator: OllamaQuestionGenerator,
    overwrite: bool = False,
    max_instances: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    generated = 0
    skipped = 0
    failed = 0

    limit = len(instances) if max_instances is None else max(0, min(len(instances), int(max_instances)))
    for index, row in enumerate(instances):
        if index >= limit:
            output_rows.append(row)
            continue

        next_row = dict(row)
        if not overwrite and isinstance(next_row.get("question"), str) and next_row["question"].strip():
            skipped += 1
            output_rows.append(next_row)
            continue

        try:
            question = generator.generate_question(next_row)
            next_row["question"] = question
            generated += 1
        except Exception as exc:
            failed += 1
            next_row["question_generation_error"] = str(exc)
        output_rows.append(next_row)

    summary = {
        "generated_at": _utc_now_iso(),
        "model": generator.model,
        "base_url": generator.base_url,
        "temperature": generator.temperature,
        "instances_seen": len(instances),
        "instances_processed": limit,
        "generated": generated,
        "skipped_existing": skipped,
        "failed": failed,
    }
    return output_rows, summary


def _extract_chroma_target(instance: Mapping[str, Any]) -> tuple[str | None, str | None]:
    rag_context = instance.get("rag_context")
    if isinstance(rag_context, dict):
        collection = rag_context.get("collection")
        doc_id = rag_context.get("doc_id")
        if isinstance(collection, str) and collection.strip() and isinstance(doc_id, str) and doc_id.strip():
            return collection.strip(), doc_id.strip()

    chain = instance.get("logic_chain")
    if isinstance(chain, list) and chain:
        first = chain[0]
        if isinstance(first, dict):
            collection = first.get("table")
            outputs = first.get("outputs")
            if isinstance(outputs, dict):
                doc_id = outputs.get("doc_id")
            else:
                doc_id = None
            if isinstance(collection, str) and collection.strip() and isinstance(doc_id, str) and doc_id.strip():
                return collection.strip(), doc_id.strip()
    return None, None


def _check_chroma_question_retrieval(
    *,
    chroma_client: Any,
    collection_name: str,
    target_doc_id: str,
    question: str,
    category_code: str | None,
    top_k: int,
    query_embedder: Any | None = None,
) -> dict[str, Any]:
    collection = chroma_client.get_collection(name=collection_name)
    where = {"category_code": category_code} if isinstance(category_code, str) and category_code.strip() else None
    if query_embedder is not None:
        vectors = query_embedder.embed_documents([question])[0]
        payload = collection.query(
            query_embeddings=[vectors],
            n_results=int(top_k),
            where=where,
            include=["distances"],
        )
    else:
        payload = collection.query(
            query_texts=[question],
            n_results=int(top_k),
            where=where,
            include=["distances"],
        )
    ids_nested = payload.get("ids") or [[]]
    ids = ids_nested[0] if ids_nested and isinstance(ids_nested[0], list) else []
    ids_clean = [str(value) for value in ids]
    rank = None
    for idx, doc_id in enumerate(ids_clean):
        if doc_id == target_doc_id:
            rank = idx + 1
            break
    return {
        "hit": rank is not None,
        "rank": rank,
        "top_k": int(top_k),
        "retrieved_ids": ids_clean,
    }


def _build_retrieval_skeleton_query(instance: Mapping[str, Any], question: str) -> str:
    start_inputs = instance.get("start_inputs")
    if isinstance(start_inputs, dict):
        for key in ("review_quote", "description_quote", "policy_quote"):
            clue = start_inputs.get(key)
            if isinstance(clue, str) and clue.strip():
                words = clue.strip().split()
                return " ".join(words[: min(len(words), 18)])
    # fallback: use the generated question itself
    return question


def _question_contains_clue(instance: Mapping[str, Any], question: str) -> bool:
    start_inputs = instance.get("start_inputs")
    if not isinstance(start_inputs, dict):
        return True
    clue_text = None
    for key in ("review_quote", "description_quote", "policy_quote"):
        raw = start_inputs.get(key)
        if isinstance(raw, str) and raw.strip():
            clue_text = raw.strip()
            break
    if not clue_text:
        return True
    clue_tokens = re.findall(r"[a-z0-9]+", clue_text.lower())
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    if not clue_tokens:
        return True
    overlap = sum(1 for token in clue_tokens if token in question_tokens)
    return overlap >= min(4, max(2, len(set(clue_tokens)) // 3))


def generate_chroma_questions_for_instances(
    *,
    instances: list[dict[str, Any]],
    generator: OllamaQuestionGenerator,
    chroma_client: Any,
    query_embedder: Any | None = None,
    overwrite: bool = False,
    max_instances: int | None = None,
    top_k: int = 5,
    max_generation_attempts: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("top_k must be > 0")
    if max_generation_attempts <= 0:
        raise ValueError("max_generation_attempts must be > 0")

    output_rows: list[dict[str, Any]] = []
    generated = 0
    skipped = 0
    failed = 0
    unsolved = 0

    limit = len(instances) if max_instances is None else max(0, min(len(instances), int(max_instances)))
    for index, row in enumerate(instances):
        if index >= limit:
            output_rows.append(row)
            continue

        next_row = dict(row)
        if not overwrite and isinstance(next_row.get("question"), str) and next_row["question"].strip():
            skipped += 1
            output_rows.append(next_row)
            continue

        collection_name, target_doc_id = _extract_chroma_target(next_row)
        if not collection_name or not target_doc_id:
            failed += 1
            next_row["question_generation_error"] = "Missing rag_context/logic_chain doc target for retrieval check."
            output_rows.append(next_row)
            continue

        solved = False
        last_error: str | None = None
        retrieval_meta: dict[str, Any] = {}
        for _attempt in range(max_generation_attempts):
            try:
                question = generator.generate_chroma_question(next_row)
                if not _question_contains_clue(next_row, question):
                    last_error = "Generated question did not preserve enough retrieval clue terms."
                    continue
                skeleton_query = _build_retrieval_skeleton_query(next_row, question)
                retrieval = _check_chroma_question_retrieval(
                    chroma_client=chroma_client,
                    collection_name=collection_name,
                    target_doc_id=target_doc_id,
                    question=skeleton_query,
                    category_code=next_row.get("category_code") if isinstance(next_row.get("category_code"), str) else None,
                    top_k=top_k,
                    query_embedder=query_embedder,
                )
                if retrieval["hit"]:
                    next_row["question"] = question
                    next_row.pop("question_generation_error", None)
                    next_row["question_solvable"] = True
                    next_row["question_retrieval_rank"] = retrieval["rank"]
                    next_row["question_retrieval_top_k"] = retrieval["top_k"]
                    next_row["question_retrieval_target_doc_id"] = target_doc_id
                    next_row["question_retrieval_query"] = skeleton_query
                    generated += 1
                    solved = True
                    break
                retrieval_meta = retrieval
                last_error = f"Question not solvable via Chroma retrieval (target doc not in top-{top_k})."
            except Exception as exc:
                last_error = str(exc)

        if not solved:
            failed += 1
            unsolved += 1
            next_row["question_solvable"] = False
            if retrieval_meta:
                next_row["question_retrieval_rank"] = None
                next_row["question_retrieval_top_k"] = int(top_k)
                next_row["question_retrieval_target_doc_id"] = target_doc_id
            next_row["question_generation_error"] = last_error or "Unable to generate solvable question."
        output_rows.append(next_row)

    summary = {
        "generated_at": _utc_now_iso(),
        "model": generator.model,
        "base_url": generator.base_url,
        "temperature": generator.temperature,
        "instances_seen": len(instances),
        "instances_processed": limit,
        "generated": generated,
        "skipped_existing": skipped,
        "failed": failed,
        "unsolved": unsolved,
        "top_k": int(top_k),
        "max_generation_attempts": int(max_generation_attempts),
    }
    return output_rows, summary


def generate_mixed_questions_for_instances(
    *,
    instances: list[dict[str, Any]],
    generator: OllamaQuestionGenerator,
    chroma_client: Any,
    query_embedder: Any | None = None,
    overwrite: bool = False,
    max_instances: int | None = None,
    top_k: int = 5,
    max_generation_attempts: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("top_k must be > 0")
    if max_generation_attempts <= 0:
        raise ValueError("max_generation_attempts must be > 0")

    output_rows: list[dict[str, Any]] = []
    generated = 0
    skipped = 0
    failed = 0
    unsolved = 0
    chroma_rows = 0
    generic_rows = 0

    limit = len(instances) if max_instances is None else max(0, min(len(instances), int(max_instances)))
    for index, row in enumerate(instances):
        if index >= limit:
            output_rows.append(row)
            continue

        next_row = dict(row)
        if not overwrite and isinstance(next_row.get("question"), str) and next_row["question"].strip():
            skipped += 1
            output_rows.append(next_row)
            continue

        collection_name, target_doc_id = _extract_chroma_target(next_row)
        if collection_name and target_doc_id:
            chroma_rows += 1
            solved = False
            last_error: str | None = None
            retrieval_meta: dict[str, Any] = {}
            for _attempt in range(max_generation_attempts):
                try:
                    question = generator.generate_chroma_question(next_row)
                    if not _question_contains_clue(next_row, question):
                        last_error = "Generated question did not preserve enough retrieval clue terms."
                        continue
                    skeleton_query = _build_retrieval_skeleton_query(next_row, question)
                    retrieval = _check_chroma_question_retrieval(
                        chroma_client=chroma_client,
                        collection_name=collection_name,
                        target_doc_id=target_doc_id,
                        question=skeleton_query,
                        category_code=next_row.get("category_code") if isinstance(next_row.get("category_code"), str) else None,
                        top_k=top_k,
                        query_embedder=query_embedder,
                    )
                    if retrieval["hit"]:
                        next_row["question"] = question
                        next_row.pop("question_generation_error", None)
                        next_row["question_solvable"] = True
                        next_row["question_retrieval_rank"] = retrieval["rank"]
                        next_row["question_retrieval_top_k"] = retrieval["top_k"]
                        next_row["question_retrieval_target_doc_id"] = target_doc_id
                        next_row["question_retrieval_query"] = skeleton_query
                        generated += 1
                        solved = True
                        break
                    retrieval_meta = retrieval
                    last_error = f"Question not solvable via Chroma retrieval (target doc not in top-{top_k})."
                except Exception as exc:
                    last_error = str(exc)

            if not solved:
                failed += 1
                unsolved += 1
                next_row["question_solvable"] = False
                if retrieval_meta:
                    next_row["question_retrieval_rank"] = None
                    next_row["question_retrieval_top_k"] = int(top_k)
                    next_row["question_retrieval_target_doc_id"] = target_doc_id
                next_row["question_generation_error"] = last_error or "Unable to generate solvable question."
            output_rows.append(next_row)
            continue

        generic_rows += 1
        try:
            question = generator.generate_question(next_row)
            next_row["question"] = question
            next_row.pop("question_generation_error", None)
            generated += 1
        except Exception as exc:
            failed += 1
            next_row["question_generation_error"] = str(exc)
        output_rows.append(next_row)

    summary = {
        "generated_at": _utc_now_iso(),
        "model": generator.model,
        "base_url": generator.base_url,
        "temperature": generator.temperature,
        "instances_seen": len(instances),
        "instances_processed": limit,
        "generated": generated,
        "skipped_existing": skipped,
        "failed": failed,
        "unsolved": unsolved,
        "chroma_rows": chroma_rows,
        "generic_rows": generic_rows,
        "top_k": int(top_k),
        "max_generation_attempts": int(max_generation_attempts),
    }
    return output_rows, summary


def generate_question_variants_for_instances(
    *,
    instances: list[dict[str, Any]],
    generator: OllamaQuestionGenerator,
    overwrite: bool = False,
    max_instances: int | None = None,
    source_field: str = "question",
    target_field: str = "question_variant",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    generated = 0
    skipped_existing = 0
    skipped_missing_source = 0
    failed = 0
    error_field = f"{target_field}_generation_error"

    limit = len(instances) if max_instances is None else max(0, min(len(instances), int(max_instances)))
    for index, row in enumerate(instances):
        if index >= limit:
            output_rows.append(row)
            continue

        next_row = dict(row)
        if not overwrite and isinstance(next_row.get(target_field), str) and next_row[target_field].strip():
            skipped_existing += 1
            output_rows.append(next_row)
            continue

        source_question = next_row.get(source_field)
        if not isinstance(source_question, str) or not source_question.strip():
            skipped_missing_source += 1
            output_rows.append(next_row)
            continue

        try:
            variant = generator.generate_conversational_variant(
                next_row,
                source_field=source_field,
                target_field=target_field,
            )
            next_row[target_field] = variant
            if error_field in next_row:
                next_row.pop(error_field)
            generated += 1
        except Exception as exc:
            failed += 1
            next_row[error_field] = str(exc)
        output_rows.append(next_row)

    summary = {
        "generated_at": _utc_now_iso(),
        "model": generator.model,
        "base_url": generator.base_url,
        "temperature": generator.temperature,
        "instances_seen": len(instances),
        "instances_processed": limit,
        "source_field": source_field,
        "target_field": target_field,
        "generated": generated,
        "skipped_existing": skipped_existing,
        "skipped_missing_source": skipped_missing_source,
        "failed": failed,
    }
    return output_rows, summary


def regenerate_flagged_questions_for_instances(
    *,
    instances: list[dict[str, Any]],
    generator: OllamaQuestionGenerator,
    flag_field: str = "question_flagged",
    flag_reason_field: str = "question_flag_reason",
    overwrite: bool = True,
    clear_flag_on_success: bool = True,
    max_instances: int | None = None,
    regenerate_variant: bool = False,
    variant_target_field: str = "question_variant",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    regenerated = 0
    failed = 0
    skipped_unflagged = 0
    cleared_flags = 0
    variant_regenerated = 0
    variant_failed = 0

    limit = len(instances) if max_instances is None else max(0, min(len(instances), int(max_instances)))
    for index, row in enumerate(instances):
        if index >= limit:
            output_rows.append(row)
            continue

        next_row = dict(row)
        is_flagged = bool(next_row.get(flag_field))
        if not is_flagged:
            skipped_unflagged += 1
            output_rows.append(next_row)
            continue

        if not overwrite and isinstance(next_row.get("question"), str) and next_row["question"].strip():
            skipped_unflagged += 1
            output_rows.append(next_row)
            continue

        try:
            question = generator.generate_question(next_row)
            next_row["question"] = question
            next_row.pop("question_generation_error", None)
            regenerated += 1

            if regenerate_variant:
                try:
                    variant = generator.generate_conversational_variant(
                        next_row,
                        source_field="question",
                        target_field=variant_target_field,
                    )
                    next_row[variant_target_field] = variant
                    next_row.pop(f"{variant_target_field}_generation_error", None)
                    variant_regenerated += 1
                except Exception as exc:
                    next_row[f"{variant_target_field}_generation_error"] = str(exc)
                    variant_failed += 1

            if clear_flag_on_success:
                if flag_field in next_row:
                    next_row.pop(flag_field, None)
                    cleared_flags += 1
                next_row.pop(flag_reason_field, None)
        except Exception as exc:
            failed += 1
            next_row["question_generation_error"] = str(exc)

        output_rows.append(next_row)

    summary = {
        "generated_at": _utc_now_iso(),
        "model": generator.model,
        "base_url": generator.base_url,
        "temperature": generator.temperature,
        "instances_seen": len(instances),
        "instances_processed": limit,
        "flag_field": flag_field,
        "flag_reason_field": flag_reason_field,
        "regenerated": regenerated,
        "failed": failed,
        "skipped_unflagged": skipped_unflagged,
        "cleared_flags": cleared_flags,
        "regenerate_variant": bool(regenerate_variant),
        "variant_target_field": variant_target_field,
        "variant_regenerated": variant_regenerated,
        "variant_failed": variant_failed,
    }
    return output_rows, summary
