from __future__ import annotations

import json
import math
import urllib.request
from functools import lru_cache
from hashlib import sha1
from typing import Any, Sequence
from urllib.error import HTTPError, URLError

DEFAULT_PLACEHOLDER_DIMENSIONS = 32
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "all-minilm:l12-v2"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 120
DEFAULT_OLLAMA_MAX_BATCH_SIZE = 64
DEFAULT_CHUNK_MAX_TOKENS = 240
DEFAULT_MINILM_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MINILM_TOKENIZER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_ADAPTIVE_SPLIT_DEPTH = 24


def _default_tokenizer_model(embedding_model: str) -> str:
    """Map supported Ollama embedding models to their Hugging Face tokenizer."""
    normalized = str(embedding_model).strip().lower()
    if normalized.startswith("all-minilm"):
        # The L6 and L12 MiniLM variants use the same uncased BERT tokenizer.
        return DEFAULT_MINILM_TOKENIZER
    if normalized.startswith("mxbai-embed-large"):
        return "mixedbread-ai/mxbai-embed-large-v1"
    raise ValueError(
        f"No tokenizer mapping is configured for embedding model {embedding_model!r}. "
        "Pass tokenizer_model explicitly."
    )


@lru_cache(maxsize=8)
def _load_tokenizer(model_name: str, revision: str | None = None) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised only in incomplete installations
        raise RuntimeError(
            "Token-aware embedding chunking requires the 'transformers' package."
        ) from exc
    return AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)


def _token_ids(text: str, tokenizer: Any) -> list[int]:
    return list(tokenizer.encode(str(text), add_special_tokens=False))


def _coerce_embedding(raw: Any) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("Embedding response did not contain a non-empty embedding list.")
    values: list[float] = []
    for value in raw:
        values.append(float(value))
    return values


def deterministic_embedding(text: str, dimensions: int = DEFAULT_PLACEHOLDER_DIMENSIONS) -> list[float]:
    values: list[float] = []
    block_index = 0
    while len(values) < dimensions:
        digest = sha1(f"{block_index}|{text}".encode("utf-8")).digest()
        for byte in digest:
            values.append((byte / 127.5) - 1.0)
            if len(values) >= dimensions:
                break
        block_index += 1
    return values


def split_text_token_chunks(
    text: str,
    *,
    max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
    tokenizer: Any | None = None,
) -> list[str]:
    cleaned = str(text).strip()
    if not cleaned:
        return [""]

    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")

    active_tokenizer = tokenizer or _load_tokenizer(DEFAULT_MINILM_TOKENIZER)
    encoded = active_tokenizer(
        cleaned,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    if len(token_ids) <= max_tokens:
        return [cleaned]

    chunks: list[str] = []
    for start in range(0, len(token_ids), max_tokens):
        end = min(len(token_ids), start + max_tokens)
        chunk_offsets = [
            (int(char_start), int(char_end))
            for char_start, char_end in offsets[start:end]
            if int(char_end) > int(char_start)
        ]
        if not chunk_offsets:
            continue
        char_start = chunk_offsets[0][0]
        char_end = chunk_offsets[-1][1]
        chunk = cleaned[char_start:char_end].strip()
        if chunk:
            chunks.append(chunk)
    if not chunks:
        raise RuntimeError("Tokenizer produced no non-empty chunks for non-empty text.")
    return chunks


def weighted_mean_pool(vectors: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
    if not vectors:
        raise ValueError("vectors must not be empty")
    if len(vectors) != len(weights):
        raise ValueError("vectors and weights must have equal length")

    dim = len(vectors[0])
    if dim <= 0:
        raise ValueError("vectors must have positive dimension")

    totals = [0.0] * dim
    weight_sum = 0.0
    for vector, weight in zip(vectors, weights):
        if len(vector) != dim:
            raise ValueError("all vectors must have equal dimension")
        w = float(weight)
        if w <= 0:
            w = 1.0
        weight_sum += w
        for idx, value in enumerate(vector):
            totals[idx] += float(value) * w

    if weight_sum <= 0:
        return [0.0] * dim
    return [value / weight_sum for value in totals]


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm_sq = 0.0
    for value in vector:
        f = float(value)
        norm_sq += f * f
    if norm_sq <= 0:
        return [0.0 for _ in vector]
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(value) * inv for value in vector]


def _is_context_length_error(message: str) -> bool:
    lowered = message.lower()
    return (
        "context length" in lowered
        or "input length exceeds" in lowered
        or "too long" in lowered
    )


def _split_in_half(text: str, tokenizer: Any) -> list[str]:
    token_count = len(_token_ids(text, tokenizer))
    if token_count >= 2:
        return split_text_token_chunks(
            text,
            max_tokens=max(1, math.ceil(token_count / 2)),
            tokenizer=tokenizer,
        )

    raw = text.strip()
    if len(raw) <= 1:
        return [raw]
    midpoint = len(raw) // 2
    left = raw[:midpoint].strip()
    right = raw[midpoint:].strip()
    return [part for part in (left, right) if part]


class PlaceholderEmbedder:
    def __init__(self, *, dimensions: int = DEFAULT_PLACEHOLDER_DIMENSIONS) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be > 0")
        self.dimensions = int(dimensions)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [deterministic_embedding(text, dimensions=self.dimensions) for text in texts]


class OllamaEmbedder:
    def __init__(
        self,
        *,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: int = DEFAULT_OLLAMA_TIMEOUT_SECONDS,
        max_batch_size: int = DEFAULT_OLLAMA_MAX_BATCH_SIZE,
        chunk_pooling: bool = True,
        chunk_max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
        tokenizer_model: str | None = None,
        tokenizer_revision: str | None = DEFAULT_MINILM_TOKENIZER_REVISION,
        tokenizer: Any | None = None,
    ) -> None:
        self.model = str(model).strip() or DEFAULT_OLLAMA_MODEL
        self.base_url = str(base_url).rstrip("/") or DEFAULT_OLLAMA_BASE_URL
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.max_batch_size = max(1, int(max_batch_size))
        self.chunk_pooling = bool(chunk_pooling)
        self.chunk_max_tokens = int(chunk_max_tokens)
        if self.chunk_max_tokens <= 0:
            raise ValueError("chunk_max_tokens must be > 0")
        self.tokenizer_model = str(tokenizer_model).strip() if tokenizer_model else _default_tokenizer_model(self.model)
        self.tokenizer_revision = str(tokenizer_revision).strip() if tokenizer_revision else None
        self._tokenizer = tokenizer

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = _load_tokenizer(self.tokenizer_model, self.tokenizer_revision)
        return self._tokenizer

    def _request_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        encoded = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=url,
            data=encoded,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed ({exc.code}) at {url}: {details}") from exc
        except URLError as exc:
            raise RuntimeError(f"Unable to reach Ollama at {url}: {exc.reason}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Ollama response was not valid JSON at {url}: {body[:300]}") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(f"Ollama response was not a JSON object at {url}.")
        return parsed

    def _embed_batch_modern(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._request_json(
            "/api/embed",
            {
                "model": self.model,
                "input": list(texts),
                "truncate": False,
            },
        )
        embeddings_raw = response.get("embeddings")
        if not isinstance(embeddings_raw, list) or len(embeddings_raw) != len(texts):
            raise RuntimeError("Ollama /api/embed returned invalid embeddings payload.")
        return [_coerce_embedding(item) for item in embeddings_raw]

    def _embed_single_legacy(self, text: str) -> list[float]:
        response = self._request_json(
            "/api/embeddings",
            {
                "model": self.model,
                "prompt": text,
                "truncate": False,
            },
        )
        return _coerce_embedding(response.get("embedding"))

    def _embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.max_batch_size):
            batch = list(texts[offset : offset + self.max_batch_size])
            try:
                vectors.extend(self._embed_batch_modern(batch))
            except RuntimeError:
                vectors.extend(self._embed_single_adaptive(item) for item in batch)
        return vectors

    def _embed_single_adaptive(self, text: str, *, depth: int = 0) -> list[float]:
        cleaned = str(text).strip()
        if not cleaned:
            cleaned = " "

        try:
            return self._embed_batch_modern([cleaned])[0]
        except RuntimeError as modern_exc:
            modern_message = str(modern_exc)
            if not _is_context_length_error(modern_message):
                try:
                    return self._embed_single_legacy(cleaned)
                except RuntimeError:
                    pass

            try:
                return self._embed_single_legacy(cleaned)
            except RuntimeError as legacy_exc:
                if depth >= MAX_ADAPTIVE_SPLIT_DEPTH:
                    raise RuntimeError(
                        "Failed to embed text after adaptive splitting. "
                        f"Last error: {legacy_exc}"
                    ) from legacy_exc
                if not _is_context_length_error(str(legacy_exc)):
                    raise

        tokenizer = self._get_tokenizer()
        parts = _split_in_half(cleaned, tokenizer)
        if len(parts) <= 1:
            raise RuntimeError("Text still exceeds Ollama context length and cannot be split further.")

        vectors: list[list[float]] = []
        weights: list[float] = []
        for part in parts:
            vectors.append(self._embed_single_adaptive(part, depth=depth + 1))
            weights.append(float(max(1, len(_token_ids(part, tokenizer)))))
        return l2_normalize(weighted_mean_pool(vectors, weights))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.chunk_pooling:
            return self._embed_many(texts)

        flat_chunks: list[str] = []
        doc_layout: list[tuple[int, int, list[float]]] = []
        tokenizer = self._get_tokenizer()
        for text in texts:
            chunks = split_text_token_chunks(
                text,
                max_tokens=self.chunk_max_tokens,
                tokenizer=tokenizer,
            )
            start = len(flat_chunks)
            flat_chunks.extend(chunks)
            weights = [float(max(1, len(_token_ids(chunk, tokenizer)))) for chunk in chunks]
            doc_layout.append((start, len(chunks), weights))

        chunk_vectors = self._embed_many(flat_chunks)
        if len(chunk_vectors) != len(flat_chunks):
            raise RuntimeError("Embedding provider returned unexpected chunk vector count.")

        pooled: list[list[float]] = []
        for start, count, weights in doc_layout:
            vectors = chunk_vectors[start : start + count]
            if len(vectors) != count:
                raise RuntimeError("Embedding provider returned incomplete chunk vectors.")
            if count == 1:
                pooled.append(vectors[0])
            else:
                pooled.append(l2_normalize(weighted_mean_pool(vectors, weights)))
        return pooled


def create_embedder(chroma_config: dict[str, Any]) -> PlaceholderEmbedder | OllamaEmbedder:
    raw_mode = str(chroma_config.get("embedding", "placeholder")).strip()
    mode = raw_mode.lower()

    if mode in {"placeholder", "deterministic"}:
        dimensions = int(chroma_config.get("embedding_dimensions", DEFAULT_PLACEHOLDER_DIMENSIONS))
        return PlaceholderEmbedder(dimensions=dimensions)

    ollama_cfg = chroma_config.get("ollama", {})
    if not isinstance(ollama_cfg, dict):
        ollama_cfg = {}

    if mode in {"ollama", "ollama_embed"}:
        model = str(ollama_cfg.get("model", DEFAULT_OLLAMA_MODEL))
    else:
        model = raw_mode

    base_url = str(ollama_cfg.get("base_url", DEFAULT_OLLAMA_BASE_URL))
    timeout_seconds = int(ollama_cfg.get("timeout_seconds", DEFAULT_OLLAMA_TIMEOUT_SECONDS))
    max_batch_size = int(ollama_cfg.get("max_batch_size", DEFAULT_OLLAMA_MAX_BATCH_SIZE))
    chunk_pooling = bool(ollama_cfg.get("chunk_pooling", True))
    chunk_max_tokens = int(ollama_cfg.get("chunk_max_tokens", DEFAULT_CHUNK_MAX_TOKENS))
    tokenizer_model = str(ollama_cfg.get("tokenizer_model") or "").strip() or None
    tokenizer_revision = str(ollama_cfg.get("tokenizer_revision") or "").strip() or DEFAULT_MINILM_TOKENIZER_REVISION
    return OllamaEmbedder(
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        max_batch_size=max_batch_size,
        chunk_pooling=chunk_pooling,
        chunk_max_tokens=chunk_max_tokens,
        tokenizer_model=tokenizer_model,
        tokenizer_revision=tokenizer_revision,
    )
