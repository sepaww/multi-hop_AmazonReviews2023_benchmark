from __future__ import annotations

import re
import unicodedata

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    """Deterministic text normalization used for aliasing and matching."""
    normalized = unicodedata.normalize("NFKC", value or "")
    normalized = normalized.lower()
    normalized = _PUNCT_RE.sub(" ", normalized)
    normalized = _WS_RE.sub(" ", normalized).strip()
    return normalized
