from __future__ import annotations

from pathlib import Path
from typing import Any

from benchmark.config import resolve_path

from .chroma_client import create_persistent_client
from .collections import prefixed_collection_names


def expected_collection_names(chroma_config: dict[str, Any]) -> list[str]:
    prefix = str(chroma_config.get("collection_prefix", ""))
    include_optional = bool(chroma_config.get("include_optional_collections", True))
    return prefixed_collection_names(prefix=prefix, include_optional=include_optional)


def initialize_chroma(config: dict[str, Any], base_dir: str | Path) -> list[str]:
    chroma_config = config.get("chroma", {})
    persist_dir = resolve_path(chroma_config.get("persist_dir", "data/chroma"), base_dir)
    client = create_persistent_client(persist_dir)

    names = expected_collection_names(chroma_config)
    created: list[str] = []
    for collection_name in names:
        client.get_or_create_collection(name=collection_name)
        created.append(collection_name)

    return created
