from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None


def create_persistent_client(persist_dir: str | Path) -> Any:
    if chromadb is None:
        raise RuntimeError(
            "chromadb is not installed. Install dependencies before running Chroma initialization."
        )

    path = Path(persist_dir)
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def list_collection_names(client: Any) -> list[str]:
    names: list[str] = []
    for collection in client.list_collections():
        if isinstance(collection, str):
            names.append(collection)
        elif hasattr(collection, "name"):
            names.append(str(collection.name))
    return names
