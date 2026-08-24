from __future__ import annotations

from hashlib import sha1
from typing import Any

from sqlalchemy import bindparam, select
from sqlalchemy.engine import Engine

from .models import users

HANDLE_ADJECTIVES = (
    "brisk",
    "calm",
    "clear",
    "curious",
    "eager",
    "gentle",
    "glossy",
    "keen",
    "lively",
    "mellow",
    "nimble",
    "quiet",
    "rapid",
    "shiny",
    "solid",
    "steady",
    "swift",
    "tidy",
    "vivid",
    "witty",
)

HANDLE_NOUNS = (
    "anchor",
    "atlas",
    "beacon",
    "brook",
    "comet",
    "copper",
    "ember",
    "falcon",
    "field",
    "forest",
    "harbor",
    "island",
    "lumen",
    "maple",
    "meadow",
    "orbit",
    "pioneer",
    "river",
    "spruce",
    "summit",
    "trail",
    "violet",
    "wave",
    "willow",
)


def synthetic_user_handle(user_id: str) -> str:
    normalized = str(user_id).strip()
    digest = sha1(normalized.encode("utf-8")).hexdigest()
    adjective = HANDLE_ADJECTIVES[int(digest[0:2], 16) % len(HANDLE_ADJECTIVES)]
    noun = HANDLE_NOUNS[int(digest[2:4], 16) % len(HANDLE_NOUNS)]
    suffix = int(digest[4:8], 16) % 10000
    return f"{adjective}_{noun}_{suffix:04d}"


def backfill_user_handles(
    engine: Engine,
    *,
    overwrite: bool = False,
    batch_size: int = 500,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    rows_to_update: list[dict[str, str]] = []
    scanned = 0

    with engine.begin() as connection:
        for row in connection.execute(select(users.c.user_id, users.c.user_handle)):
            scanned += 1
            current_handle = (row.user_handle or "").strip()
            if current_handle and not overwrite:
                continue
            rows_to_update.append(
                {
                    "pk_user_id": str(row.user_id),
                    "new_user_handle": synthetic_user_handle(str(row.user_id)),
                }
            )

        if rows_to_update:
            update_stmt = (
                users.update()
                .where(users.c.user_id == bindparam("pk_user_id"))
                .values(user_handle=bindparam("new_user_handle"))
            )
            for start in range(0, len(rows_to_update), batch_size):
                chunk = rows_to_update[start : start + batch_size]
                connection.execute(update_stmt, chunk)

    return {
        "scanned": scanned,
        "updated": len(rows_to_update),
        "overwrite": overwrite,
    }
