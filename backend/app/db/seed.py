"""
Song catalog in the database.

The songs table is filled from the catalog file (data/songs.csv) at startup, and refilled only
when that file has changed. Sessions, messages and feedback are never touched.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import CatalogVersion, Song
from app.recommender.engine import read_catalog_csv

logger = logging.getLogger(__name__)

# Set by the database itself
_SKIPPED_COLUMNS = {"created_at"}


async def sync_catalog(db: AsyncSession, csv_path: str | Path) -> None:
    """Fill the songs table from the catalog file, unless it already has this version."""
    path = Path(csv_path)
    if not path.exists():
        if not await db.scalar(select(func.count()).select_from(Song)):
            raise FileNotFoundError(f"The songs table is empty and there is no catalog at {path}")
        logger.warning("No catalog file at %s, using the songs already in the database", path)
        return

    signature = hashlib.sha256(path.read_bytes()).hexdigest()
    version = await db.get(CatalogVersion, 1)
    if version and version.signature == signature:
        return

    rows = _to_rows(read_catalog_csv(path))
    logger.info("Loading %d songs from %s into the database...", len(rows), path)

    # Recreated rather than emptied, so databases from older versions get the current columns
    connection = await db.connection()
    await connection.run_sync(lambda c: Song.__table__.drop(c, checkfirst=True))
    await connection.run_sync(lambda c: Song.__table__.create(c))
    await db.execute(insert(Song), rows)

    # Saved last: if anything above fails, the next startup tries again
    await db.merge(CatalogVersion(id=1, signature=signature))
    await db.commit()


async def load_catalog(db: AsyncSession) -> pd.DataFrame:
    """Read all songs from the database, for the recommendation engine."""
    columns = [c for c in Song.__table__.columns if c.name not in _SKIPPED_COLUMNS]
    result = await db.execute(select(*columns).order_by(Song.popularity.desc(), Song.id))
    return pd.DataFrame(result.mappings().all(), columns=[c.name for c in columns])


def _to_rows(songs: pd.DataFrame) -> list[dict]:
    """Catalog rows as plain Python values, with None for empty cells."""
    songs = songs.dropna(subset=["id", "title", "artist"]).drop_duplicates("id")
    names = [
        c.name for c in Song.__table__.columns
        if c.name in songs.columns and c.name not in _SKIPPED_COLUMNS
    ]
    records = songs[names].astype(object).where(songs[names].notna(), None).to_dict("records")
    for record in records:
        for name in ("year", "popularity"):
            if record.get(name) is not None:
                record[name] = int(record[name])
        record["popularity"] = record.get("popularity") or 0
        record["mood_tags"] = [t for t in (record.get("mood_tags") or "").split(",") if t]
    return records
