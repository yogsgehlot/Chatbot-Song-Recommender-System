"""The songs table in the database is what recommendations come from."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.seed import load_catalog, sync_catalog
from app.models.database import Base, Session, Song
from app.recommender.engine import RecommendationEngine

HEADER = "id,title,artist,album,genre,language,year,energy,mood_tags,popularity\n"


@pytest_asyncio.fixture
async def db(tmp_path: Path) -> AsyncGenerator[AsyncSession, None]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'music.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    path = tmp_path / "songs.csv"
    path.write_text(
        HEADER + 'a,None,"Artist, Guest",,pop,,,0.5,"sad,chill",40\nb,Second,NA,LP,,hindi,1999,,,\n',
        encoding="utf-8",
    )
    return path


async def test_engine_is_built_from_the_database(db: AsyncSession, catalog: Path) -> None:
    await sync_catalog(db, catalog)
    engine = RecommendationEngine(await load_catalog(db))

    first, second = engine.get_song_by_id("a"), engine.get_song_by_id("b")
    assert (first["title"], first["language"], first["year"]) == ("None", None, None)
    assert first["mood_tags"] == ["sad", "chill"]
    assert (second["artist"], second["year"], second["energy"], second["popularity"]) == ("NA", 1999, None, 0)


async def test_changed_catalog_replaces_songs_but_keeps_chats(db: AsyncSession, catalog: Path) -> None:
    await sync_catalog(db, catalog)
    db.add(Session(id="chat"))
    await db.commit()

    catalog.write_text(HEADER + "c,New,Artist,,pop,english,2020,0.5,,50\n", encoding="utf-8")
    await sync_catalog(db, catalog)

    assert list(await db.scalars(select(Song.id))) == ["c"]
    assert await db.get(Session, "chat")


async def test_unchanged_catalog_is_not_loaded_again(db: AsyncSession, catalog: Path) -> None:
    await sync_catalog(db, catalog)
    await db.execute(text("DELETE FROM songs WHERE id = 'b'"))
    await db.commit()
    await sync_catalog(db, catalog)
    assert await db.scalar(select(func.count()).select_from(Song)) == 1


async def test_old_database_is_upgraded(db: AsyncSession, catalog: Path) -> None:
    """Databases from before the real catalog required a language and held sample songs."""
    await db.execute(text("DROP TABLE songs"))
    await db.execute(text("CREATE TABLE songs (id VARCHAR PRIMARY KEY, language VARCHAR NOT NULL)"))
    await db.execute(text("INSERT INTO songs VALUES ('fake', 'english')"))
    await db.commit()
    await sync_catalog(db, catalog)
    assert set(await db.scalars(select(Song.id))) == {"a", "b"}


async def test_missing_catalog_file(db: AsyncSession, catalog: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await sync_catalog(db, catalog.with_name("missing.csv"))
    await sync_catalog(db, catalog)
    await sync_catalog(db, catalog.with_name("missing.csv"))  # keeps using the database
    assert await db.scalar(select(func.count()).select_from(Song)) == 2
