"""Checks on the real song catalog that ships with the project."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.recommender.engine import RecommendationEngine

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def engine() -> RecommendationEngine:
    return RecommendationEngine.load(ROOT / "backend" / "data" / "songs.csv")


def test_songs_are_real_spotify_tracks(engine: RecommendationEngine) -> None:
    songs = engine.songs_dataframe
    assert len(songs) > 50_000
    assert songs["id"].is_unique
    assert songs["id"].str.fullmatch(r"[A-Za-z0-9]{22}").all()


def test_values_are_in_range(engine: RecommendationEngine) -> None:
    songs = engine.songs_dataframe
    for feature in ("energy", "valence", "danceability", "acousticness"):
        assert songs[feature].between(0, 1).all()
    assert songs["tempo"].between(1, 300).all()
    assert songs["year"].dropna().between(1900, 2030).all()


def test_every_filter_on_the_page_finds_songs(engine: RecommendationEngine) -> None:
    page = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for name in ("Country", "Language", "Genre"):
        options = re.search(rf'<select id="filter{name}".*?</select>', page, re.DOTALL).group()
        values = [v for v in re.findall(r'value="([^"]+)"', options) if v != "all"]
        assert values
        key = {"Country": "region"}.get(name, name.lower())
        for value in values:
            results = engine.recommend({}, n=5, filters={key: value})
            assert len(results) == 5 and results[0]["exact_match"], value


@pytest.mark.parametrize("artist", ["Arijit Singh", "A.R. Rahman", "Diljit Dosanjh", "Coldplay", "BTS"])
def test_known_artists(engine: RecommendationEngine, artist: str) -> None:
    results = engine.recommend({"artist": artist}, n=5)
    assert len(results) == 5
    assert all(artist in song["artist"] for song in results)


@pytest.mark.parametrize("energy", [0.0, 0.3, 0.6, 1.0])
@pytest.mark.parametrize("valence", [0.0, 0.35, 0.7, 1.0])
def test_every_point_on_the_mood_map_finds_songs_near_it(
    engine: RecommendationEngine, energy: float, valence: float
) -> None:
    # "calm" is a guess from the message and must not pull the songs away from the point
    results = engine.recommend({"mood": "calm"}, n=5, filters={"energy": energy, "valence": valence})
    assert len(results) == 5
    for song in results:
        assert ((song["energy"] - energy) ** 2 + (song["valence"] - valence) ** 2) ** 0.5 <= 0.35


def test_mood_map_point_works_with_a_language(engine: RecommendationEngine) -> None:
    results = engine.recommend({}, n=5, filters={"energy": 0.8, "valence": 0.8, "language": "hindi"})
    assert [song["language"] for song in results] == ["hindi"] * 5
    assert all(abs(song["energy"] - 0.8) <= 0.12 for song in results)
