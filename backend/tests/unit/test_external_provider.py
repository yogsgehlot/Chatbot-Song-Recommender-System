"""Tests for the iTunes fallback, with the iTunes API replaced by a fake."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.ai.prompts import build_explanation_prompt
from app.recommender import external_provider
from app.recommender.engine import RecommendationEngine
from app.recommender.evaluator import RecommendationEvaluator


class FakeResponse:
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.status_code = 200
        self._results = results

    def json(self) -> dict[str, Any]:
        return {"results": self._results}


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Fake iTunes: returns ten songs named after the search and records each request."""
    calls: list[dict[str, Any]] = []

    def fake_get(url: str, params: dict[str, Any], timeout: int) -> FakeResponse:
        calls.append(params)
        return FakeResponse([
            {"trackId": f"{params['term']}-{i}", "trackName": f"{params['term']} {i}", "artistName": "X",
             "releaseDate": "1995-01-01"}
            for i in range(10)
        ])

    monkeypatch.setattr(external_provider.requests, "get", fake_get)
    return calls


@pytest.fixture
def live_engine(
    sample_dataset_path: Path, searches: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> RecommendationEngine:
    """Engine configured as in production, where iTunes is used. Its catalog has 4 songs."""
    monkeypatch.setenv("APP_ENV", "development")
    return RecommendationEngine.load(sample_dataset_path)


def test_recommend_works_outside_test_mode(live_engine: RecommendationEngine) -> None:
    """Regression: a missing import crashed every request, but only outside pytest."""
    assert len(live_engine.recommend({"mood": "calm"}, n=5)) == 5


def test_catalog_comes_first(
    live_engine: RecommendationEngine, searches: list[dict[str, Any]]
) -> None:
    results = live_engine.recommend({"language": "english"}, n=2)
    assert {r["title"] for r in results} == {"Happy Pop Song", "Workout Banger"}
    assert searches == []


def test_itunes_fills_the_missing_places(live_engine: RecommendationEngine) -> None:
    results = live_engine.recommend({"language": "hindi"}, n=5)
    assert results[0]["title"] == "Hindi Love Song"
    assert [r["id"].startswith("it_") for r in results] == [False, True, True, True, True]
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]


def test_unknown_artist_is_looked_up_on_itunes(live_engine: RecommendationEngine) -> None:
    results = live_engine.recommend({"artist": "Coldplay"}, n=5)
    assert all(r["title"].startswith("Coldplay") for r in results)


def test_different_requests_return_different_songs(live_engine: RecommendationEngine) -> None:
    requests = [
        {"mood": "calm"},
        {"mood": "party"},
        {"artist": "Arijit Singh"},
        {"era": "90s"},
        {"language": "hindi", "mood": "sad"},
    ]
    results = {tuple(r["id"] for r in live_engine.recommend(p, n=5)) for p in requests}
    assert len(results) == len(requests)


def test_era_only_returns_songs_from_that_decade(
    live_engine: RecommendationEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: "90s Bollywood classics" returned songs released in 2025."""
    songs = [
        {"trackId": year, "trackName": f"Song {year}", "artistName": "X", "releaseDate": f"{year}-01-01"}
        for year in (1989, 1990, 1995, 1999, 2000, 2025)
    ]
    monkeypatch.setattr(external_provider.requests, "get", lambda *a, **k: FakeResponse(songs))
    results = live_engine.recommend({"genre": "bollywood", "era": "90s", "mood": "happy"}, n=5)
    assert [r["year"] for r in results] == [1990, 1995, 1999]


def test_disliked_songs_are_excluded(live_engine: RecommendationEngine) -> None:
    disliked = live_engine.recommend({"mood": "calm"}, n=5)[0]["id"]
    again = live_engine.recommend({"mood": "calm"}, n=5, exclude_ids=[disliked])
    assert len(again) == 5
    assert disliked not in [r["id"] for r in again]


def test_indian_languages_search_the_indian_store(
    live_engine: RecommendationEngine, searches: list[dict[str, Any]]
) -> None:
    live_engine.recommend({"language": "Hindi"}, n=5)
    live_engine.recommend({"language": "english"}, n=5)
    assert [c["country"] for c in searches] == ["IN", "US"]


def test_api_failure_falls_back_to_local_catalog(
    live_engine: RecommendationEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError("offline")

    monkeypatch.setattr(external_provider.requests, "get", offline)
    results = live_engine.recommend({"language": "hindi"}, n=5)
    assert [r["title"] for r in results] == ["Hindi Love Song"]


def test_evaluation_only_uses_the_local_catalog(
    live_engine: RecommendationEngine, searches: list[dict[str, Any]]
) -> None:
    metrics = RecommendationEvaluator(live_engine).run_evaluation(n=2)
    assert metrics["catalog_coverage"] > 0
    assert searches == []


def test_unknown_values_are_not_explained_as_facts(live_engine: RecommendationEngine) -> None:
    """Regression: iTunes has no energy or language data, but made-up values were shown."""
    live_songs = live_engine.recommend({"artist": "Coldplay"}, n=2)
    assert {(s["energy"], s["language"]) for s in live_songs} == {(None, None)}
    local_songs = live_engine.recommend({"mood": "calm"}, n=2, use_external=False)
    assert "Energy" not in build_explanation_prompt(live_songs, {})[1]["content"]
    assert "Energy" in build_explanation_prompt(local_songs, {})[1]["content"]
