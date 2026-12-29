"""
Recommendation service — exposes the engine to the API layer.
Handles song search, retrieval, and catalog statistics.
"""

from __future__ import annotations

import logging
import math

from app.models.schemas import (
    RecommendationItem,
    SongListResponse,
    SongResponse,
)
from app.recommender.engine import RecommendationEngine

logger = logging.getLogger(__name__)


class RecommendationService:
    """High-level service wrapping the recommendation engine for API use."""

    def __init__(self, engine: RecommendationEngine) -> None:
        self._engine = engine

    @property
    def catalog_size(self) -> int:
        return self._engine.catalog_size

    def get_songs(
        self,
        query: str | None = None,
        genre: str | None = None,
        language: str | None = None,
        min_energy: float | None = None,
        max_energy: float | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> SongListResponse:
        """Search and filter the song catalog with pagination."""
        songs_raw, total = self._engine.search_songs(
            query=query,
            genre=genre,
            language=language,
            min_energy=min_energy,
            max_energy=max_energy,
            min_year=min_year,
            max_year=max_year,
            page=page,
            page_size=page_size,
        )
        songs = [SongResponse.model_validate(s) for s in songs_raw]
        return SongListResponse(
            songs=songs,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=math.ceil(total / page_size) if page_size > 0 else 0,
        )

    def get_song_by_id(self, song_id: str) -> SongResponse | None:
        """Retrieve a single song by ID."""
        raw = self._engine.get_song_by_id(song_id)
        if raw is None:
            return None
        return SongResponse.model_validate(raw)

    def get_similar(
        self,
        song_id: str,
        n: int = 5,
        exclude_ids: list[str] | None = None,
    ) -> list[RecommendationItem]:
        """Get songs similar to a given song."""
        results = self._engine.find_similar(song_id, n=n, exclude_ids=exclude_ids)
        return [
            RecommendationItem(
                song=SongResponse.model_validate(r),
                score=round(r.get("score", 0.0), 3),
                reasons=r.get("reasons", ["Musically similar"]),
                rank=r.get("rank", i + 1),
            )
            for i, r in enumerate(results)
        ]

    def get_popular(self, n: int = 5, genre: str | None = None) -> list[RecommendationItem]:
        """Get popular songs — used for cold-start discovery."""
        results = self._engine.get_popular(n=n, genre=genre)
        return [
            RecommendationItem(
                song=SongResponse.model_validate(r),
                score=round(r.get("score", 0.0), 3),
                reasons=["Popular on Spotify"],
                rank=i + 1,
            )
            for i, r in enumerate(results)
        ]
