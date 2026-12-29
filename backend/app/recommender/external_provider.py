"""
Fallback song source: Apple's iTunes Search API (free, no key needed).

Used only when the local catalog has too few matches, for example for an artist it doesn't
contain. iTunes provides no audio features or language, so those stay empty.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import requests

logger = logging.getLogger(__name__)

SEARCH_URL = "https://itunes.apple.com/search"

# Search the Indian iTunes store for these, otherwise results are mostly US releases
INDIAN_LANGUAGES = {
    "hindi", "punjabi", "tamil", "telugu", "bengali", "marathi",
    "gujarati", "kannada", "malayalam", "bhojpuri", "haryanvi", "urdu",
}
INDIAN_GENRES = {"bollywood", "indian", "punjabi", "punjabi pop", "bhangra"}


def parse_decade(era: str) -> int | None:
    """Parse era string like '90s', '2000s', '80s' into start year."""
    match = re.search(r"(\d{2,4})s?", era)
    if not match:
        return None
    year = int(match.group(1))
    if year < 100:
        year = 1900 + year if year > 20 else 2000 + year
    return year


class ExternalMusicProvider:
    """Finds real songs through the iTunes Search API."""

    def recommend(
        self,
        preferences: dict[str, Any],
        n: int = 5,
        exclude_ids: list[str] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Songs matching the preferences, never including exclude_ids. None if there are none."""
        excluded = set(exclude_ids or [])
        language = str(preferences.get("language") or "").lower().strip()
        genre = str(preferences.get("genre") or "").lower().strip()
        is_indian = (
            language in INDIAN_LANGUAGES
            or genre in INDIAN_GENRES
            or preferences.get("region") == "india"
        )
        decade = parse_decade(str(preferences.get("era") or ""))
        # Over-fetch: excluded songs and duplicate releases are dropped below. iTunes can't
        # filter by year, so an era needs the largest page to find enough matching songs.
        limit = 200 if decade else min(200, n * 3 + len(excluded))

        tracks: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        try:
            for term in self._search_terms(preferences)[:3]:
                params = {
                    "term": term,
                    "media": "music",
                    "entity": "song",
                    "country": "IN" if is_indian else "US",
                    "limit": limit,
                }
                res = requests.get(SEARCH_URL, params=params, timeout=4)
                if res.status_code != 200:
                    logger.warning("iTunes Search API returned HTTP %s", res.status_code)
                    break

                for raw in res.json().get("results", []):
                    track = self._format_track(raw)
                    key = (track["title"].lower(), track["artist"].lower())
                    if track["id"] in excluded or key in seen:
                        continue
                    if decade and not decade <= (track["year"] or 0) < decade + 10:
                        continue
                    seen.add(key)
                    tracks.append(track)
                if len(tracks) >= n:
                    break
        except Exception as e:
            logger.warning("iTunes search failed: %s", e)

        logger.info("iTunes returned %d matching songs", len(tracks))
        return tracks[:n] or None

    @staticmethod
    def _search_terms(preferences: dict[str, Any]) -> list[str]:
        """Build search terms from most to least specific, in case the first finds too little."""
        def pref(key: str) -> str:
            return str(preferences.get(key) or "").strip()

        artist, genre, language, era = pref("artist"), pref("genre"), pref("language"), pref("era")
        vibe = pref("mood") or pref("activity")
        if not vibe and pref("energy_level") == "high":
            vibe = "upbeat"
        elif not vibe and pref("energy_level") == "low":
            vibe = "chill"

        core = [artist] if artist else [genre, language]
        options = [
            [*core, vibe, era],
            [*core, era] if era else [*core, vibe],
            core,
            [vibe, "songs"] if vibe else [],
            [era, "hits"] if era else [],
            ["top hits"],
        ]
        # A bare mood or era matches song titles ("Calm", "90s"), so ask for songs/hits instead
        if not any(core):
            options = options[3:]
        elif artist:
            options = options[:3]  # never answer "songs by X" with other artists

        terms = [" ".join(word for word in option if word) for option in options]
        return list(dict.fromkeys(term for term in terms if term))

    @staticmethod
    def _format_track(track: dict[str, Any]) -> dict[str, Any]:
        cover_url = track.get("artworkUrl100")
        release_year = str(track.get("releaseDate") or "")[:4]
        genre = track.get("primaryGenreName")
        return {
            "id": f"it_{track.get('trackId', '')}",
            "title": track.get("trackName", "Unknown Title"),
            "artist": track.get("artistName", "Unknown Artist"),
            "album": track.get("collectionName"),
            "genre": genre.lower() if genre else None,
            "language": None,
            "year": int(release_year) if release_year.isdigit() else None,
            "energy": None,
            "valence": None,
            "tempo": None,
            "danceability": None,
            "acousticness": None,
            "mood_tags": [],
            "popularity": 0,
            "preview_url": track.get("previewUrl"),
            "cover_url": cover_url.replace("100x100bb", "300x300bb") if cover_url else None,
            "score": 0.0,
            "reasons": ["Found on iTunes"],
        }
