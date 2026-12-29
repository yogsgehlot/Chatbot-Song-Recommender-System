"""
Content-based music recommendation engine.

Algorithm:
1. Load the catalog of real Spotify tracks (songs table, or a CSV in tests and evaluation)
2. Build two feature sets per song:
   - Numerical: energy, valence, danceability, acousticness, tempo (all scaled to 0-1)
   - Text: TF-IDF over genre and mood tags
3. Keep only songs that match what the user named: artist, language, region, genre, era
4. Score what is left by mood fit, text similarity, popularity and similarity to liked songs
5. Pick the top N, with at most 2 songs per artist

If the catalog has too few matches (for example an artist it doesn't contain), the remaining
places are filled from Apple's iTunes catalog.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.recommender.external_provider import ExternalMusicProvider, parse_decade

logger = logging.getLogger(__name__)


# =============================================================================
# Vocabulary: how requests map to audio features and catalog values
# =============================================================================

MOOD_FEATURES: dict[str, dict[str, float]] = {
    "calm":         {"energy": 0.25, "valence": 0.50, "tempo_norm": 0.30},
    "relaxing":     {"energy": 0.20, "valence": 0.55, "tempo_norm": 0.25},
    "peaceful":     {"energy": 0.15, "valence": 0.60, "tempo_norm": 0.20},
    "happy":        {"energy": 0.65, "valence": 0.85, "tempo_norm": 0.60},
    "upbeat":       {"energy": 0.70, "valence": 0.80, "tempo_norm": 0.65},
    "energetic":    {"energy": 0.85, "valence": 0.70, "tempo_norm": 0.80},
    "intense":      {"energy": 0.90, "valence": 0.50, "tempo_norm": 0.85},
    "workout":      {"energy": 0.88, "valence": 0.65, "tempo_norm": 0.82},
    "sad":          {"energy": 0.30, "valence": 0.15, "tempo_norm": 0.30},
    "melancholic":  {"energy": 0.35, "valence": 0.20, "tempo_norm": 0.35},
    "romantic":     {"energy": 0.40, "valence": 0.70, "tempo_norm": 0.40},
    "love":         {"energy": 0.45, "valence": 0.75, "tempo_norm": 0.42},
    "motivational": {"energy": 0.75, "valence": 0.80, "tempo_norm": 0.70},
    "focus":        {"energy": 0.30, "valence": 0.45, "tempo_norm": 0.30},
    "study":        {"energy": 0.25, "valence": 0.50, "tempo_norm": 0.28},
    "party":        {"energy": 0.90, "valence": 0.85, "tempo_norm": 0.88},
    "dance":        {"energy": 0.85, "valence": 0.80, "tempo_norm": 0.85},
    "chill":        {"energy": 0.30, "valence": 0.60, "tempo_norm": 0.32},
}

# Other words for the moods above, including activities
MOOD_SYNONYMS: dict[str, str] = {
    "relaxed": "relaxing", "relax": "relaxing", "soothing": "relaxing", "soft": "calm",
    "joyful": "happy", "cheerful": "happy", "fun": "happy", "excited": "energetic",
    "emotional": "sad", "heartbroken": "sad", "heartbreak": "sad", "lonely": "sad",
    "nostalgic": "melancholic", "moody": "melancholic", "angry": "intense",
    "inspirational": "motivational", "uplifting": "motivational",
    "gym": "workout", "exercise": "workout", "running": "workout", "run": "workout",
    "studying": "study", "reading": "study", "work": "focus", "working": "focus",
    "coding": "focus", "sleep": "peaceful", "sleeping": "peaceful", "meditation": "peaceful",
    "yoga": "peaceful", "partying": "party", "dancing": "dance", "driving": "upbeat",
    "travel": "upbeat", "road trip": "upbeat", "wedding": "dance", "dinner": "chill",
}

ENERGY_LEVEL_MAP: dict[str, tuple[float, float]] = {
    "low":    (0.0, 0.40),
    "medium": (0.30, 0.70),
    "high":   (0.60, 1.0),
}

# Tempo in BPM
TEMPO_MAP: dict[str, tuple[float, float]] = {
    "slow":   (0.0, 100.0),
    "medium": (90.0, 130.0),
    "fast":   (120.0, 300.0),
}

# What people call a genre -> what the catalog calls it
GENRE_ALIASES: dict[str, list[str]] = {
    "rock": ["rock", "alt-rock", "hard-rock", "psych-rock", "punk-rock", "grunge", "rock-n-roll"],
    "metal": ["metal", "heavy-metal", "metalcore", "black-metal", "death-metal"],
    "indie": ["indie", "indie-pop"], "house": ["house", "deep-house", "progressive-house"],
    "electronic": ["electronic", "edm", "house", "deep-house", "progressive-house", "techno",
                   "trance", "electro", "dubstep", "drum-and-bass", "dance"],
    "lofi": ["lo-fi"], "lofihiphop": ["lo-fi"], "lofibeats": ["lo-fi"],
    "rap": ["hip-hop"], "rnb": ["r&b"], "randb": ["r&b"], "rhythmandblues": ["r&b"],
    "hindi": ["bollywood"], "filmi": ["bollywood"], "indian": ["bollywood", "indian pop",
                                                               "indian film", "punjabi"],
    "indianclassical": ["classical"], "punjabipop": ["punjabi"], "bhangra": ["punjabi"],
    "kollywood": ["indian film"], "tollywood": ["indian film"], "movie": ["soundtrack"],
    "instrumental": ["ambient", "piano", "classical", "lo-fi", "soundtrack"],
    "folk": ["folk", "singer-songwriter", "acoustic"], "world": ["latin", "afrobeat"],
}
# "Hindi pop", "Korean pop"...: the catalog has its own genre name for pop in these languages
INDIAN_POP = ["bollywood", "indian pop", "indian film", "punjabi"]
POP_IN_LANGUAGE: dict[str, list[str]] = {
    "hindi": INDIAN_POP, "punjabi": INDIAN_POP, "tamil": INDIAN_POP, "telugu": INDIAN_POP,
    "malayalam": INDIAN_POP, "korean": ["k-pop"], "japanese": ["j-pop"], "spanish": ["latin"],
    "chinese": ["mandopop", "cantopop"],
}
LANGUAGE_ALIASES = {"mandarin": "chinese", "cantonese": "chinese", "brazilian": "portuguese"}

INDIAN_LANGUAGES = {"hindi", "punjabi", "tamil", "telugu", "malayalam"}
INDIAN_GENRES = set(INDIAN_POP)

NEW_MUSIC = (2020, 9999)
OLD_MUSIC = (0, 1999)
ERA_WORDS: dict[str, tuple[int, int]] = {
    "modern": NEW_MUSIC, "recent": NEW_MUSIC, "new": NEW_MUSIC, "latest": NEW_MUSIC,
    "classic": OLD_MUSIC, "classics": OLD_MUSIC, "old": OLD_MUSIC, "retro": OLD_MUSIC,
    "vintage": OLD_MUSIC,
}

# Which filter to give up first when no song matches all of them
RELAX_ORDER = ["era", "genre", "region", "language", "artist"]

# Once the user has liked a song, likes decide between this many songs that fit the request best
LIKED_SONGS_WEIGHT = 0.25
LIKED_SONGS_POOL = 200

# How far from the requested energy and valence a song may be. The next one is used if too few match
POINT_RADII = (0.07, 0.12, 0.2, 0.35)

NUMERIC_FEATURES = ["energy", "valence", "danceability", "acousticness"]
TEXT_COLUMNS = ["album", "genre", "language", "mood_tags", "preview_url", "cover_url"]


def _norm(text: Any) -> str:
    """'A.R. Rahman' and 'AR Rahman' -> 'arrahman'."""
    return re.sub(r"\W+", "", str(text or "").lower())


def _tag(genre: str) -> str:
    return genre.replace(" ", "-")


def read_catalog_csv(path: str | Path) -> pd.DataFrame:
    """Read a catalog file. Only empty cells are missing: some songs are called "None" or "NA"."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Song catalog not found at {path}")
    return pd.read_csv(path, dtype={"id": str}, keep_default_na=False, na_values=[""])


def _era_range(era: str) -> tuple[int, int] | None:
    decade = parse_decade(era)
    return (decade, decade + 9) if decade else ERA_WORDS.get(era.lower().strip())


def _mood_targets(preferences: dict[str, Any]) -> dict[str, float] | None:
    """Audio feature targets for the requested mood, or for the activity if no mood was given."""
    for key in ("mood", "activity"):
        word = str(preferences.get(key) or "").lower().strip()
        targets = MOOD_FEATURES.get(MOOD_SYNONYMS.get(word, word))
        if targets:
            return targets
    return None


# =============================================================================
# Recommendation Engine
# =============================================================================


class RecommendationEngine:
    """
    Content-based music recommendation engine.

    Load once at application startup, then use `recommend()` for each user query.
    """

    def __init__(
        self, songs_df: pd.DataFrame, weights: dict[str, float] | None = None
    ) -> None:
        self._df = self._validate_and_clean(songs_df)
        self._weights = weights or {"content": 0.6, "mood": 0.3, "popularity": 0.1}
        self._build_index()
        self.external_provider = ExternalMusicProvider()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, dataset_path: str | Path) -> RecommendationEngine:
        """
        Load the catalog straight from a CSV file (the app itself reads the database).
        Required columns: id, title, artist. See scripts/build_catalog.py for the rest.
        """
        return cls(read_catalog_csv(dataset_path))

    @staticmethod
    def _validate_and_clean(songs: pd.DataFrame) -> pd.DataFrame:
        """Ensure all columns exist, with an empty value (NaN) where something is unknown."""
        missing = [c for c in ("id", "title", "artist") if c not in songs.columns]
        if missing:
            raise ValueError(f"Catalog is missing required columns: {missing}")

        df = songs.dropna(subset=["id", "title", "artist"]).copy()
        for column in TEXT_COLUMNS:
            if column not in df:
                df[column] = None
        df["mood_tags"] = df["mood_tags"].map(
            lambda tags: ",".join(tags) if isinstance(tags, list) else tags
        )
        for column in TEXT_COLUMNS:
            values = df[column].astype(object)
            df[column] = values.where(values.notna() & (values != ""), None)
        for column in ("genre", "language"):
            df[column] = [v.lower() if isinstance(v, str) else None for v in df[column]]
        for column in [*NUMERIC_FEATURES, "tempo", "year", "popularity"]:
            df[column] = pd.to_numeric(df[column], errors="coerce") if column in df else np.nan
        df["popularity"] = df["popularity"].fillna(0)
        return df.drop_duplicates(subset=["title", "artist"]).reset_index(drop=True)

    def _build_index(self) -> None:
        """Pre-compute everything a request needs, so each one only does array lookups."""
        df = self._df

        # Tempo on a 0-1 scale from 60 to 180 BPM
        self._tempo_norm = ((df["tempo"].fillna(120.0) - 60) / 120).clip(0, 1).to_numpy()
        self._num_features = np.column_stack(
            [df[NUMERIC_FEATURES].fillna(0.5).to_numpy(dtype=float), self._tempo_norm]
        )
        self._popularity = (df["popularity"] / 100).clip(0, 1).to_numpy(dtype=float)

        genres = df["genre"].fillna("")
        self._genres = [[g.strip() for g in value.split(",") if g.strip()] for value in genres]
        self._rows_by_genre: dict[str, list[int]] = {}
        for row, names in enumerate(self._genres):
            for name in names:
                self._rows_by_genre.setdefault(name, []).append(row)
        self._artists = [[_norm(a) for a in value.split(",")] for value in df["artist"]]
        self._artist_text = df["artist"].map(_norm)
        self._title_text = df["title"].map(_norm)
        self._base_title = df["title"].str.replace(r"[(\[].*|\s-\s.*", "", regex=True).map(_norm)
        self._rows_by_id = {song_id: row for row, song_id in enumerate(df["id"])}
        self._is_indian = (
            df["language"].isin(INDIAN_LANGUAGES).to_numpy()
            | np.array([bool(INDIAN_GENRES & set(g)) for g in self._genres], dtype=bool)
        )

        # Every genre is one word ("indian-film"), so "happy-hardcore" doesn't match a happy mood
        moods = df["mood_tags"].fillna("").str.replace(",", " ")
        text = [" ".join([*map(_tag, gs), m]) for gs, m in zip(self._genres, moods, strict=True)]
        self._tfidf = TfidfVectorizer(token_pattern=r"[^\s]+")
        try:
            self._tfidf_matrix = self._tfidf.fit_transform(text)
        except ValueError:  # no song has any tag
            self._tfidf = None

        logger.info("Built recommendation index for %d songs", len(df))

    @property
    def catalog_size(self) -> int:
        return len(self._df)

    @property
    def songs_dataframe(self) -> pd.DataFrame:
        return self._df

    # ------------------------------------------------------------------
    # Core Recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        preferences: dict[str, Any],
        n: int = 5,
        exclude_ids: list[str] | None = None,
        liked_ids: list[str] | None = None,
        use_external: bool = True,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Generate ranked recommendations from user preferences.

        Args:
            preferences: Dict from MusicPreference.model_dump()
            n: Number of recommendations to return
            exclude_ids: Song IDs to exclude (previously recommended / disliked)
            liked_ids: Song IDs the user liked in this session
            use_external: Fill up from iTunes if the catalog has too few matches
            filters: Region, language, genre or energy and valence (how the songs should sound)
                picked on the page; these override preferences

        Returns:
            Song dicts with score, reasons and `exact_match`. That is False if nothing matched
            the request and these are only the closest songs. May return fewer than n songs.
        """
        excluded = set(exclude_ids or [])
        allowed = ~self._df["id"].isin(excluded).to_numpy()

        source_row = self._find_song(preferences.get("similar_to_song"))
        if source_row is not None:
            # The named song defines the style, so ignore guesses about its genre and artist
            preferences = {**preferences, "genre": None, "artist": None}
            allowed &= (self._base_title != self._base_title[source_row]).to_numpy()
        filters = {k: v for k, v in (filters or {}).items() if v not in (None, "")}
        if "energy" in filters or "valence" in filters:
            # The point says exactly how it should feel, so ignore guesses made from the message
            guesses = ("mood", "activity", "energy_level", "tempo")
            preferences = {k: v for k, v in preferences.items() if k not in guesses}
        preferences = {**preferences, **filters}

        masks = self._masks(preferences)

        def pick() -> list[dict[str, Any]]:
            mask = np.logical_and.reduce([allowed, *masks.values()])
            rows = np.flatnonzero(self._narrow_by_feel(mask, preferences, n))
            if source_row is not None:
                scores = self._similarity_to(source_row, rows)
                if targets := _mood_targets(preferences):  # "like this one, but sadder"
                    scores = 0.6 * scores + 0.4 * self._score_mood(rows, targets)
            else:
                scores = self._score(rows, preferences, liked_ids)
            # A little randomness, so the same request doesn't always give the same songs
            scores = scores + np.random.uniform(0.0, 0.05, size=len(rows))
            per_artist = n if preferences.get("artist") else 2
            chosen = self._select(rows, scores, n, per_artist)
            return self._format(chosen, preferences, liked_ids, source_row)

        results = pick()

        # Tests set APP_ENV=test to stay offline
        if len(results) < n and use_external and os.getenv("APP_ENV") != "test":
            known = {(_norm(r["title"]), _norm(r["artist"])) for r in results}
            extra = self.external_provider.recommend(preferences, n, list(excluded)) or []
            results += [s for s in extra if (_norm(s["title"]), _norm(s["artist"])) not in known]

        exact = bool(results) and (source_row is not None or not preferences.get("similar_to_song"))
        # Give up what no song has at all first, e.g. an unknown artist but not the language
        for name in sorted(masks, key=lambda m: ((masks[m] & allowed).any(), RELAX_ORDER.index(m))):
            if results:
                break
            logger.info("No songs match %s, dropping the %s filter", preferences, name)
            del masks[name]
            results = pick()

        return [
            {**song, "rank": rank, "exact_match": exact}
            for rank, song in enumerate(results[:n], start=1)
        ]

    def find_similar(
        self,
        song_id: str,
        n: int = 5,
        exclude_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Find songs most similar to a given song by ID."""
        source_row = self._rows_by_id.get(song_id)
        if source_row is None:
            logger.warning("Song ID %s not found in catalog", song_id)
            return []

        candidates = ~self._df["id"].isin([song_id, *(exclude_ids or [])]).to_numpy()
        candidates &= (self._base_title != self._base_title[source_row]).to_numpy()
        rows = np.flatnonzero(candidates)
        chosen = self._select(rows, self._similarity_to(source_row, rows), n)
        return self._format(chosen, {}, None, source_row)

    def get_popular(self, n: int = 5, genre: str | None = None) -> list[dict[str, Any]]:
        """Return the most popular songs, optionally of one genre."""
        mask = self._genre_mask(genre) if genre else np.ones(len(self._df), bool)
        rows = np.flatnonzero(mask if mask.any() else np.ones(len(self._df), bool))
        return self._format(self._select(rows, self._popularity[rows], n), {})

    def get_song_by_id(self, song_id: str) -> dict[str, Any] | None:
        """Retrieve a single song by ID."""
        row = self._rows_by_id.get(song_id)
        return None if row is None else self._song(row)

    def search_songs(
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
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Search/filter the catalog. Returns (songs_list, total_count).
        """
        df = self._df
        mask = np.ones(len(df), bool)
        if query:
            text = query.strip().lower()
            mask &= np.logical_or.reduce([
                df[column].fillna("").str.lower().str.contains(text, regex=False).to_numpy()
                for column in ("title", "artist", "genre")
            ])
        if genre:
            mask &= self._genre_mask(genre)
        if language:
            mask &= (df["language"] == language.lower()).to_numpy()
        if min_energy is not None:
            mask &= (df["energy"] >= min_energy).to_numpy()
        if max_energy is not None:
            mask &= (df["energy"] <= max_energy).to_numpy()
        if min_year is not None:
            mask &= (df["year"] >= min_year).to_numpy()
        if max_year is not None:
            mask &= (df["year"] <= max_year).to_numpy()

        rows = np.flatnonzero(mask)
        start = (page - 1) * page_size
        return [self._song(row) for row in rows[start:start + page_size]], len(rows)

    # ------------------------------------------------------------------
    # Matching: which songs qualify
    # ------------------------------------------------------------------

    def _masks(self, preferences: dict[str, Any]) -> dict[str, np.ndarray]:
        """One mask per thing the user named. A song has to pass all of them."""
        def pref(key: str) -> str:
            value = str(preferences.get(key) or "").strip()
            return "" if value.lower() in {"any", "all", "none"} else value

        masks: dict[str, np.ndarray] = {}
        if artist := pref("artist"):
            masks["artist"] = self._artist_mask(artist)
        language = pref("language").lower()
        language = LANGUAGE_ALIASES.get(language, language)
        if language:
            masks["language"] = (self._df["language"] == language).to_numpy()
        if region := pref("region").lower():
            masks["region"] = self._is_indian if region == "india" else ~self._is_indian
        if genre := pref("genre"):
            masks["genre"] = self._genre_mask(genre)
            if _norm(genre) == "pop":
                for name in POP_IN_LANGUAGE.get(language, []):
                    masks["genre"] |= self._genre_mask(name)
        if years := _era_range(pref("era")):
            masks["era"] = self._df["year"].between(*years).to_numpy()
        return masks

    def _artist_mask(self, artist: str) -> np.ndarray:
        """Songs by an artist: the exact name if there is one, otherwise names containing it."""
        for names in ([artist], re.split(r"\s*(?:,|&|\band\b)\s*", artist)):
            wanted = {_norm(name) for name in names} - {""}
            exact = np.array([not wanted.isdisjoint(a) for a in self._artists], dtype=bool)
            if exact.any():
                return exact
        return self._artist_text.str.contains(_norm(artist), regex=False).to_numpy()

    def _genre_mask(self, genre: str) -> np.ndarray:
        """Songs of a genre, by exact name first: "pop" should not match "k-pop"."""
        wanted = genre.lower().strip()
        names = set(GENRE_ALIASES.get(_norm(wanted), [])) or {wanted}
        names |= {g for g in self._rows_by_genre if _norm(g) == _norm(wanted)}

        def mask_of(genres: set[str]) -> np.ndarray:
            mask = np.zeros(len(self._df), bool)
            for name in genres:
                mask[self._rows_by_genre.get(name, [])] = True
            return mask

        mask = mask_of(names)
        if mask.any():
            return mask
        # "indie rock" -> songs tagged both ways, "soft rock" -> rock
        words = [w for w in re.split(r"[\s/,]+", wanted) if w in self._rows_by_genre]
        return np.logical_and.reduce([mask_of({w}) for w in words]) if words else mask

    def _narrow_by_feel(
        self, mask: np.ndarray, preferences: dict[str, Any], n: int
    ) -> np.ndarray:
        """Apply the requested sound, energy and tempo levels, unless too few songs are left."""
        distance = self._distance_to_point(preferences)
        if distance is not None:
            for radius in POINT_RADII:
                narrowed = mask & (distance <= radius)
                if narrowed.sum() >= 4 * n:  # leaves room for well-known songs and variety
                    mask = narrowed
                    break
        for key, levels in (("energy_level", ENERGY_LEVEL_MAP), ("tempo", TEMPO_MAP)):
            bounds = levels.get(str(preferences.get(key) or "").lower())
            if bounds:
                column = "energy" if key == "energy_level" else "tempo"
                narrowed = mask & self._df[column].between(*bounds).to_numpy()
                if narrowed.sum() >= n:
                    mask = narrowed
        return mask

    def _distance_to_point(self, preferences: dict[str, Any]) -> np.ndarray | None:
        """Distance of every song from the requested energy and valence, None if there are none."""
        squares = [
            (self._df[key].to_numpy() - preferences[key]) ** 2
            for key in ("energy", "valence")
            if preferences.get(key) is not None
        ]
        return np.sqrt(sum(squares)) if squares else None

    def _find_song(self, name: Any) -> int | None:
        """Find a song the user named, given as "title" or "title by artist"."""
        if not name:
            return None
        title, _, artist = str(name).rpartition(" by ")
        # The whole name first: "Stand by Me" is a title
        for wanted_title, wanted_artist in ((str(name), ""), (title, artist)):
            found = (self._title_text == _norm(wanted_title)) | (
                self._base_title == _norm(wanted_title)
            )
            if wanted_artist:
                found &= self._artist_text.str.contains(_norm(wanted_artist), regex=False)
            rows = np.flatnonzero(found.to_numpy())
            if len(rows) and _norm(wanted_title):
                return int(rows[np.argmax(self._popularity[rows])])
        return None

    # ------------------------------------------------------------------
    # Scoring: which of them fit best
    # ------------------------------------------------------------------

    def _score(
        self,
        rows: np.ndarray,
        preferences: dict[str, Any],
        liked_ids: list[str] | None = None,
    ) -> np.ndarray:
        """Weighted average (0-1) of whichever scores apply to this request."""
        parts = [(self._weights["popularity"], self._popularity[rows])]
        if targets := _mood_targets(preferences):
            parts.append((self._weights["mood"], self._score_mood(rows, targets)))
        if any(preferences.get(key) for key in ("genre", "mood", "activity")):
            parts.append((self._weights["content"], self._score_content(rows, preferences)))
        total = sum(weight for weight, _ in parts)
        scores = sum(weight * score for weight, score in parts) / (total or 1.0)
        if liked_rows := self._liked_rows(liked_ids):
            # Only among the best fits: otherwise one calm favourite turns party songs into calm ones
            best = np.argsort(-scores, kind="stable")[:LIKED_SONGS_POOL]
            profile = self._num_features[liked_rows].mean(axis=0)
            bonus = np.zeros(len(rows))
            bonus[best] = LIKED_SONGS_WEIGHT * self._feature_similarity(profile, rows[best])
            scores = (scores + bonus) / (1.0 + LIKED_SONGS_WEIGHT)
        return scores

    def _score_mood(self, rows: np.ndarray, targets: dict[str, float]) -> np.ndarray:
        """1.0 for songs exactly at the mood's energy, valence and tempo."""
        energy, valence = self._num_features[rows, 0], self._num_features[rows, 1]
        distance = (
            np.abs(energy - targets["energy"])
            + np.abs(valence - targets["valence"])
            + np.abs(self._tempo_norm[rows] - targets["tempo_norm"])
        )
        return 1.0 - distance / 3.0

    def _score_content(self, rows: np.ndarray, preferences: dict[str, Any]) -> np.ndarray:
        """TF-IDF similarity between the request and each song's genre and mood tags."""
        genre = _tag(str(preferences.get("genre") or "").strip())
        words = [genre, *(str(preferences.get(k) or "") for k in ("mood", "activity"))]
        text = " ".join(filter(None, words)).lower()
        if self._tfidf is None or not text or not len(rows):
            return np.zeros(len(rows))
        return cosine_similarity(self._tfidf.transform([text]), self._tfidf_matrix[rows])[0]

    def _feature_similarity(self, profile: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """How close songs sound: 1.0 for identical audio features, falling off quickly."""
        return np.exp(-5.0 * np.abs(self._num_features[rows] - profile).mean(axis=1))

    def _similarity_to(self, source_row: int, rows: np.ndarray) -> np.ndarray:
        """Overall similarity to one song: sound first, then genre, language and popularity."""
        if not len(rows):
            return np.zeros(0)
        language = self._df["language"].fillna("").to_numpy()
        is_known = language[source_row] != ""
        same_language = (language[rows] == language[source_row]).astype(float) * is_known
        if self._tfidf is None:
            tags = np.zeros(len(rows))
        else:
            tags = cosine_similarity(self._tfidf_matrix[source_row], self._tfidf_matrix[rows])[0]
        sound = self._feature_similarity(self._num_features[source_row], rows)
        return 0.4 * sound + 0.25 * tags + 0.2 * same_language + 0.15 * self._popularity[rows]

    def _liked_rows(self, liked_ids: list[str] | None) -> list[int]:
        return [self._rows_by_id[i] for i in liked_ids or [] if i in self._rows_by_id]

    # ------------------------------------------------------------------
    # Selection & Formatting
    # ------------------------------------------------------------------

    def _select(
        self, rows: np.ndarray, scores: np.ndarray, n: int, max_per_artist: int = 2
    ) -> list[tuple[int, float]]:
        """Top-n (row, score) pairs with a limited number of songs per lead artist."""
        selected: list[tuple[int, float]] = []
        artist_counts: dict[str, int] = {}
        for i in np.argsort(-scores, kind="stable"):
            row = int(rows[i])
            artist = self._artists[row][0]
            if artist_counts.get(artist, 0) >= max_per_artist:
                continue
            artist_counts[artist] = artist_counts.get(artist, 0) + 1
            selected.append((row, float(scores[i])))
            if len(selected) >= n:
                break
        return selected

    def _song(self, row: int) -> dict[str, Any]:
        """One catalog row as plain Python values, with None for anything unknown."""
        song = self._df.iloc[row]

        def text(column: str) -> str | None:
            return None if pd.isna(song[column]) else str(song[column])

        def number(column: str) -> float | None:
            return None if pd.isna(song[column]) else float(song[column])

        return {
            "id": str(song["id"]),
            "title": str(song["title"]),
            "artist": str(song["artist"]),
            "album": text("album"),
            "genre": text("genre"),
            "language": text("language"),
            "year": None if pd.isna(song["year"]) else int(song["year"]),
            "energy": number("energy"),
            "valence": number("valence"),
            "tempo": number("tempo"),
            "danceability": number("danceability"),
            "acousticness": number("acousticness"),
            "mood_tags": [tag for tag in (text("mood_tags") or "").split(",") if tag],
            "popularity": int(song["popularity"]),
            "preview_url": text("preview_url"),
            "cover_url": text("cover_url"),
        }

    def _format(
        self,
        chosen: list[tuple[int, float]],
        preferences: dict[str, Any],
        liked_ids: list[str] | None = None,
        source_row: int | None = None,
    ) -> list[dict[str, Any]]:
        """Add score, rank and simple factual reasons, which the AI layer may rewrite."""
        liked_rows = self._liked_rows(liked_ids)
        results = []
        for rank, (row, score) in enumerate(chosen, start=1):
            song = self._song(row)
            reasons = _build_basic_reasons(song, preferences)
            if source_row is not None:
                reasons.insert(0, f"Sounds similar to {self._df['title'][source_row]}")
            if liked_rows:
                profile = self._num_features[liked_rows].mean(axis=0)
                if self._feature_similarity(profile, np.array([row]))[0] > 0.5:
                    reasons.insert(0, "Similar to songs you liked")
            results.append(
                {**song, "score": min(score, 1.0), "rank": rank, "reasons": reasons[:3]}
            )
        return results


# =============================================================================
# Helpers
# =============================================================================


def _build_basic_reasons(song: dict[str, Any], preferences: dict[str, Any]) -> list[str]:
    """Reasons that are true for this song, based only on its catalog data."""
    reasons = []
    for key in ("language", "genre"):
        wanted = str(preferences.get(key) or "").lower()
        if wanted and wanted in (song[key] or ""):
            reasons.append(f"{wanted.capitalize()} {key}")
    if _era_range(str(preferences.get("era") or "")) and song["year"]:
        reasons.append(f"Released in {song['year']}")

    energy, valence, acousticness = song["energy"], song["valence"], song["acousticness"]
    if energy is not None and energy < 0.35:
        reasons.append("Low energy, calm and relaxing")
    elif energy is not None and energy > 0.75:
        reasons.append("High energy track")
    if valence is not None and valence > 0.75:
        reasons.append("Cheerful, positive sound")
    elif valence is not None and valence < 0.25:
        reasons.append("Sad, melancholic sound")
    if acousticness is not None and acousticness > 0.7:
        reasons.append("Acoustic style")

    return reasons[:3] or ["Popular on Spotify"]
