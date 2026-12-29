"""
Build backend/data/songs.csv from two public datasets of real Spotify tracks.

Only needed to change or refresh the catalog: the finished songs.csv is in the repository.

Sources (download both first, they are not kept in the repository):
1. dataset.csv - genres and audio features, BSD licence
   https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
2. spotify_tracks.csv (or the .zip) - language, year and cover art, Apache 2.0 licence
   https://www.kaggle.com/datasets/gauthamvijayaraj/spotify-tracks-dataset-updated-every-week

Usage:
    python scripts/build_catalog.py path/to/dataset.csv path/to/spotify_tracks.csv

Energy, valence, tempo etc. are Spotify's measurements and are never estimated here. Language and
genre are missing from one source each, so they are filled in from the artist's other songs where
that is clear, and left empty where it is not.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

OUTPUT_PATH = Path(__file__).parent.parent / "data" / "songs.csv"

# Only empty cells are missing: there are real songs called "None" and "NA"
READ_OPTIONS = {"keep_default_na": False, "na_values": [""]}

FEATURES = ["energy", "valence", "tempo", "danceability", "acousticness", "instrumentalness"]
COLUMNS = [
    "id", "title", "artist", "album", "genre", "language", "year", "energy", "valence", "tempo",
    "danceability", "acousticness", "instrumentalness", "popularity", "mood_tags", "cover_url",
]

# Spotify popularity (0-100) a song needs. Indian songs score lower on this global scale.
MIN_POPULARITY = 30
MIN_POPULARITY_INDIAN = 10

INDIAN_LANGUAGES = {"hindi", "punjabi", "tamil", "telugu", "malayalam"}

# The sources label Punjabi songs as Hindi or Unknown
PUNJABI_ARTISTS = {
    "diljit dosanjh", "ap dhillon", "sidhu moose wala", "karan aujla", "ammy virk", "shubh",
    "guru randhawa", "harrdy sandhu", "b praak", "gurinder gill", "jassie gill", "gippy grewal",
    "satinder sartaaj", "nimrat khaira", "sharry mann", "garry sandhu", "mankirt aulakh",
    "babbu maan", "gurdas maan", "jaz dhami", "jordan sandhu", "parmish verma", "prabh gill",
    "r nait", "tegi pannu", "arjan dhillon", "amrinder gill", "amrit maan", "imran khan",
    "jasmine sandlas", "avvy sra", "ikky", "shinda kahlon", "bohemia", "dr zeus",
}

# Kaggle's "Unknown" language covers these Korean groups
KOREAN_ARTISTS = {"seventeen", "treasure", "ikon", "zerobaseone"}

# Indian artists that the genre source files under k-pop
NOT_KPOP_ARTISTS = {
    "vidyasagar", "all ok", "charan raj", "prem", "vijay prakash", "sangeetha rajeev", "adhvik",
    "siddhi ture", "shachina heggar", "bharan", "benny dayal",
}

FILM_COMPOSERS = {
    "ramin djawadi", "alan silvestri", "blake neely", "daniel pemberton", "hans zimmer",
}

GENRE_LANGUAGE = {
    "spanish": "spanish", "latino": "spanish", "latin": "spanish", "reggaeton": "spanish",
    "salsa": "spanish", "tango": "spanish", "brazil": "portuguese", "forro": "portuguese",
    "mpb": "portuguese", "pagode": "portuguese", "samba": "portuguese",
    "sertanejo": "portuguese", "k-pop": "korean", "j-pop": "japanese", "j-rock": "japanese",
    "j-idol": "japanese", "j-dance": "japanese", "anime": "japanese", "cantopop": "chinese",
    "mandopop": "chinese", "french": "french", "german": "german", "party": "german",
    "turkish": "turkish", "iranian": "persian", "romance": "russian",
    # Not "malay": it mostly holds Malayalam and Tamil singers
}

# What the source's genre labels contain, judging by their songs. None = says nothing about genre.
GENRE_NAMES: dict[str, str | None] = {
    "r-n-b": "r&b", "study": "lo-fi", "sleep": "ambient", "songwriter": "singer-songwriter",
    "latino": "latin", "spanish": "latin", "happy": "happy hardcore", "party": "schlager",
    "romance": "russian romance", "world-music": "worship", "pop-film": "bollywood",
    "indian": "indian pop", "club": "dance", "chill": None, "sad": None, "groove": None,
    # Places rather than genres
    "british": None, "swedish": None, "french": None, "german": None, "turkish": None,
    "iranian": None, "malay": None, "brazil": None,
}
# Listed first when a song has several genres; the rest keep the source's order
MAIN_GENRES = ["pop", "rock", "hip-hop", "r&b", "k-pop", "jazz", "classical", "country", "metal",
               "latin"]
GENRE_MOODS = {"chill": "chill", "sad": "sad", "study": "study", "sleep": "sleep"}

# Not useful as music recommendations
SKIPPED_GENRES = {"comedy", "children", "kids"}
NOISE_TITLE = re.compile(r"\b(?:noise|noises|sounds?|asmr|sleep aid)\b", re.IGNORECASE)
MAX_SPEECHINESS = 0.66  # Spotify: above this a track is almost certainly spoken word

# Very common words, used on all of an artist's titles together
LANGUAGE_WORDS = {
    "english": "the you my me of and to in on i i'm don't your is it for with be all we this that "
               "love like what when down up out one no never without let get go",
    "spanish": "de la el mi que tu y en un una los las por con te lo del como si se mi eres quiero",
    "portuguese": "não você meu minha do da em uma eu um pra ao dos na no voce nao",
    "french": "le les je des est et un une mon ma du dans pas moi toi pour sur l'amour",
    "german": "ich du der die das und nicht ein eine mein dein ist wir mit auf für",
    "swedish": "och att det som jag på är en för inte med av till du vi",
    "hindi": "hai hain tere tera teri mera meri mere dil pyar pyaar pyaara ishq zindagi kya nahi "
             "nahin hum tum kitna yeh aur mein jaan se ki ke ka na aaj koi",
}
# Words that settle it even in a single title
CLEAR_HINDI = re.compile(
    r"\b(?:hai|hain|tere|tera|teri|mera|meri|mere|dil|pyaa?r|pyaara|ishq|zindagi|kya|nahin?|kitna)\b",
    re.IGNORECASE,
)
NAMED_LANGUAGE = re.compile(r"\b(hindi|punjabi|tamil|telugu|malayalam)\b", re.IGNORECASE)


def artist_names(artists: str) -> list[str]:
    return [a.strip().lower() for a in re.split(r"[;,]", str(artists)) if a.strip()]


def same_song_key(title: str, first_artist: str) -> str:
    """Same key for versions of one song: 'Kesariya' and 'Kesariya (From "Brahmastra")'."""
    base = re.sub(r"[(\[].*?[)\]]|\s-\s.*$", "", str(title)).lower()
    base = re.sub(r"\W+", "", base) or str(title).lower()
    return f"{base}|{first_artist}"


def clear_majority(values: pd.Series, share: float = 0.7) -> str | None:
    counts = values.value_counts(normalize=True)
    return counts.index[0] if len(counts) and counts.iloc[0] >= share else None


def load_genre_source(path: Path) -> pd.DataFrame:
    """Hugging Face dataset: one row per track and genre, merged here into one row per track."""
    df = pd.read_csv(path, index_col=0, **READ_OPTIONS).dropna(subset=["track_name", "artists"])
    df = df[~df["track_id"].isin(df.loc[df["track_genre"].isin(SKIPPED_GENRES), "track_id"])]
    labels = df.groupby("track_id")["track_genre"].agg(lambda g: list(dict.fromkeys(g)))
    df = df.drop_duplicates("track_id").set_index("track_id", drop=False)
    return df.assign(
        labels=labels,
        artist=df["artists"].str.replace(";", ", "),
        year=pd.NA,
        source_language=None,
        cover_url=None,
    ).rename(columns={"track_name": "title", "album_name": "album"}).reset_index(drop=True)


def load_language_source(path: Path) -> pd.DataFrame:
    """Kaggle dataset: has language, year and artwork but no genre."""
    df = pd.read_csv(path, **READ_OPTIONS).drop_duplicates("track_id")
    language = df["language"].str.lower().where(df["language"] != "Unknown", None)
    return df.assign(
        labels=[[] for _ in range(len(df))],
        source_language=language,
        # 300px version of the 640px image
        cover_url=df["artwork_url"].str.replace("ab67616d0000b273", "ab67616d00001e02"),
    ).rename(columns={"track_name": "title", "artist_name": "artist", "album_name": "album"})


def guess_language_from_titles(titles: pd.Series) -> str | None:
    """Language of an artist's titles, or None unless one language clearly leads."""
    words = Counter(w for t in titles for w in re.findall(r"[^\W\d_]+(?:'\w+)?", str(t).lower()))
    scores = Counter({
        lang: sum(words[w] for w in set(common.split())) for lang, common in LANGUAGE_WORDS.items()
    })
    (best, top), (_, second) = scores.most_common(2)
    return best if top >= 2 and top >= 2 * second else None


def add_languages(df: pd.DataFrame) -> pd.DataFrame:
    labelled = df[df["source_language"].notna()]
    # dropna: pandas turns "no clear majority" (None) into NaN, which would count as an answer
    languages = labelled["source_language"]
    by_artist = languages.groupby(labelled["first_artist"]).agg(clear_majority).dropna().to_dict()
    by_album = languages.groupby(labelled["album"]).agg(clear_majority).dropna().to_dict()
    by_titles = df.groupby("first_artist")["title"].agg(guess_language_from_titles).dropna().to_dict()

    # Most common Indian language of artists who mostly record in Indian languages
    in_indian = labelled["source_language"].isin(INDIAN_LANGUAGES)
    share = in_indian.groupby(labelled["first_artist"]).mean()
    usual = labelled[in_indian].groupby("first_artist")["source_language"].agg(
        lambda s: s.value_counts().index[0]
    )
    indian_artists = usual[usual.index.isin(share[share >= 0.5].index)].to_dict()
    for artist, labels in zip(df["first_artist"], df["labels"], strict=True):
        if {"indian", "pop-film"} & set(labels) or by_titles.get(artist) == "hindi":
            indian_artists.setdefault(artist, "hindi")

    def language(row: pd.Series) -> str | None:
        artist, source = row["first_artist"], row["source_language"]
        named = NAMED_LANGUAGE.search(f"{row['title']} {row['album']}")
        if row["instrumentalness"] >= 0.85 or artist in FILM_COMPOSERS:
            return "instrumental"
        if set(row["names"]) & PUNJABI_ARTISTS:
            return "punjabi"
        if named:
            return named.group(1).lower()
        if artist in KOREAN_ARTISTS:
            return "korean"
        if artist in indian_artists and CLEAR_HINDI.search(row["title"]):
            return "hindi"
        if source:
            # Some labels are search mismatches, e.g. "English" on songs by Tamil composers
            return source if source in INDIAN_LANGUAGES else indian_artists.get(artist, source)
        from_genre = {GENRE_LANGUAGE[g] for g in row["labels"] if g in GENRE_LANGUAGE}
        if artist in NOT_KPOP_ARTISTS:
            from_genre.discard("korean")
        if artist in by_artist:
            # Artists who also sing in English, e.g. KAROL G: trust "reggaeton" for the song
            is_english = by_artist[artist] == "english" and len(from_genre) == 1
            return from_genre.pop() if is_english else by_artist[artist]
        if row["from_language_source"]:
            # Labelled "Unknown", mostly composers who work in several languages
            return by_album.get(row["album"])
        if artist in indian_artists:
            return indian_artists[artist]
        if len(from_genre) == 1 and all(g in GENRE_LANGUAGE for g in row["labels"]):
            return from_genre.pop()
        return by_titles.get(artist) or (from_genre.pop() if len(from_genre) == 1 else None)

    return df.assign(
        language=df.apply(language, axis=1), is_indian=df["first_artist"].isin(indian_artists)
    )


def add_genres_and_moods(df: pd.DataFrame) -> pd.DataFrame:
    def names(labels: list[str]) -> list[str]:
        mapped = (GENRE_NAMES.get(label, label) for label in labels)
        return list(dict.fromkeys(g for g in mapped if g))

    df = df.assign(genres=df["labels"].map(names))
    exploded = df[["first_artist", "genres"]].explode("genres").dropna()
    by_artist = exploded.groupby("first_artist")["genres"].agg(
        lambda g: list(g.value_counts().index[:2])
    ).to_dict()

    def genre(row: pd.Series) -> str | None:
        own = row["genres"] or by_artist.get(row["first_artist"], [])
        own = sorted(own, key=lambda g: MAIN_GENRES.index(g) if g in MAIN_GENRES else 99)
        language = row["language"]
        if language in INDIAN_LANGUAGES or (row["is_indian"] and language != "instrumental"):
            main = {"hindi": "bollywood", "punjabi": "punjabi"}.get(language, "indian film")
            if language == "hindi" and row["genres"] == ["indian pop"] and "(From" not in row["title"]:
                main = "indian pop"
            own = [main, *(g for g in own if g in {"hip-hop", "classical", "indie"})]
        elif row["first_artist"] in FILM_COMPOSERS:
            own = ["soundtrack"]
        elif language == "korean" and not own:
            own = ["k-pop"]
        else:
            own = [
                g for g in own
                if g not in {"bollywood", "indian pop"} and (g != "k-pop" or language == "korean")
            ]
        return ", ".join(own[:3]) or None

    moods = df["labels"].map(
        lambda labels: ",".join(GENRE_MOODS[g] for g in labels if g in GENRE_MOODS)
    )
    return df.assign(genre=df.apply(genre, axis=1), mood_tags=moods)


def build(genre_path: Path, language_path: Path) -> pd.DataFrame:
    with_genre = load_genre_source(genre_path).assign(from_language_source=False)
    with_language = load_language_source(language_path).assign(from_language_source=True)
    shared = ["track_id", "title", "artist", "album", "labels", "source_language", "year",
              "cover_url", "popularity", "speechiness", "from_language_source", *FEATURES]
    df = pd.concat([with_language[shared], with_genre[shared]], ignore_index=True)

    df = df[(df["tempo"] > 0) & (df["energy"] >= 0) & (df["speechiness"] <= MAX_SPEECHINESS)]
    df = df[~df["title"].str.contains(NOISE_TITLE, na=True)]
    df["names"] = df["artist"].map(artist_names)
    df = df[df["names"].str.len() > 0]
    df["first_artist"] = df["names"].str[0]

    # Merge copies of a song: keep the most popular one, but combine what each source knows
    df["key"] = [same_song_key(t, a) for t, a in zip(df["title"], df["first_artist"], strict=True)]
    df = df.sort_values(["popularity", "track_id"], ascending=[False, True])
    copies = df.groupby("key", sort=False)
    merged = copies.first()  # first non-empty value per column
    merged["labels"] = copies["labels"].agg(lambda lists: list(dict.fromkeys(g for genres in lists for g in genres)))
    df = merged.reset_index(drop=True).drop_duplicates("track_id").reset_index(drop=True)

    df = add_genres_and_moods(add_languages(df))
    is_indian = df["language"].isin(INDIAN_LANGUAGES) | df["is_indian"]
    df = df[df["popularity"] >= is_indian.map({True: MIN_POPULARITY_INDIAN, False: MIN_POPULARITY})]

    df = df.rename(columns={"track_id": "id"})
    df["year"] = df["year"].astype("Int64")
    df[FEATURES] = df[FEATURES].astype(float).round(3)
    return df[COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/songs.csv from the two source datasets")
    parser.add_argument("genre_dataset", type=Path, help="dataset.csv from Hugging Face")
    parser.add_argument("language_dataset", type=Path, help="spotify_tracks.csv or .zip from Kaggle")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    catalog = build(args.genre_dataset, args.language_dataset)
    catalog.to_csv(args.output, index=False, encoding="utf-8", lineterminator="\n")
    print(f"Wrote {len(catalog):,} songs to {args.output}")
    print(catalog["language"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
