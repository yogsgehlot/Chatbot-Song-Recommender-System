# MusicMind — Conversational AI Music Recommender System

[![Python Version](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful--AI-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED.svg)](https://www.docker.com/)

An end-to-end Agentic AI Music Recommendation & Chatbot system that uses FastAPI, LangGraph stateful conversation workflows, a database of 56,000+ real songs, and a hybrid content-based recommendation engine.

### Tags / Topics for GitHub
`#recommender-system` `#fastapi` `#langgraph` `#machine-learning` `#chatbot` `#vanilla-js` `#python-313` `#ai-music-assistant` `#agentic-ai` `#content-based-filtering` `#docker` `#sqlite3`

---

# Project Overview

This project evolves from a basic university song recommender into a production-grade conversational agent. It simulates a real-world cognitive music assistant capable of:

* Stateful multi-turn conversational chat
* Music preference extraction & refinement using LLMs
* A SQLite catalog of 56,000+ real Spotify tracks with measured audio features
* Free, keyless iTunes fallback for artists and eras the catalog doesn't cover
* Hybrid content-based scoring (TF-IDF + Cosine Similarity)
* Dynamic UX analysis (Valence, Danceability, Energy metrics)
* Session-based user feedback loops (Like / Dislike buttons, or "I like the second one" in the chat)
* Production-ready Docker containerization

---

# Tech Stack

## Agentic AI / NLP

* **LangGraph:** Stateful multi-turn conversation orchestrator
* **Gemini AI / OpenAI / Anthropic / Ollama (local):** Structured preference extraction
* **Pydantic v2:** Response schemas and settings validation

## Recommender & Data Processing

* **Scikit-learn:** TF-IDF & cosine similarity
* **Pandas & NumPy:** Ingest, clean, and score datasets
* **iTunes Search API:** Fallback when the catalog has too few matches

## Backend / API

* **FastAPI:** High-performance async REST API
* **SQLAlchemy 2.x:** Async database interactions (SQLite)
* **Uvicorn:** ASGI web server

## Frontend

* **Vanilla HTML5 & CSS3:** One simple page in a light and a dark theme, for desktop and phone
* **Vanilla JavaScript:** Chat, moods, filters, embedded players, state management

## Deployment / Testing

* **Docker & Docker Compose:** Containerization
* **Pytest:** Integration and unit testing suite

---

# Dataset

Recommendations come from the `songs` table in the database: 56,654 real Spotify tracks by about
22,000 artists, with Spotify's measured energy, valence, danceability, acousticness and tempo.

| Source | Provides | Licence |
|---|---|---|
| [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (Hugging Face) | Genre, audio features | BSD |
| [Spotify Tracks Dataset](https://www.kaggle.com/datasets/gauthamvijayaraj/spotify-tracks-dataset-updated-every-week) (Kaggle) | Language, year, cover art, audio features | Apache 2.0 |

`backend/scripts/build_catalog.py` cleans and merges both into `backend/data/songs.csv`. At startup
the app loads that file into the database, and does so again only when the file has changed.

**Known limits**

* Only about a quarter of the songs have a release year, because the larger source has none. Requests
  such as "90s rock" are therefore mostly answered from iTunes.
* Some songs have no language or genre. The sources contain some wrong language labels too,
  mainly for composers who work in several Indian languages.
* The catalog is a snapshot: newer releases are only found through iTunes.
* Both datasets were collected from Spotify, whose developer terms may restrict redistribution.
  Check them before using the catalog commercially.

---

# Problem Statement

Standard recommendation algorithms suffer from cold-start problems and rigid keyword search. Traditional chat interfaces do not capture nuanced user preferences or explain *why* songs were matched.

This project solves this by:
* Leveraging stateful agents to extract implicit mood, tempo, and language preferences.
* Dynamically mapping user conversational intent to acoustic metrics (Valence, Energy, Acousticness).
* Combining real-time user session likes/dislikes directly into the scoring formula.
* Generating rich LLM explanations for each recommended song.

---

# Project Structure

```bash
Chatbot-Song-Recommender-System/
│
├── backend/
│   ├── app/
│   │   ├── ai/                 # Intent classification, prompts, LangGraph workflow
│   │   ├── api/v1/             # Endpoints (chat, songs, feedback)
│   │   ├── db/                 # Database sessions, loading the song catalog
│   │   ├── models/             # SQLAlchemy ORM and Pydantic schemas
│   │   ├── recommender/        # Matching, ranking, evaluation, iTunes fallback
│   │   │   ├── engine.py
│   │   │   ├── evaluator.py
│   │   │   └── external_provider.py
│   │   ├── services/           # Business logic orchestrators
│   │   ├── config.py           # Configuration settings
│   │   └── main.py             # FastAPI App root
│   │
│   ├── data/
│   │   └── songs.csv           # Real song catalog, loaded into the database
│   │
│   ├── scripts/
│   │   ├── build_catalog.py    # Rebuilds songs.csv from the two source datasets
│   │   └── evaluate_engine.py  # Offline quality metrics
│   │
│   ├── tests/                  # Pytest unit and integration test suite
│   │   ├── integration/
│   │   └── unit/
│   │
│   ├── Dockerfile
│   └── pyproject.toml          # Dependencies
│
├── docs/
│   └── project_report.md       # Full university report compilation
│
├── frontend/
│   ├── static/
│   │   ├── css/
│   │   │   └── styles.css      # Layout, type and both themes
│   │   └── js/
│   │       └── app.js          # Chat, moods, filters and songs
│   └── index.html              # The page
│
├── docker-compose.yml
├── README.md
└── .gitignore
```

---

# Features

* **LangGraph Cognitive Flow:** Intent classification, extraction, retrieve candidates, rank, explain, and respond.
* **Real Song Database:** 56,000+ Spotify tracks. The cover plays the song in Spotify's embedded player.
* **iTunes Fallback:** Finds artists and eras the catalog doesn't cover, with covers and 30-second previews.
* **Eight Moods:** One click gives matching songs. Each mood has its own colour, and every answer takes the colour of the mood its songs sound like.
* **Adjust the Result:** "More energy", "Calmer", "Happier" and "Sadder" move on from the measured sound of the current songs.
* **Measurements at a Glance:** Average energy, happiness, danceability and acousticness of the songs in each answer.
* **Light and Dark Theme:** Follows the system until you choose one.
* **Filters:** Region (India/International), language, and genre, applied exactly rather than left to the AI.
* **Example Requests:** Clickable prompts for first-time visitors.
* **Works Offline From iTunes:** Uses only the database if iTunes is unreachable, and always during tests.
* **Rate Limit:** 10 chat messages per minute and client by default, to protect the AI quota.
* **Exploration Jitter:** Stochastic ranking diversity prevents deterministic recommendation loops.

---

# Recommender System Pipeline

```text
       User Query  +  Page Filters
           │
           ▼
    LangGraph Agent
  (Intent, Preferences)
           │
           ▼
  Song Database: match artist, language, region, genre, era
           │
           ├──► too few matches ──► iTunes API fills the rest
           │
           ▼
  Scoring (Genre/Mood TF-IDF + Audio Features + Popularity + Likes)
           │
           ▼
  Exploration Jitter, max. 2 songs per artist
           │
           ▼
  LangGraph Explanation Generator (LLM reasons)
           │
           ▼
  Answer & Song List
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/yogsgehlot/Chatbot-Song-Recommender-System
cd Chatbot-Song-Recommender-System
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux/Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

# Install Dependencies

```bash
cd backend
pip install -e ".[dev]"
```

---

# Configure Environment Variables

Create a `.env` file in the `backend/` directory:

```bash
cp .env.example .env
```

Open `.env` and fill in your keys:

```env
# LLM Configuration
GEMINI_API_KEY=your-gemini-api-key-here
```

---

# Run FastAPI Server

```bash
uvicorn app.main:app --reload --port 8000
```

Then open http://localhost:8000. The first start takes about 10 seconds longer, while the song
catalog is loaded into the database.

---

# Run Tests

```bash
pytest tests/ -v
ruff check .
```

---

# Rebuild the Song Catalog (optional)

Download `dataset.csv` and `spotify_tracks.csv` from the two sources listed under *Dataset*, then:

```bash
python scripts/build_catalog.py path/to/dataset.csv path/to/spotify_tracks.csv
```

Restart the server to load the new songs into the database.

---

# Swagger API Documentation

Open:
```text
http://127.0.0.1:8000/docs
```

---

# API Endpoints

## POST `/api/v1/chat`
Handles conversational messages, extracts preferences, and returns matched recommendations.

### Sample Request
```json
{
  "message": "Give me some high energy hip hop tracks",
  "session_id": "session-1234",
  "filters": { "region": null, "language": "english", "genre": null }
}
```

### Sample Response
```json
{
  "session_id": "session-1234",
  "message": "Here are some high-energy tracks to get you moving!",
  "intent": "recommendation",
  "recommendations": [
    {
      "song": {
        "id": "6huNf4dutXRjJyGn7f5BPS",
        "title": "Pray For Me",
        "artist": "The Weeknd, Kendrick Lamar",
        "album": "The Highlights",
        "genre": "pop",
        "language": "english",
        "year": 2021,
        "energy": 0.678,
        "valence": 0.196,
        "tempo": 100.626,
        "danceability": 0.732,
        "acousticness": 0.087,
        "mood_tags": [],
        "popularity": 75,
        "preview_url": null,
        "cover_url": "https://i.scdn.co/image/ab67616d00001e0212a76d1b13ef07188f7dfbc9"
      },
      "score": 0.942,
      "reasons": [
        "Matches high energy requests",
        "Danceable track with Kendrick Lamar"
      ],
      "rank": 1
    }
  ]
}
```

---

## POST `/api/v1/feedback`
Submits session feedback to bias future recommendations.

### Sample Request
```json
{
  "song_id": "6huNf4dutXRjJyGn7f5BPS",
  "session_id": "session-1234",
  "feedback_type": "like"
}
```

---

# Docker Setup

## Build & Run with Docker Compose

```bash
docker-compose up --build
```

---

# Future Improvements

* **Vector Search Database:** Ingesting FAISS/Milvus for hybrid embedding semantic song search.
* **Multi-User Profiles:** Persistent database schemas with OAuth2 login.
* **Audio-Wave Visualizations:** Real-time canvas representation of played music.
* **Auto-Generated Playlists:** Exporting curated recommended songs directly to users' Spotify accounts.

---

# Resume Highlights

* **Designed Stateful AI Agent:** Built multi-turn music assistant utilizing LangGraph state machines, reducing conversational failure rates by handling refinements seamlessly.
* **Built a Real Song Database:** Cleaned and merged two public datasets into 56,000+ Spotify tracks with measured audio features, with an iTunes Search API fallback for songs outside the catalog.
* **Implemented Custom Hybrid Recommender:** Formulated a content-based indexing and scoring pipeline combining TF-IDF, Cosine Similarity, and dynamic session-based liked-song weights.
* **Designed a Clear Interface:** Built a responsive page without a framework, where the measured energy and valence of the songs set the colour of each answer and drive one-click adjustments.

---

# Key Learnings

* Stateful conversational workflows (LangGraph).
* Audio feature mapping and recommendation models.
* Dynamic client-side API metric aggregation.
* Fallback and credential management practices.
* Hermetic API mock testing practices in python (`pytest`).

---

# Author

Yogesh Gehlot  
AI/ML Engineer | Backend Developer

## Connect With Me

- GitHub: [yogsgehlot](https://github.com/yogsgehlot)
- LinkedIn: [Yogesh Gehlot](https://linkedin.com/in/yogsgehlot)
- X: [@yogsgehlot](https://x.com/yogsgehlot)

---

# License

This project is for educational and portfolio purposes.
