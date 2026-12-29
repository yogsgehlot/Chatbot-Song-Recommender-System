# SongMitra

**Tell it what you want to hear, and it finds real songs for you.**

### ▶ [Try it live: songmitra.vercel.app](https://songmitra.vercel.app)

The first visit can take about 15 seconds while the songs load.

SongMitra is a music chatbot. Use it online or run it on your own computer. You write something like
"calm Hindi songs for a rainy evening". It picks songs from a collection of 56,000+ real Spotify
tracks, tells you why each one fits, and lets you play them right on the page.

![SongMitra showing calm Hindi songs with a reason for each one](docs/images/songs.jpg)

**On this page:** [What you can do](#what-you-can-do) ·
[Install and start](#install-and-start) ·
[If something doesn't work](#if-something-doesnt-work) ·
[How it works](#how-it-works) ·
[Settings](#settings) ·
[For developers](#for-developers)

---

## What you can do

| You want to… | Do this |
|---|---|
| Find songs in your own words | Type a request, for example `Upbeat songs for running` |
| Get songs for a mood | Click one of the 8 moods: Calm, Happy, Sad, Romantic, Energetic, Party, Workout or Study |
| Find songs like one you know | Type `Songs like Blinding Lights`, or click **Similar** next to a song |
| Play a song | Click its cover |
| Change the result a little | Click **More energy**, **Calmer**, **Happier** or **Sadder** below the songs |
| Teach it your taste | Click **Like** or **Dislike**, or write `I like the second one` |
| Only see certain songs | Set **Region**, **Language** or **Genre** under *Filter songs* |
| Start over | Click **New chat** |

The page has a light and a dark theme and also works on a phone-sized screen.

![The start page with moods, filters and example requests](docs/images/start-page.jpg)

---

## Install and start

### 1. Get these three things

- **Python 3.11 or newer** from [python.org](https://www.python.org/downloads/)
- **Git** from [git-scm.com](https://git-scm.com/downloads)
- **A Gemini API key**, which is free, from [Google AI Studio](https://aistudio.google.com/app/apikey).
  It lets the app use Google's AI to understand your messages. You can also use
  [another AI service](#use-a-different-ai-service).

### 2. Download and install the app

Open a terminal (on Windows: PowerShell) and run these lines one after the other.

**Windows**

```powershell
git clone https://github.com/yogsgehlot/Chatbot-Song-Recommender-System
cd Chatbot-Song-Recommender-System
python -m venv .venv
cd backend
..\.venv\Scripts\python -m pip install -e .
copy .env.example .env
```

**Mac or Linux**

```bash
git clone https://github.com/yogsgehlot/Chatbot-Song-Recommender-System
cd Chatbot-Song-Recommender-System
python3 -m venv .venv
cd backend
../.venv/bin/python -m pip install -e .
cp .env.example .env
```

### 3. Add your key

Open the new file `backend/.env` in a text editor. Replace the text after `GEMINI_API_KEY=` with
your key and save the file:

```env
GEMINI_API_KEY=paste-your-key-here
```

Keep this file to yourself. Git ignores it, so your key is not uploaded.

### 4. Start the app

Run this in the `backend` folder:

**Windows**

```powershell
..\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

**Mac or Linux**

```bash
../.venv/bin/python -m uvicorn app.main:app --port 8000
```

Wait until you see `Application startup complete`, then open **http://localhost:8000** in your
browser. The first start takes a little longer, because the songs are loaded into the database.

To stop the app, press `Ctrl + C` in the terminal. Next time you only need step 4.

---

## If something doesn't work

| What you see | What to do |
|---|---|
| `python` is not recognized | Install Python again and tick **Add python.exe to PATH** |
| "I've reached the AI service's usage limit" | Wait a minute. The free Gemini plan allows only a few requests per minute |
| "Sorry, I had trouble working out exactly what you wanted" | The AI didn't answer. Check your key in `backend/.env`, restart the app and try again |
| "You're sending messages very quickly" | Wait the number of seconds shown. The app allows 10 messages per minute |
| "Offline: the server is not answering" | The app isn't running. Do step 4 again |
| The port 8000 is already in use | Start with `--port 8001` instead and open http://localhost:8001 |

---

## How it works

1. **You ask.** You write a message or click a mood.
2. **The AI reads it.** It works out what you mean: mood, language, genre, artist, activity or a
   song you named. Filters you set on the page count more than the AI's guesses.
3. **The app searches its songs.** The songs come from the database, never from the AI, so it can't
   invent any. If too few songs match, Apple's iTunes search fills the gaps. If nothing fits
   everything you asked for, the app says so and shows the closest songs.
4. **The best ones are picked.** Each song is scored by how well its mood, sound and genre fit and
   how popular it is. Your likes decide between songs that fit about equally well.
5. **The AI explains the choice.** You get 5 songs, each with short reasons.

Your messages are sent to the AI service you chose. If you run the app yourself, it keeps your chats
and likes only in a database file on your computer. The live site stores them on its server, but only
for a short time, so it can forget an older chat.

### Where the songs come from

The collection has 56,654 real Spotify tracks by about 22,000 artists. For each song, Spotify
measured things like energy, happiness, danceability and tempo.

| Source | What it adds | Licence |
|---|---|---|
| [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (Hugging Face) | Genre, sound measurements | BSD |
| [Spotify Tracks Dataset](https://www.kaggle.com/datasets/gauthamvijayaraj/spotify-tracks-dataset-updated-every-week) (Kaggle) | Language, year, cover pictures, sound measurements | Apache 2.0 |

**Good to know**

- Only about a quarter of the songs have a release year. Requests like "90s rock" are therefore
  mostly answered from iTunes.
- Some songs have no language or genre, and some language labels are wrong.
- The collection doesn't grow by itself. Newer songs are only found through iTunes.
- Both sources were collected from Spotify, whose terms may restrict sharing the data. Check them
  before you use the songs commercially.

---

## Settings

All settings are in `backend/.env`. Restart the app after a change.

| Setting | What it does | Default |
|---|---|---|
| `LLM_PROVIDER` | Which AI service to use | `gemini` |
| `DEFAULT_RECOMMENDATION_COUNT` | How many songs you get per answer (1 to 20) | `5` |
| `CHAT_RATE_LIMIT_PER_MINUTE` | How many messages are allowed per minute (`0` = no limit) | `10` |

### Use a different AI service

| Service | Set `LLM_PROVIDER` to | Also fill in |
|---|---|---|
| Google Gemini | `gemini` | `GEMINI_API_KEY` |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` |
| Ollama, which runs on your own computer and needs no key | `ollama` | `OLLAMA_MODEL`, the model you downloaded |

### Start with Docker instead

With [Docker](https://www.docker.com/products/docker-desktop/) you don't need Python. Docker must be
running. Download the app and create the settings file. On Mac or Linux, write
`cp backend/.env.example backend/.env` as the last line:

```powershell
git clone https://github.com/yogsgehlot/Chatbot-Song-Recommender-System
cd Chatbot-Song-Recommender-System
copy backend\.env.example backend\.env
```

Put your key into `backend/.env` as in [step 3](#3-add-your-key), then start the app:

```bash
docker compose up --build
```

The first start downloads what it needs, which takes a few minutes. Wait until you see
`Application startup complete`, then open **http://localhost:8000**.

- **Stop:** press `Ctrl + C`. Your chats and likes are kept.
- **Start again:** run `docker compose up`.
- **Remove it, including your chats:** run `docker compose down --volumes --rmi local`.

---

## For developers

### Built with

| Part | Technology |
|---|---|
| Web page | HTML, CSS and JavaScript, without a framework |
| Server | FastAPI, Uvicorn |
| Conversation | LangGraph, LangChain |
| Song search and ranking | scikit-learn (TF-IDF, cosine similarity), pandas, NumPy |
| Database | SQLite with SQLAlchemy |
| Tests | pytest, ruff, GitHub Actions |

### Folders

```text
├── frontend/             The web page
├── backend/
│   ├── app/
│   │   ├── ai/           Understands messages and writes answers
│   │   ├── recommender/  Finds and ranks songs, asks iTunes if needed
│   │   ├── services/     Connects chat, songs and feedback
│   │   ├── api/          Web addresses the page talks to
│   │   ├── db/           Database and loading the songs
│   │   └── models/       Database tables and data formats
│   ├── data/songs.csv    The song collection
│   ├── scripts/          Rebuild the collection, measure quality
│   └── tests/            Automatic tests
├── docs/                 Project report and pictures
└── legacy/               First version of the project, no longer used
```

### Run the tests

In the `backend` folder. On Mac or Linux, write `../.venv/bin/python` instead of
`..\.venv\Scripts\python`:

```powershell
..\.venv\Scripts\python -m pip install -e ".[dev]"
..\.venv\Scripts\python -m pytest tests
..\.venv\Scripts\python -m ruff check .
```

The tests need no API key and no internet connection.

### API

While the app is running, http://localhost:8000/docs lists every address and lets you try it.

| Address | What it does |
|---|---|
| `POST /api/v1/chat` | Send a message, get an answer with songs |
| `POST /api/v1/feedback` | Save a like or dislike |
| `GET /api/v1/songs` | Search the songs |
| `GET /api/v1/songs/{song_id}` | Details of one song |
| `GET /api/v1/songs/{song_id}/similar` | Songs that sound similar |
| `GET /api/v1/songs/discover/popular` | Popular songs |
| `GET /health` | Shows whether the app is working |

Example for `POST /api/v1/chat`:

```json
{
  "message": "Give me some high energy hip hop tracks",
  "session_id": "session-1234",
  "filters": { "language": "english" }
}
```

The answer, shortened:

```json
{
  "session_id": "session-1234",
  "message": "Here are some high-energy tracks to get you moving!",
  "intent": "recommendation",
  "recommendations": [
    {
      "rank": 1,
      "score": 0.942,
      "reasons": ["Matches high energy requests", "Danceable track with Kendrick Lamar"],
      "song": { "id": "6huNf4dutXRjJyGn7f5BPS", "title": "Pray For Me", "artist": "The Weeknd, Kendrick Lamar" }
    }
  ]
}
```

### Rebuild the song collection

You only need this if you want to change the songs. Download `dataset.csv` and `spotify_tracks.csv`
from the [two sources](#where-the-songs-come-from), run this in the `backend` folder and restart
the app:

```powershell
..\.venv\Scripts\python scripts\build_catalog.py path\to\dataset.csv path\to\spotify_tracks.csv
```

---

## About this project

It started as a simple song recommender for university and grew into a full application. The
[project report](docs/project_report.md) has the background. It shows:

- **A chatbot that remembers the conversation**, so "make it calmer" or "like the second one" work
- **A custom recommender** that combines text similarity, measured sound, popularity and likes
- **A cleaned song database** merged from two public sources, with iTunes for what is missing
- **A clear page without a framework**, in a light and a dark theme

**Ideas for later:** user accounts, saving a list as a Spotify playlist, and search by meaning
instead of keywords.

---

## Author

**Yogesh Gehlot**, AI/ML Engineer and Backend Developer

[GitHub](https://github.com/yogsgehlot) ·
[LinkedIn](https://linkedin.com/in/yogsgehlot) ·
[X](https://x.com/yogsgehlot)

## License

This project is for educational and portfolio purposes.
