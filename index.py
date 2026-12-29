"""Entry point for Vercel: makes the backend folder importable and hands over its app."""

import os
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))

# On Vercel only /tmp is writable
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:////tmp/music_recommender.db")
os.environ.setdefault("DATASET_PATH", str(BACKEND / "data" / "songs.csv"))

from app.main import app

__all__ = ["app"]
