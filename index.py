"""Entry point for Vercel: makes the backend folder importable and hands over its app."""

import os
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))

# Always set here, even if Vercel has these variables: the values in backend/.env only work on your
# own computer. On Vercel only the temporary folder is writable.
DATABASE = Path(tempfile.gettempdir()) / "music_recommender.db"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{DATABASE.as_posix()}"
os.environ["DATASET_PATH"] = str(BACKEND / "data" / "songs.csv")

from app.main import app

__all__ = ["app"]
