"""
FastAPI application entry point.

Startup sequence:
1. Load settings from .env
2. Initialize database tables and load the song catalog into them
3. Build the recommendation engine from the songs in the database
4. Initialize LLM provider
5. Mount API routes
6. Serve
"""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.router import router as api_v1_router
from app.config import get_settings
from app.db.seed import load_catalog, sync_catalog
from app.db.session import close_db, get_db, get_session_factory, init_db
from app.dependencies import get_engine, initialize_dependencies
from app.models.schemas import HealthResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Application Lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown."""
    logger.info("Starting Conversational AI Music Recommender...")

    try:
        await init_db()
        async with get_session_factory()() as db:
            await sync_catalog(db, settings.dataset_path)
            songs = await load_catalog(db)
        initialize_dependencies(songs)
    except Exception as e:
        logger.critical("STARTUP FAILED: %s", e)
        raise

    logger.info("Application started successfully. Listening on %s:%d", settings.app_host, settings.app_port)
    yield  # Application is running

    # Shutdown
    logger.info("Shutting down...")
    await close_db()
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# App Instance
# ---------------------------------------------------------------------------


app = FastAPI(
    title="MusicMind — Conversational AI Music Recommender",
    description=(
        "An AI-powered music recommendation system that understands natural language. "
        "Tell it your mood, activity, or preference and get personalized song recommendations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global Exception Handler
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception on %s %s", request.method, request.url, exc_info=exc)
    # The details stay in the log: they can reveal internals such as file paths or SQL
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# Mount API routes
app.include_router(api_v1_router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(response: Response, db: AsyncSession = Depends(get_db)) -> HealthResponse:
    """Health check endpoint: 503 if the database does not answer."""
    try:
        await db.execute(text("SELECT 1"))
        is_connected = True
    except SQLAlchemyError as e:
        logger.error("Health check: database error: %s", e)
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        is_connected = False

    return HealthResponse(
        status="ok" if is_connected else "degraded",
        version="1.0.0",
        catalog_size=get_engine().catalog_size,
        llm_provider=settings.llm_provider,
        database="connected" if is_connected else "error",
    )


# ---------------------------------------------------------------------------
# Static files — serve the frontend
# ---------------------------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

# Browsers keep the files, but ask each time whether they are still current. Without this they
# may combine a new page with old styles or scripts after an update.
REVALIDATE = {"Cache-Control": "no-cache"}


class FrontendFiles(StaticFiles):
    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(REVALIDATE)
        return response


if FRONTEND_DIR.exists():
    app.mount("/static", FrontendFiles(directory=FRONTEND_DIR / "static"), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html", headers=REVALIDATE)
else:
    logger.warning("No frontend at %s, serving only the API", FRONTEND_DIR)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.is_development,
        log_level=settings.log_level.lower(),
    )
