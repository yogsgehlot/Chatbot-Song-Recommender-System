# Build from the repository root so the frontend is included:
#   docker build -f backend/Dockerfile .
FROM python:3.11-slim

WORKDIR /app/backend

# curl is for the health check
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies. The placeholder package lets this layer stay cached
# when only application code changes.
COPY backend/pyproject.toml .
RUN mkdir app && touch app/__init__.py \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e .

# Copy application code (the backend serves ../frontend)
COPY backend/ .
COPY frontend/ /app/frontend/

# The app runs without admin rights and can only write to the database folder. That is a folder of
# its own, so a volume there doesn't hide data/songs.csv
RUN useradd --system --no-create-home appuser \
    && mkdir -p /app/db && chown appuser /app/db
ENV DATABASE_URL=sqlite+aiosqlite:////app/db/music_recommender.db \
    PYTHONDONTWRITEBYTECODE=1
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
