"""Simple in-memory rate limit, so one client can't use up the AI provider's quota."""

from __future__ import annotations

import time
from collections import deque

from fastapi import HTTPException, Request, status

from app.config import get_settings

WINDOW_SECONDS = 60
MAX_TRACKED_CLIENTS = 10_000

_recent_requests: dict[str, deque[float]] = {}


async def limit_chat_requests(request: Request) -> None:
    """FastAPI dependency: answer 429 when a client sends too many chat messages per minute."""
    limit = get_settings().chat_rate_limit_per_minute
    if not limit:
        return

    now = time.monotonic()
    if len(_recent_requests) > MAX_TRACKED_CLIENTS:
        for client in [c for c, times in _recent_requests.items() if now - times[-1] > WINDOW_SECONDS]:
            del _recent_requests[client]

    times = _recent_requests.setdefault(request.client.host if request.client else "", deque())
    while times and now - times[0] > WINDOW_SECONDS:
        times.popleft()
    if len(times) >= limit:
        wait = int(WINDOW_SECONDS - (now - times[0])) + 1
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"You're sending messages very quickly. Please wait {wait} seconds and try again.",
            headers={"Retry-After": str(wait)},
        )
    times.append(now)
