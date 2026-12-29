"""Saves likes and dislikes, whether they come from a button or from a chat message."""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import Feedback

logger = logging.getLogger(__name__)


async def save_feedback(db: AsyncSession, session_id: str, song_id: str, feedback_type: str) -> None:
    """Record what the user thinks of a song, replacing what they said about it before."""
    feedback = await db.scalar(
        select(Feedback).where(Feedback.session_id == session_id, Feedback.song_id == song_id)
    )
    if feedback:
        feedback.feedback_type = feedback_type
    else:
        db.add(Feedback(session_id=session_id, song_id=song_id, feedback_type=feedback_type))
    logger.info("Feedback: session=%s, song=%s, type=%s", session_id, song_id, feedback_type)
