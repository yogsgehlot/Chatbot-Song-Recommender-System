"""Feedback API — POST /api/v1/feedback"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.models.database import Recommendation, Session, Song
from app.models.schemas import ErrorResponse, FeedbackRequest, FeedbackResponse
from app.services.feedback_service import save_feedback

router = APIRouter(prefix="/feedback", tags=["Feedback"])


@router.post(
    "",
    response_model=FeedbackResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Session or song not found"},
    },
    summary="Submit feedback on a song recommendation",
    description=(
        "Like, dislike, or skip a recommended song. "
        "Feedback influences future recommendations in the same session."
    ),
)
async def submit_feedback(
    request: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    """Record user feedback for a song in a session."""
    # Validate session exists
    result = await db.execute(
        select(Session).where(Session.id == request.session_id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {request.session_id!r} not found. Start a chat first.",
        )

    # Songs found on iTunes are not in the songs table, but were recommended in this session
    is_known = await db.scalar(
        select(
            exists().where(Song.id == request.song_id)
            | exists().where(
                Recommendation.session_id == request.session_id,
                Recommendation.song_id == request.song_id,
            )
        )
    )
    if not is_known:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Song {request.song_id!r} not found",
        )

    await save_feedback(db, request.session_id, request.song_id, request.feedback_type)

    return FeedbackResponse(
        success=True,
        message=f"Feedback recorded: {request.feedback_type}",
        updated_preferences=request.feedback_type in ("like", "dislike"),
    )
