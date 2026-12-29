"""Tests for chat behaviour that only shows up with a real database file or a failing LLM."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.ai.llm_client import BaseLLMProvider
from app.db.seed import sync_catalog
from app.models.database import Base, Feedback
from app.models.database import Session as UserSession
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    IntentClassification,
    MusicPreference,
    SongExplanationBatch,
)
from app.recommender.engine import RecommendationEngine
from app.services.chat_service import ChatService

DB_LOCK_TIMEOUT = 0.3


class FakeLLM(BaseLLMProvider):
    def __init__(self, delay: float = 0.0, error: str | None = None) -> None:
        self.delay, self.error, self.calls = delay, error, 0
        self.answers: dict[type[Any], dict[str, Any]] = {}
        self.prompts: dict[type[Any], str] = {}

    def _call(self) -> None:
        self.calls += 1
        time.sleep(self.delay)
        if self.error:
            raise RuntimeError(self.error)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        self._call()
        self.prompts[str] = messages[-1]["content"]
        return "Here you go!"

    def structured_output(self, messages: list[dict[str, str]], schema: type[Any]) -> Any:
        self._call()
        self.prompts[schema] = messages[-1]["content"]
        if schema in self.answers:
            return schema(**self.answers[schema])
        if schema is IntentClassification:
            return schema(intent="recommendation", confidence=1.0, reasoning="test")
        return schema()


@pytest_asyncio.fixture
async def sessions(tmp_path: Path) -> AsyncGenerator[async_sessionmaker[AsyncSession], None]:
    """A database file, because locking doesn't happen with an in-memory database."""
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'chat.db'}", connect_args={"timeout": DB_LOCK_TIMEOUT}
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


async def send(
    llm: FakeLLM, sessions: async_sessionmaker[AsyncSession], dataset: Path, session_id: str
) -> ChatResponse:
    service = ChatService(llm, RecommendationEngine.load(dataset))
    async with sessions() as db:
        response = await service.handle_message(
            ChatRequest(message="calm songs", session_id=session_id), db
        )
        await db.commit()
        return response


async def test_users_can_chat_at_the_same_time(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: the database stayed locked during LLM calls, so other users got errors."""
    llm = FakeLLM(delay=DB_LOCK_TIMEOUT)
    responses = await asyncio.gather(
        *[send(llm, sessions, sample_dataset_path, f"user-{i}") for i in range(3)]
    )
    assert [r.message for r in responses] == ["Here you go!"] * 3


async def test_a_message_makes_four_llm_calls(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: explaining songs one by one made 8 calls, longer than the page waits."""
    llm = FakeLLM()
    await send(llm, sessions, sample_dataset_path, "user")
    assert llm.calls == 4


async def test_llm_outage_is_not_reported_as_a_match(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: the bot said the songs matched even when it never understood the request."""
    llm = FakeLLM(error="404 model is no longer available")
    response = await send(llm, sessions, sample_dataset_path, "user")
    assert response.recommendations
    assert "trouble" in response.message
    assert "match your preferences" not in response.message


async def test_usage_limit_is_explained_and_keeps_preferences(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """The free Gemini tier allows 15 calls a minute, so this happens in normal use."""
    async with sessions() as db:
        db.add(UserSession(id="user", accumulated_preferences={"genre": "bollywood"}))
        await db.commit()

    llm = FakeLLM(error="429 RESOURCE_EXHAUSTED")
    response = await send(llm, sessions, sample_dataset_path, "user")
    assert "usage limit" in response.message

    async with sessions() as db:
        session = await db.get(UserSession, "user")
        assert session is not None
        assert session.accumulated_preferences == {"genre": "bollywood"}


async def test_guesses_about_a_named_song_are_not_given_as_reasons(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: "songs like X" was explained with "English language requested"."""
    llm = FakeLLM()
    llm.answers[MusicPreference] = {"similar_to_song": "Happy Pop Song", "language": "english"}
    await send(llm, sessions, sample_dataset_path, "user")
    asked_for = llm.prompts[SongExplanationBatch].split("USER PREFERENCES:")[1]
    assert "Happy Pop Song" in asked_for
    assert "english" not in asked_for


async def test_the_second_one_can_be_resolved(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: the AI was never told which songs were shown, so it could only guess."""
    async with sessions() as db:
        await sync_catalog(db, sample_dataset_path)
    llm = FakeLLM()
    shown = (await send(llm, sessions, sample_dataset_path, "user")).recommendations
    await send(llm, sessions, sample_dataset_path, "user")
    second = shown[1].song
    assert f"2. {second.title} by {second.artist}" in llm.prompts[MusicPreference]


async def saved_feedback(sessions: async_sessionmaker[AsyncSession]) -> dict[str, str]:
    async with sessions() as db:
        return {f.song_id: f.feedback_type for f in await db.scalars(select(Feedback))}


def feedback_intent(**songs: list[int]) -> dict[str, Any]:
    return {"intent": "feedback", "confidence": 1.0, "reasoning": "test", **songs}


async def test_likes_said_in_the_chat_are_saved(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: the bot said it kept track of the user's favourites, but saved nothing."""
    async with sessions() as db:
        await sync_catalog(db, sample_dataset_path)
    llm = FakeLLM()
    shown = [r.song for r in (await send(llm, sessions, sample_dataset_path, "user")).recommendations]

    llm.answers[IntentClassification] = feedback_intent(liked_songs=[2, 99], disliked_songs=[1])
    response = await send(llm, sessions, sample_dataset_path, "user")
    assert f"2. {shown[1].title} by {shown[1].artist}" in llm.prompts[IntentClassification]
    expected = {shown[1].id: "like", shown[0].id: "dislike"}
    assert response.feedback == expected
    assert await saved_feedback(sessions) == expected
    assert f"like for {shown[1].title}" in llm.prompts[str]

    llm.answers[IntentClassification] = feedback_intent(liked_songs=[1])
    await send(llm, sessions, sample_dataset_path, "user")
    assert await saved_feedback(sessions) == dict.fromkeys(expected, "like"), "changed, not saved twice"


async def test_unclear_feedback_is_not_reported_as_saved(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    llm = FakeLLM()
    llm.answers[IntentClassification] = feedback_intent(liked_songs=[1])
    response = await send(llm, sessions, sample_dataset_path, "user")  # no songs were shown yet
    assert response.feedback == {}
    assert await saved_feedback(sessions) == {}
    assert "NOTHING WAS SAVED" in llm.prompts[str]


async def test_a_new_request_forgets_the_language(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: after "Hindi songs", every later request gave Hindi songs without saying so."""
    llm = FakeLLM()

    async def language_after(intent: str, **preferences: str) -> str | None:
        llm.answers[IntentClassification] = {"intent": intent, "confidence": 1.0, "reasoning": "test"}
        llm.answers[MusicPreference] = preferences
        await send(llm, sessions, sample_dataset_path, "user")
        async with sessions() as db:
            session = await db.get(UserSession, "user")
            assert session is not None
            return (session.accumulated_preferences or {}).get("language")

    assert await language_after("recommendation", language="hindi") == "hindi"
    assert await language_after("refinement", mood="sad") == "hindi"
    assert await language_after("recommendation", mood="party") is None


async def test_liked_songs_are_not_recommended_again(
    sessions: async_sessionmaker[AsyncSession], sample_dataset_path: Path
) -> None:
    """Regression: a liked song came back with the reason "Similar to songs you liked"."""
    async with sessions() as db:
        await sync_catalog(db, sample_dataset_path)
    llm = FakeLLM()
    liked = (await send(llm, sessions, sample_dataset_path, "user")).recommendations[0].song.id
    llm.answers[IntentClassification] = feedback_intent(liked_songs=[1])
    await send(llm, sessions, sample_dataset_path, "user")
    del llm.answers[IntentClassification]
    next_songs = (await send(llm, sessions, sample_dataset_path, "user")).recommendations
    assert next_songs and liked not in [r.song.id for r in next_songs]
