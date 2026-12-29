"""Tests for turning LLM replies into plain text."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from app.ai.llm_client import BaseLLMProvider, GeminiProvider, create_llm_provider
from app.config import Settings


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Hello there", "Hello there"),
        ([{"type": "text", "text": "Hello there", "extras": {"signature": "abc"}}], "Hello there"),
        ([{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Hi"}], "Hi"),
        (["Hello ", "there"], "Hello there"),
    ],
)
def test_chat_returns_only_text(content: Any, expected: str) -> None:
    """Regression: newer models reply with content blocks, which were shown raw in the chat."""

    class FakeModel:
        def invoke(self, messages: list[Any]) -> AIMessage:
            return AIMessage(content=content)

    provider = GeminiProvider(api_key="test-key")
    provider._llm = FakeModel()
    assert provider.chat([{"role": "user", "content": "hi"}]) == expected


@pytest.mark.parametrize("name", ["gemini", "openai", "anthropic", "ollama"])
def test_every_provider_can_be_created(name: str) -> None:
    """Regression: the package for Ollama was missing, so the app stopped at startup."""
    settings = Settings(
        _env_file=None, llm_provider=name, gemini_api_key="x", openai_api_key="x", anthropic_api_key="x"
    )
    assert isinstance(create_llm_provider(settings), BaseLLMProvider)
