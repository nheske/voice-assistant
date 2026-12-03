"""Tests for ModelRouter shared conversation history and provider switching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from voice_assistant.config import (
    AppConfig,
    ConversationConfig,
    ModelConfig,
    ProviderConfig,
)
from voice_assistant.router import ModelRouter


@dataclass
class _FakeDelta:
    content: str | None


@dataclass
class _FakeChoice:
    delta: _FakeDelta


@dataclass
class _FakeChunk:
    choices: list[_FakeChoice]


class _FakeCompletions:
    def __init__(self, provider_name: str, recorder: list[dict[str, Any]]) -> None:
        self.provider_name = provider_name
        self.recorder = recorder

    async def create(self, **kwargs: Any):
        self.recorder.append({"provider": self.provider_name, **kwargs})
        reply = f"Reply from {kwargs['model']}. Ready for more."

        async def _gen():
            for word in reply.split(" "):
                yield _FakeChunk(choices=[_FakeChoice(delta=_FakeDelta(content=word + " "))])

        return _gen()


class _FakeClient:
    def __init__(self, provider_name: str, recorder: list[dict[str, Any]]) -> None:
        self.chat = type("Chat", (), {"completions": _FakeCompletions(provider_name, recorder)})()


def _make_config() -> AppConfig:
    return AppConfig(
        conversation=ConversationConfig(default_model="qwen-fast", max_history_messages=10),
        providers={
            "ollama": ProviderConfig(
                base_url="http://localhost:11434/v1",
                default_api_key="ollama",
            ),
            "openai": ProviderConfig(
                base_url="https://api.openai.com/v1",
                default_api_key="test-openai",
            ),
            "gemini": ProviderConfig(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
        },
        models={
            "qwen-fast": ModelConfig(
                label="Local Qwen Fast",
                provider="ollama",
                model="qwen2.5:7b",
                aliases=["local", "qwen"],
            ),
            "chatgpt": ModelConfig(
                label="ChatGPT",
                provider="openai",
                model="gpt-4o-mini",
                aliases=["chatgpt", "gpt"],
            ),
            "gemini": ModelConfig(
                label="Gemini",
                provider="gemini",
                model="gemini-2.5-flash",
                aliases=["gemini"],
            ),
        },
    )


@pytest.mark.asyncio
async def test_shared_history_across_one_shot_and_switch():
    calls: list[dict[str, Any]] = []
    cfg = _make_config()

    def factory(provider_cfg: ProviderConfig, _api_key: str) -> Any:
        name = next(k for k, v in cfg.providers.items() if v is provider_cfg)
        return _FakeClient(name, calls)

    router = ModelRouter(cfg, client_factory=factory)

    # 1. Default local turn
    route1, text1 = await router.complete_text("My name is Norm.")
    assert route1.model_id == "qwen-fast"
    assert route1.active_model_id == "qwen-fast"
    assert "qwen2.5:7b" in text1

    # 2. One-shot to ChatGPT keeps active model as qwen-fast AND includes prior history
    route2, text2 = await router.complete_text("Ask ChatGPT what is my name?")
    assert route2.model_id == "chatgpt"
    assert route2.one_shot is True
    assert router.active_model_id == "qwen-fast"
    assert "gpt-4o-mini" in text2
    sent_messages = calls[-1]["messages"]
    assert any(m["role"] == "user" and "My name is Norm." in m["content"] for m in sent_messages)

    # 3. Persistent switch without prompt does not call LLM
    prev_calls = len(calls)
    route3, text3 = await router.complete_text("Switch to ChatGPT")
    assert route3.switched is True
    assert router.active_model_id == "chatgpt"
    assert "Switched to ChatGPT" in text3
    assert len(calls) == prev_calls

    # 4. Subsequent normal turn uses ChatGPT with full shared history
    route4, _ = await router.complete_text("Summarize what we talked about.")
    assert route4.model_id == "chatgpt"
    assert len(calls[-1]["messages"]) == 1 + 4 + 1  # system + 2 prior turns (4 msgs) + new user msg


@pytest.mark.asyncio
async def test_missing_api_key_returns_friendly_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = _make_config()
    cfg.providers["gemini"].api_key_env = "GEMINI_API_KEY"
    router = ModelRouter(cfg)

    route, text = await router.complete_text("Ask Gemini what time is it?")
    assert route.model_id == "gemini"
    assert "GEMINI_API_KEY" in text
