"""End-to-end HTTP and WebSocket tests for the voice server."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from tests.test_router import _FakeClient, _make_config
from voice_assistant.config import ProviderConfig
from voice_assistant.router import ModelRouter
from voice_assistant.server import create_app
from voice_assistant.stt import STTEngine
from voice_assistant.tts import TTSEngine


class _MockSTT(STTEngine):
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    async def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        assert len(pcm_bytes) > 0
        assert sample_rate == 16000
        return self.transcript


class _MockTTS(TTSEngine):
    sample_rate = 24000

    async def synthesize_pcm16(self, text: str) -> bytes:
        # Return deterministic non-empty PCM16 bytes per sentence
        return b"\x01\x00" * 64


def _build_test_app(transcript: str = "Ask ChatGPT hello there"):
    cfg = _make_config()
    calls: list[dict[str, Any]] = []

    def factory(provider_cfg: ProviderConfig, _api_key: str) -> Any:
        name = next(k for k, v in cfg.providers.items() if v is provider_cfg)
        return _FakeClient(name, calls)

    router = ModelRouter(cfg, client_factory=factory)
    app = create_app(cfg, router=router, stt=_MockSTT(transcript), tts=_MockTTS())
    return app, calls


def test_real_config_loads_cleanly():
    from voice_assistant.config import load_config

    cfg = load_config("config/config.yaml")
    assert cfg.conversation.default_model == "qwen-fast"
    assert {"qwen-fast", "qwen-smart", "chatgpt", "gemini"}.issubset(cfg.models.keys())


def test_http_endpoints():
    app, _calls = _build_test_app()
    client = TestClient(app)

    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["active_model"] == "qwen-fast"

    res = client.post("/chat", json={"text": "Switch to ChatGPT"})
    assert res.status_code == 200
    assert res.json()["active_model"] == "chatgpt"

    res = client.post("/chat", json={"text": "Hello!"})
    assert res.status_code == 200
    assert "gpt-4o-mini" in res.json()["response"]

    res = client.post("/chat/reset")
    assert res.status_code == 200
    assert res.json()["status"] == "cleared"


def test_websocket_voice_turn_streams_audio_and_text():
    app, _calls = _build_test_app("Ask ChatGPT tell me a joke")
    client = TestClient(app)

    with client.websocket_connect("/ws/satellite/test-room") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["active_model"] == "qwen-fast"

        ws.send_json({"type": "audio_start", "sample_rate": 16000})
        ws.send_bytes(b"\x00\x00" * 3200)
        ws.send_json({"type": "audio_end", "want_audio": True})

        events: list[dict[str, Any]] = []
        audio_bytes = bytearray()

        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                audio_bytes.extend(msg["bytes"])
                continue
            payload = ws._decode_json(msg["text"]) if hasattr(ws, "_decode_json") else None
            if payload is None:
                import json

                payload = json.loads(msg["text"])
            events.append(payload)
            if payload["type"] == "response_end":
                break

        types = [e["type"] for e in events]
        assert "transcript" in types
        assert "route" in types
        assert "audio_response_start" in types
        assert "response_end" in types
        assert len(audio_bytes) > 0

        route_evt = next(e for e in events if e["type"] == "route")
        assert route_evt["model_id"] == "chatgpt"
        assert route_evt["one_shot"] is True
        assert route_evt["active_model_id"] == "qwen-fast"
