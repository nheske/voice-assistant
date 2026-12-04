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


def test_openai_compatible_v1_endpoints():
    app, _calls = _build_test_app()
    client = TestClient(app)

    models_res = client.get("/v1/models")
    assert models_res.status_code == 200
    ids = {item["id"] for item in models_res.json()["data"]}
    assert "voice-assistant-router" in ids
    assert "qwen-fast" in ids

    # Non-streaming completion
    res = client.post(
        "/v1/chat/completions",
        json={
            "model": "voice-assistant-router",
            "messages": [{"role": "user", "content": "Ask ChatGPT hello"}],
            "stream": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == "chatgpt"
    assert "gpt-4o-mini" in body["choices"][0]["message"]["content"]

    # Streaming SSE completion
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "voice-assistant-router",
            "messages": [{"role": "user", "content": "Switch to ChatGPT"}],
            "stream": True,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_sse = "".join(stream_res.iter_text())
    assert "Switched to ChatGPT" in raw_sse
    assert "data: [DONE]" in raw_sse


def test_ollama_compatible_endpoints_for_home_assistant():
    app, _calls = _build_test_app()
    client = TestClient(app)

    assert client.get("/api/version").status_code == 200
    tags = client.get("/api/tags").json()
    assert tags["models"][0]["name"] == "voice-assistant-router:latest"
    show = client.post("/api/show", json={"name": "voice-assistant-router:latest"}).json()
    assert "completion" in show["capabilities"]

    # Non-streaming /api/chat
    res = client.post(
        "/api/chat",
        json={
            "model": "voice-assistant-router:latest",
            "messages": [{"role": "user", "content": "Ask ChatGPT hello"}],
            "stream": False,
        },
    )
    assert res.status_code == 200
    assert res.json()["done"] is True
    assert "gpt-4o-mini" in res.json()["message"]["content"]

    # Streaming NDJSON /api/chat
    with client.stream(
        "POST",
        "/api/chat",
        json={
            "model": "voice-assistant-router:latest",
            "messages": [{"role": "user", "content": "Switch to ChatGPT"}],
            "stream": True,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_ndjson = "".join(stream_res.iter_text())
    assert "Switched to ChatGPT" in raw_ndjson
    assert '"done": true' in raw_ndjson


def test_config_hot_reload_endpoint_and_voice_command(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
conversation:
  default_model: "m1"
providers:
  ollama:
    base_url: "http://localhost:11434/v1"
    default_api_key: "ollama"
models:
  m1:
    label: "Model One"
    provider: "ollama"
    model: "qwen3.5:4b"
    aliases: ["one"]
""",
        encoding="utf-8",
    )
    from voice_assistant.config import load_config

    app = create_app(
        load_config(cfg_file),
        config_path=cfg_file,
        stt=_MockSTT(""),
        tts=_MockTTS(),
    )
    client = TestClient(app)
    assert len(client.get("/models").json()["models"]) == 1

    # Add a second model to YAML and hot-reload without restarting
    cfg_file.write_text(
        """
conversation:
  default_model: "m1"
providers:
  ollama:
    base_url: "http://localhost:11434/v1"
    default_api_key: "ollama"
models:
  m1:
    label: "Model One"
    provider: "ollama"
    model: "qwen3.5:4b"
    aliases: ["one"]
  m2:
    label: "Model Two"
    provider: "ollama"
    model: "qwen3.5:9b"
    aliases: ["two"]
""",
        encoding="utf-8",
    )
    res = client.post("/config/reload")
    assert res.status_code == 200
    assert res.json()["status"] == "reloaded"
    assert {m["id"] for m in res.json()["models"]} == {"m1", "m2"}

    # Voice command "reload config" also works via /chat
    res2 = client.post("/chat", json={"text": "Reload config"})
    assert res2.status_code == 200
    assert "reloaded with 2 models" in res2.json()["response"].lower()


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
