"""FastAPI HTTP + WebSocket voice server ("The Brain")."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from voice_assistant.config import AppConfig, load_config
from voice_assistant.router import ModelRouter, RouteInfo
from voice_assistant.stt import STTEngine, create_stt_engine
from voice_assistant.tts import TTSEngine, create_tts_engine
from voice_assistant.wyoming_server import create_wyoming_server

logger = logging.getLogger(__name__)

_AUDIO_FRAME_BYTES = 16_384  # ~340 ms at 24 kHz PCM16 mono


class ChatRequest(BaseModel):
    text: str


class ActiveModelRequest(BaseModel):
    model_id: str


class OpenAIMessage(BaseModel):
    role: str
    content: Any = ""


class OpenAIChatCompletionRequest(BaseModel):
    model: str = "voice-assistant-router"
    messages: list[OpenAIMessage] = Field(default_factory=list)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


class OllamaChatRequest(BaseModel):
    model: str = "voice-assistant-router:latest"
    messages: list[OpenAIMessage] = Field(default_factory=list)
    stream: bool = True


def _extract_last_user_text(messages: list[OpenAIMessage]) -> str:
    for msg in reversed(messages):
        if msg.role != "user":
            continue
        if isinstance(msg.content, str):
            return msg.content.strip()
        if isinstance(msg.content, list):
            parts = [
                str(part.get("text", ""))
                for part in msg.content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return " ".join(p.strip() for p in parts if p.strip()).strip()
    return ""


def create_app(
    config: AppConfig,
    *,
    config_path: str | Path | None = None,
    router: ModelRouter | None = None,
    stt: STTEngine | None = None,
    tts: TTSEngine | None = None,
    preload: bool = False,
    enable_wyoming: bool = False,
) -> FastAPI:
    """Construct the FastAPI voice server application."""
    reload_loader = (lambda: load_config(config_path)) if config_path is not None else None
    router_inst = router or ModelRouter(config, reload_loader=reload_loader)
    if router_inst._reload_loader is None and reload_loader is not None:
        router_inst._reload_loader = reload_loader
    stt_inst = stt or create_stt_engine(config.stt)
    tts_inst = tts or create_tts_engine(config.tts)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload:
            logger.info("Preloading STT and TTS engines...")
            try:
                await stt_inst.warmup()
            except Exception as exc:
                logger.warning("STT preload skipped: %s", exc)
            try:
                await tts_inst.warmup()
            except Exception as exc:
                logger.warning("TTS preload skipped: %s", exc)

        wyoming_srv = None
        if enable_wyoming and config.wyoming.enabled:
            try:
                wyoming_srv, handler_factory = create_wyoming_server(config, stt_inst, tts_inst)
                await wyoming_srv.start(handler_factory)
                logger.info(
                    "Wyoming STT+TTS server listening on %s:%d (for Home Assistant)",
                    config.wyoming.host,
                    config.wyoming.port,
                )
            except Exception as exc:
                logger.warning("Wyoming server failed to start: %s", exc)
                wyoming_srv = None

        try:
            yield
        finally:
            if wyoming_srv is not None:
                await wyoming_srv.stop()
                logger.info("Wyoming server stopped.")

    app = FastAPI(title="Voice Assistant Brain", version="0.1.0", lifespan=lifespan)
    app.state.config = config
    app.state.router = router_inst
    app.state.stt = stt_inst
    app.state.tts = tts_inst

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "active_model": router_inst.active_model_id,
            "active_model_label": router_inst.active_model.label,
            "stt_engine": config.stt.engine,
            "tts_engine": config.tts.engine,
        }

    @app.get("/models")
    async def list_models() -> dict[str, Any]:
        return {
            "active_model": router_inst.active_model_id,
            "models": router_inst.list_models_info(),
        }

    @app.post("/models/active")
    async def set_active_model(req: ActiveModelRequest) -> dict[str, Any]:
        try:
            model_cfg = router_inst.set_active_model(req.model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "active_model": router_inst.active_model_id,
            "label": model_cfg.label,
        }

    @app.post("/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        route, response = await router_inst.complete_text(req.text)
        return {
            "route": asdict(route),
            "response": response,
            "active_model": router_inst.active_model_id,
        }

    @app.post("/chat/reset")
    async def reset_chat() -> dict[str, str]:
        router_inst.reset_history()
        return {"status": "cleared"}

    @app.post("/config/reload")
    async def reload_config_endpoint() -> dict[str, Any]:
        if router_inst._reload_loader is None:
            raise HTTPException(status_code=400, detail="No config path configured for reload.")
        try:
            new_cfg = router_inst._reload_loader()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to load config: {exc}") from exc
        router_inst.reload_config(new_cfg)
        app.state.config = new_cfg
        return {
            "status": "reloaded",
            "active_model": router_inst.active_model_id,
            "models": router_inst.list_models_info(),
        }

    # --- OpenAI-compatible API for Home Assistant & external clients ---

    @app.get("/v1/models")
    async def openai_list_models() -> dict[str, Any]:
        now = int(time.time())
        entries = [
            {
                "id": "voice-assistant-router",
                "object": "model",
                "created": now,
                "owned_by": "voice-assistant",
            }
        ]
        for model_id in router_inst.config.models:
            entries.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": router_inst.config.models[model_id].provider,
                }
            )
        return {"object": "list", "data": entries}

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(req: OpenAIChatCompletionRequest) -> Any:
        user_text = _extract_last_user_text(req.messages)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:

            async def _sse_stream():
                model_label = req.model
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_label,
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                            ],
                        }
                    )
                    + "\n\n"
                )
                async for event in router_inst.stream_response(user_text):
                    if event.type == "route" and event.route is not None:
                        model_label = event.route.model_id
                    elif event.type == "delta" and event.text:
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_label,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": event.text},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                            + "\n\n"
                        )
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_label,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                    )
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        route, reply = await router_inst.complete_text(user_text)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": route.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    # --- Ollama-compatible API for Home Assistant's built-in Ollama integration (zero HACS!) ---

    @app.get("/api/version")
    async def ollama_version() -> dict[str, str]:
        return {"version": "0.12.0"}

    @app.get("/api/tags")
    async def ollama_tags() -> dict[str, Any]:
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        return {
            "models": [
                {
                    "name": "voice-assistant-router:latest",
                    "model": "voice-assistant-router:latest",
                    "modified_at": now_iso,
                    "size": 1_000_000,
                    "digest": "0" * 64,
                    "details": {
                        "parent_model": "",
                        "format": "gguf",
                        "family": "qwen",
                        "families": ["qwen"],
                        "parameter_size": "router",
                        "quantization_level": "Q4_K_M",
                    },
                }
            ]
        }

    @app.post("/api/show")
    async def ollama_show() -> dict[str, Any]:
        return {
            "modelfile": "",
            "parameters": "",
            "template": "",
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": "qwen",
                "families": ["qwen"],
                "parameter_size": "router",
                "quantization_level": "Q4_K_M",
            },
            "model_info": {
                "general.architecture": "qwen",
                "qwen.context_length": 32768,
            },
            "capabilities": ["completion"],
        }

    @app.post("/api/chat")
    async def ollama_chat(req: OllamaChatRequest) -> Any:
        user_text = _extract_last_user_text(req.messages)
        model_name = req.model or "voice-assistant-router:latest"

        if req.stream:

            async def _ndjson_stream():
                async for event in router_inst.stream_response(user_text):
                    if event.type == "delta" and event.text:
                        yield (
                            json.dumps(
                                {
                                    "model": model_name,
                                    "created_at": datetime.now(UTC)
                                    .isoformat()
                                    .replace("+00:00", "Z"),
                                    "message": {"role": "assistant", "content": event.text},
                                    "done": False,
                                }
                            )
                            + "\n"
                        )
                yield (
                    json.dumps(
                        {
                            "model": model_name,
                            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "stop",
                        }
                    )
                    + "\n"
                )

            return StreamingResponse(_ndjson_stream(), media_type="application/x-ndjson")

        _route, reply = await router_inst.complete_text(user_text)
        return {
            "model": model_name,
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "message": {"role": "assistant", "content": reply},
            "done": True,
            "done_reason": "stop",
        }

    @app.websocket("/ws/satellite/{satellite_id}")
    async def satellite_ws(websocket: WebSocket, satellite_id: str) -> None:
        await websocket.accept()
        logger.info("Satellite connected: %s", satellite_id)

        await websocket.send_json(
            {
                "type": "ready",
                "satellite_id": satellite_id,
                "active_model": router_inst.active_model_id,
                "active_model_label": router_inst.active_model.label,
                "input_sample_rate": 16000,
                "tts_engine": config.tts.engine,
            }
        )

        audio_buf = bytearray()
        audio_sample_rate = 16000
        recording = False
        ws_send_lock = asyncio.Lock()

        async def send_json_safe(payload: dict[str, Any]) -> None:
            async with ws_send_lock:
                await websocket.send_json(payload)

        async def send_bytes_safe(data: bytes) -> None:
            async with ws_send_lock:
                await websocket.send_bytes(data)

        async def run_turn(
            user_text: str,
            *,
            stt_ms: float | None = None,
            want_audio: bool = True,
        ) -> None:
            t_turn_start = time.perf_counter()
            t_first_sentence: float | None = None
            t_first_audio: float | None = None
            audio_started = False
            tts_warned = False

            tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

            async def tts_worker() -> None:
                nonlocal t_first_audio, audio_started, tts_warned
                while True:
                    sentence = await tts_queue.get()
                    if sentence is None:
                        break
                    if not want_audio:
                        continue
                    try:
                        async for pcm in tts_inst.synthesize_pcm16_stream(sentence):
                            if not pcm:
                                continue
                            if not audio_started:
                                audio_started = True
                                t_first_audio = (time.perf_counter() - t_turn_start) * 1000.0
                                await send_json_safe(
                                    {
                                        "type": "audio_response_start",
                                        "sample_rate": tts_inst.sample_rate,
                                        "channels": 1,
                                        "sample_width": 2,
                                    }
                                )
                            for offset in range(0, len(pcm), _AUDIO_FRAME_BYTES):
                                await send_bytes_safe(pcm[offset : offset + _AUDIO_FRAME_BYTES])
                    except Exception as exc:
                        logger.warning("TTS synthesis failed: %s", exc)
                        if not tts_warned:
                            tts_warned = True
                            await send_json_safe({"type": "tts_warning", "message": str(exc)})
                        continue

            worker_task = asyncio.create_task(tts_worker())
            final_route: RouteInfo | None = None
            full_text = ""

            try:
                async for event in router_inst.stream_response(user_text):
                    if event.type == "route" and event.route is not None:
                        final_route = event.route
                        await send_json_safe({"type": "route", **asdict(event.route)})
                    elif event.type == "delta":
                        await send_json_safe({"type": "response_delta", "text": event.text})
                    elif event.type == "sentence":
                        if t_first_sentence is None:
                            t_first_sentence = (time.perf_counter() - t_turn_start) * 1000.0
                        await tts_queue.put(event.text)
                    elif event.type == "done":
                        full_text = event.full_text
                        if event.route is not None:
                            final_route = event.route

                await tts_queue.put(None)
                await worker_task
            except asyncio.CancelledError:
                worker_task.cancel()
                raise

            total_ms = (time.perf_counter() - t_turn_start) * 1000.0
            timings: dict[str, float] = {"total": round(total_ms, 1)}
            if stt_ms is not None:
                timings["stt"] = round(stt_ms, 1)
            if t_first_sentence is not None:
                timings["llm_first_sentence"] = round(t_first_sentence, 1)
            if t_first_audio is not None:
                timings["tts_first_audio"] = round(t_first_audio, 1)

            model_id = final_route.model_id if final_route else router_inst.active_model_id
            await send_json_safe(
                {
                    "type": "response_end",
                    "text": full_text,
                    "model_id": model_id,
                    "active_model": router_inst.active_model_id,
                    "timings_ms": timings,
                }
            )

        active_turn: asyncio.Task[None] | None = None

        async def cancel_active_turn() -> None:
            nonlocal active_turn
            if active_turn is not None and not active_turn.done():
                active_turn.cancel()
                try:
                    await active_turn
                except asyncio.CancelledError:
                    pass
                active_turn = None

        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    if recording:
                        audio_buf.extend(msg["bytes"])
                    continue

                raw_text = msg.get("text")
                if not raw_text:
                    continue

                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    await send_json_safe({"type": "error", "message": "Invalid JSON message."})
                    continue

                msg_type = data.get("type")

                if msg_type == "interrupt":
                    await cancel_active_turn()
                    await send_json_safe({"type": "interrupted"})

                elif msg_type == "audio_start":
                    await cancel_active_turn()
                    audio_buf.clear()
                    audio_sample_rate = int(data.get("sample_rate", 16000))
                    recording = True

                elif msg_type == "audio_end":
                    recording = False
                    pcm_bytes = bytes(audio_buf)
                    audio_buf.clear()
                    want_audio = bool(data.get("want_audio", True))

                    t_stt = time.perf_counter()
                    try:
                        transcript = await stt_inst.transcribe_pcm16(
                            pcm_bytes,
                            sample_rate=audio_sample_rate,
                        )
                    except Exception as exc:
                        logger.exception("STT failed")
                        await send_json_safe({"type": "error", "message": f"STT error: {exc}"})
                        continue
                    stt_ms = (time.perf_counter() - t_stt) * 1000.0

                    await send_json_safe(
                        {
                            "type": "transcript",
                            "text": transcript,
                            "stt_ms": round(stt_ms, 1),
                        }
                    )

                    if not transcript:
                        await send_json_safe(
                            {
                                "type": "response_end",
                                "text": "",
                                "model_id": router_inst.active_model_id,
                                "active_model": router_inst.active_model_id,
                                "timings_ms": {"stt": round(stt_ms, 1)},
                            }
                        )
                        continue

                    active_turn = asyncio.create_task(
                        run_turn(transcript, stt_ms=stt_ms, want_audio=want_audio)
                    )

                elif msg_type == "text_input":
                    await cancel_active_turn()
                    text = str(data.get("text", "")).strip()
                    want_audio = bool(data.get("want_audio", True))
                    if text:
                        active_turn = asyncio.create_task(
                            run_turn(text, want_audio=want_audio)
                        )

                elif msg_type == "ping":
                    await send_json_safe({"type": "pong"})

        except WebSocketDisconnect:
            pass
        finally:
            await cancel_active_turn()
            logger.info("Satellite disconnected: %s", satellite_id)

    return app
