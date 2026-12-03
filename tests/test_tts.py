"""Tests for TTS engine factory and Qwen3-TTS voice clone wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from voice_assistant.config import TTSConfig
from voice_assistant.tts import KokoroTTS, NullTTS, Qwen3TTS, create_tts_engine


def test_create_tts_engine_factory():
    assert isinstance(create_tts_engine(TTSConfig(engine="qwen3")), Qwen3TTS)
    assert isinstance(create_tts_engine(TTSConfig(engine="kokoro")), KokoroTTS)
    assert isinstance(create_tts_engine(TTSConfig(engine="none")), NullTTS)


@pytest.mark.asyncio
async def test_qwen3_tts_uses_cached_voice_prompt(tmp_path):
    ref_wav = tmp_path / "my_voice.wav"
    ref_wav.write_bytes(b"RIFF....WAVE")
    ref_txt = tmp_path / "my_voice.txt"
    ref_txt.write_text("Hello world sample.", encoding="utf-8")

    cfg = TTSConfig(
        engine="qwen3",
        qwen3_ref_audio=str(ref_wav),
        qwen3_ref_text_path=str(ref_txt),
        qwen3_language="English",
    )
    engine = Qwen3TTS(cfg)

    calls: list[dict[str, Any]] = []

    class _FakeQwenModel:
        def generate_voice_clone(
            self,
            *,
            text: str,
            language: str,
            voice_clone_prompt: Any,
        ) -> tuple[list[np.ndarray], int]:
            calls.append({"text": text, "language": language, "prompt": voice_clone_prompt})
            return [np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)], 24000

    # Inject preloaded fake model + cached prompt directly
    engine._model = _FakeQwenModel()
    engine._voice_prompt = {"speaker": "cached_prompt"}

    pcm = await engine.synthesize_pcm16("Testing cloned speech.")
    assert engine.sample_rate == 24000
    assert len(pcm) == 4 * 2  # 4 int16 samples = 8 bytes
    assert calls == [
        {
            "text": "Testing cloned speech.",
            "language": "English",
            "prompt": {"speaker": "cached_prompt"},
        }
    ]
    assert engine._resolve_ref_text() == "Hello world sample."


@pytest.mark.asyncio
async def test_qwen3_tts_streaming_yields_multiple_chunks():
    cfg = TTSConfig(engine="qwen3", qwen3_language="English", qwen3_chunk_size=8)
    engine = Qwen3TTS(cfg)

    class _FakeFasterModel:
        def generate_voice_clone_streaming(self, **kwargs: Any):
            assert kwargs["chunk_size"] == 8
            yield np.array([0.1, -0.1], dtype=np.float32), 24000, {}
            yield np.array([0.2, -0.2, 0.3], dtype=np.float32), 24000, {}

    engine._model = _FakeFasterModel()
    engine._voice_prompt = {"speaker": "cached"}
    engine._using_faster = True

    chunks = [c async for c in engine.synthesize_pcm16_stream("Hello streaming world.")]
    assert len(chunks) == 2
    assert len(chunks[0]) == 4
    assert len(chunks[1]) == 6
    assert engine.sample_rate == 24000
