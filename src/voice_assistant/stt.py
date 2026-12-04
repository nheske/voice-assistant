"""Speech-to-Text engines (faster-whisper + null fallback)."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from voice_assistant.config import STTConfig

logger = logging.getLogger(__name__)


class STTEngine(ABC):
    @abstractmethod
    async def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe raw 16-bit signed little-endian mono PCM audio."""

    async def warmup(self) -> None:  # noqa: B027
        """Optional preload hook."""


class NullSTT(STTEngine):
    async def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        return ""


def pcm16_to_float32_16k(pcm_bytes: bytes, sample_rate: int) -> np.ndarray:
    """Convert raw PCM16 mono bytes to a 16 kHz float32 numpy array in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)

    # Ensure even byte count
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    audio = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0

    if sample_rate != 16000 and audio.size > 1:
        target_len = max(1, round(audio.size * 16000 / sample_rate))
        x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio


class FasterWhisperSTT(STTEngine):
    """Low-latency local STT powered by faster-whisper (CTranslate2)."""

    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._model: Any = None
        self._lock = asyncio.Lock()

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        device = self.config.device
        compute_type = self.config.compute_type

        if device == "auto":
            try:
                import ctranslate2

                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"

        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        return device, compute_type

    def _load_model_sync(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run `uv sync --extra all` (or `--extra stt`)."
            ) from exc

        device, compute_type = self._resolve_device_and_compute()
        logger.info(
            "Loading faster-whisper model '%s' on %s (%s)...",
            self.config.model_size,
            device,
            compute_type,
        )
        return WhisperModel(
            self.config.model_size,
            device=device,
            compute_type=compute_type,
        )

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load_model_sync)
        return self._model

    async def warmup(self) -> None:
        await self._ensure_model()

    def _transcribe_sync(self, model: Any, audio: np.ndarray) -> str:
        segments, _info = model.transcribe(
            audio,
            language=self.config.language,
            vad_filter=self.config.vad_filter,
            beam_size=self.config.beam_size,
            initial_prompt=self.config.initial_prompt or None,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    async def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        audio = pcm16_to_float32_16k(pcm_bytes, sample_rate)
        if audio.size < 1600:  # < 100 ms
            return ""
        model = await self._ensure_model()
        return await asyncio.to_thread(self._transcribe_sync, model, audio)


def create_stt_engine(config: STTConfig) -> STTEngine:
    engine = config.engine.lower()
    if engine == "none":
        return NullSTT()
    if engine == "faster-whisper":
        return FasterWhisperSTT(config)
    raise ValueError(f"Unsupported STT engine: {config.engine}")
