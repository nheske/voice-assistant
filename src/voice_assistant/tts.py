"""Text-to-Speech engines (Qwen3-TTS voice cloning, Kokoro ONNX, Piper, and null fallback)."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from voice_assistant.config import TTSConfig

logger = logging.getLogger(__name__)


def _float32_to_pcm16(samples: Any) -> bytes:
    """Convert float audio array in [-1.0, 1.0] to 16-bit signed LE PCM bytes."""
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


class TTSEngine(ABC):
    sample_rate: int = 24000

    @abstractmethod
    async def synthesize_pcm16(self, text: str) -> bytes:
        """Synthesize a single sentence into raw 16-bit signed LE mono PCM bytes."""

    async def warmup(self) -> None:  # noqa: B027
        """Optional preload hook."""


class NullTTS(TTSEngine):
    sample_rate: int = 24000

    async def synthesize_pcm16(self, text: str) -> bytes:
        return b""


class Qwen3TTS(TTSEngine):
    """Zero-shot voice cloning TTS powered by Qwen3-TTS (0.6B or 1.7B Base)."""

    sample_rate: int = 24000

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._model: Any = None
        self._voice_prompt: Any = None
        self._lock = asyncio.Lock()

    def _resolve_ref_text(self) -> str:
        if self.config.qwen3_ref_text.strip():
            return self.config.qwen3_ref_text.strip()
        txt_path = Path(self.config.qwen3_ref_text_path)
        if txt_path.exists():
            return txt_path.read_text(encoding="utf-8").strip()
        return ""

    def _load_sync(self) -> tuple[Any, Any]:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "qwen-tts is not installed. Run `uv sync --extra tts-qwen3` "
                "(see README for CUDA PyTorch setup)."
            ) from exc

        ref_audio = Path(self.config.qwen3_ref_audio)
        if not ref_audio.exists():
            raise FileNotFoundError(
                f"Voice clone reference clip not found at '{ref_audio}'. "
                "Record one with: uv run python scripts/record_voice.py"
            )

        ref_text = self._resolve_ref_text()
        if not ref_text and not self.config.qwen3_x_vector_only:
            raise ValueError(
                f"Reference transcript missing for '{ref_audio}'. Provide tts.qwen3_ref_text in "
                f"config.yaml, save it to '{self.config.qwen3_ref_text_path}', or set "
                "tts.qwen3_x_vector_only: true."
            )

        device = self.config.qwen3_device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        dtype_name = self.config.qwen3_dtype
        if dtype_name == "auto":
            if device.startswith("cuda"):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        else:
            dtype = getattr(torch, dtype_name)

        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        logger.info(
            "Loading Qwen3-TTS model '%s' on %s (%s)...",
            self.config.qwen3_model_id,
            device,
            dtype,
        )
        model_source = self.config.qwen3_model_id
        if not Path(model_source).exists():
            try:
                from huggingface_hub import snapshot_download

                model_source = snapshot_download(model_source, local_files_only=True)
            except Exception:
                model_source = self.config.qwen3_model_id

        load_kwargs: dict[str, Any] = {
            "device_map": device,
            "dtype": dtype,
        }
        if device.startswith("cuda"):
            load_kwargs["attn_implementation"] = "sdpa"
        model = Qwen3TTSModel.from_pretrained(
            model_source,
            **load_kwargs,
        )

        logger.info("Extracting reusable voice clone prompt from %s...", ref_audio)
        voice_prompt = model.create_voice_clone_prompt(
            ref_audio=str(ref_audio),
            ref_text=ref_text or None,
            x_vector_only_mode=self.config.qwen3_x_vector_only,
        )
        return model, voice_prompt

    async def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._voice_prompt is not None:
            return self._model, self._voice_prompt
        async with self._lock:
            if self._model is None or self._voice_prompt is None:
                self._model, self._voice_prompt = await asyncio.to_thread(self._load_sync)
        return self._model, self._voice_prompt

    async def warmup(self) -> None:
        await self._ensure_loaded()

    def _synth_sync(self, model: Any, voice_prompt: Any, text: str) -> tuple[bytes, int]:
        try:
            import torch

            ctx = torch.inference_mode()
        except ImportError:
            from contextlib import nullcontext

            ctx = nullcontext()

        with ctx:
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=self.config.qwen3_language,
                voice_clone_prompt=voice_prompt,
            )
        if not wavs:
            return b"", int(sr)
        return _float32_to_pcm16(wavs[0]), int(sr)

    async def synthesize_pcm16(self, text: str) -> bytes:
        cleaned = text.strip()
        if not cleaned:
            return b""
        model, voice_prompt = await self._ensure_loaded()
        pcm_bytes, sr = await asyncio.to_thread(self._synth_sync, model, voice_prompt, cleaned)
        self.sample_rate = sr
        return pcm_bytes


class KokoroTTS(TTSEngine):
    """Fast, natural local TTS powered by kokoro-onnx."""

    sample_rate: int = 24000

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._kokoro: Any = None
        self._lock = asyncio.Lock()

    def _load_sync(self) -> Any:
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise RuntimeError(
                "kokoro-onnx is not installed. Run `uv sync --extra all` (or `--extra tts-kokoro`)."
            ) from exc

        model_path = Path(self.config.kokoro_model_path)
        voices_path = Path(self.config.kokoro_voices_path)
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro model files not found at '{model_path}' and '{voices_path}'. "
                "Download them with: uv run python scripts/download_tts.py"
            )

        logger.info(
            "Loading Kokoro TTS model from %s (voice=%s)...",
            model_path,
            self.config.kokoro_voice,
        )
        return Kokoro(str(model_path), str(voices_path))

    async def _ensure_loaded(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        async with self._lock:
            if self._kokoro is None:
                self._kokoro = await asyncio.to_thread(self._load_sync)
        return self._kokoro

    async def warmup(self) -> None:
        await self._ensure_loaded()

    def _synth_sync(self, kokoro: Any, text: str) -> tuple[bytes, int]:
        samples, sr = kokoro.create(
            text,
            voice=self.config.kokoro_voice,
            speed=self.config.kokoro_speed,
            lang=self.config.kokoro_lang,
        )
        return _float32_to_pcm16(samples), int(sr)

    async def synthesize_pcm16(self, text: str) -> bytes:
        cleaned = text.strip()
        if not cleaned:
            return b""
        kokoro = await self._ensure_loaded()
        pcm_bytes, sr = await asyncio.to_thread(self._synth_sync, kokoro, cleaned)
        self.sample_rate = sr
        return pcm_bytes


class PiperTTS(TTSEngine):
    """Ultra-lightweight local TTS powered by piper-tts."""

    sample_rate: int = 22050

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._voice: Any = None
        self._lock = asyncio.Lock()

    def _load_sync(self) -> Any:
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise RuntimeError(
                "piper-tts is not installed. Run `uv sync --extra tts-piper`."
            ) from exc

        model_path = Path(self.config.piper_model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Piper model not found at '{model_path}'.")

        voice = PiperVoice.load(str(model_path))
        self.sample_rate = int(voice.config.sample_rate)
        return voice

    async def _ensure_loaded(self) -> Any:
        if self._voice is not None:
            return self._voice
        async with self._lock:
            if self._voice is None:
                self._voice = await asyncio.to_thread(self._load_sync)
        return self._voice

    async def warmup(self) -> None:
        await self._ensure_loaded()

    def _synth_sync(self, voice: Any, text: str) -> bytes:
        chunks = [bytes(chunk.audio_int16_bytes) for chunk in voice.synthesize(text)]
        return b"".join(chunks)

    async def synthesize_pcm16(self, text: str) -> bytes:
        cleaned = text.strip()
        if not cleaned:
            return b""
        voice = await self._ensure_loaded()
        return await asyncio.to_thread(self._synth_sync, voice, cleaned)


def create_tts_engine(config: TTSConfig) -> TTSEngine:
    engine = config.engine.lower()
    if engine == "none":
        return NullTTS()
    if engine == "qwen3":
        return Qwen3TTS(config)
    if engine == "kokoro":
        return KokoroTTS(config)
    if engine == "piper":
        return PiperTTS(config)
    raise ValueError(f"Unsupported TTS engine: {config.engine}")
