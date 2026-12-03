"""Text-to-Speech engines (Qwen3-TTS voice cloning, Kokoro ONNX, Piper, and null fallback)."""

from __future__ import annotations

import asyncio
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from voice_assistant.config import TTSConfig

logger = logging.getLogger(__name__)


def _float32_to_pcm16(samples: Any) -> bytes:
    """Convert float audio array in [-1.0, 1.0] to 16-bit signed LE PCM bytes."""
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


class TTSEngine(ABC):
    sample_rate: int = 24000

    @abstractmethod
    async def synthesize_pcm16(self, text: str) -> bytes:
        """Synthesize a single sentence into raw 16-bit signed LE mono PCM bytes."""

    async def synthesize_pcm16_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield raw PCM16 chunks incrementally (subclasses may override for true streaming)."""
        pcm = await self.synthesize_pcm16(text)
        if pcm:
            yield pcm

    async def warmup(self) -> None:  # noqa: B027
        """Optional preload hook."""


class NullTTS(TTSEngine):
    sample_rate: int = 24000

    async def synthesize_pcm16(self, text: str) -> bytes:
        return b""


def _patch_transformers_static_layer() -> None:
    """Allow StaticLayer.lazy_initialization to accept optional extra value_states arg."""
    try:
        import inspect

        from transformers.cache_utils import StaticLayer
    except ImportError:
        return

    orig = StaticLayer.lazy_initialization
    if getattr(orig, "_va_patched", False):
        return
    if len(inspect.signature(orig).parameters) == 2:

        def _compat_lazy_init(self: Any, key_states: Any, *_extra: Any) -> Any:
            return orig(self, key_states)

        _compat_lazy_init._va_patched = True  # type: ignore[attr-defined]
        StaticLayer.lazy_initialization = _compat_lazy_init  # type: ignore[method-assign]


class Qwen3TTS(TTSEngine):
    """Zero-shot voice cloning TTS powered by Qwen3-TTS (CUDA-graph accelerated when available)."""

    sample_rate: int = 24000

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._model: Any = None
        self._voice_prompt: Any = None
        self._using_faster: bool = False
        self._ref_audio_str: str = ""
        self._ref_text_str: str = ""
        self._lock = asyncio.Lock()

    def _resolve_ref_text(self) -> str:
        if self.config.qwen3_ref_text.strip():
            return self.config.qwen3_ref_text.strip()
        txt_path = Path(self.config.qwen3_ref_text_path)
        if txt_path.exists():
            return txt_path.read_text(encoding="utf-8").strip()
        return ""

    def _resolve_model_source(self) -> tuple[str, bool]:
        model_source = self.config.qwen3_model_id
        if Path(model_source).exists():
            return model_source, True
        try:
            from huggingface_hub import snapshot_download

            return snapshot_download(model_source, local_files_only=True), True
        except Exception:
            return model_source, False

    def _load_sync(self) -> tuple[Any, Any, bool]:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed. Run `uv sync --extra all-cloning`."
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

        self._ref_audio_str = str(ref_audio)
        self._ref_text_str = ref_text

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

        model_source, is_local = self._resolve_model_source()

        # Prefer faster-qwen3-tts (CUDA graphs + chunk-by-chunk streaming) on CUDA GPUs
        if device.startswith("cuda") and self.config.qwen3_use_cuda_graphs:
            try:
                from faster_qwen3_tts import FasterQwen3TTS

                logger.info(
                    "Loading FasterQwen3TTS (CUDA graphs) '%s' on %s (%s)...",
                    self.config.qwen3_model_id,
                    device,
                    dtype,
                )
                model = FasterQwen3TTS.from_pretrained(
                    model_source,
                    device=device,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    max_seq_len=self.config.qwen3_max_seq_len,
                    local_files_only=is_local,
                )
                logger.info("Precomputing voice clone prompt from %s...", ref_audio)
                voice_prompt = None
                if hasattr(model, "model") and hasattr(model.model, "create_voice_clone_prompt"):
                    voice_prompt = model.model.create_voice_clone_prompt(
                        ref_audio=str(ref_audio),
                        ref_text=ref_text or None,
                        x_vector_only_mode=self.config.qwen3_x_vector_only,
                    )
                logger.info("Capturing Qwen3-TTS CUDA graphs (one-time warmup)...")
                _patch_transformers_static_layer()
                model.warmup()
                return model, voice_prompt, True
            except ImportError:
                logger.info(
                    "faster-qwen3-tts not installed; falling back to standard qwen-tts."
                )

        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "qwen-tts is not installed. Run `uv sync --extra tts-qwen3`."
            ) from exc

        logger.info(
            "Loading standard Qwen3TTSModel '%s' on %s (%s)...",
            self.config.qwen3_model_id,
            device,
            dtype,
        )
        load_kwargs: dict[str, Any] = {
            "device_map": device,
            "dtype": dtype,
        }
        if device.startswith("cuda"):
            load_kwargs["attn_implementation"] = "sdpa"
        model = Qwen3TTSModel.from_pretrained(model_source, **load_kwargs)

        logger.info("Extracting reusable voice clone prompt from %s...", ref_audio)
        voice_prompt = model.create_voice_clone_prompt(
            ref_audio=str(ref_audio),
            ref_text=ref_text or None,
            x_vector_only_mode=self.config.qwen3_x_vector_only,
        )
        return model, voice_prompt, False

    async def _ensure_loaded(self) -> tuple[Any, Any, bool]:
        if self._model is not None:
            return self._model, self._voice_prompt, self._using_faster
        async with self._lock:
            if self._model is None:
                self._model, self._voice_prompt, self._using_faster = await asyncio.to_thread(
                    self._load_sync
                )
        return self._model, self._voice_prompt, self._using_faster

    async def warmup(self) -> None:
        await self._ensure_loaded()

    def _faster_kwargs(self, text: str, voice_prompt: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "text": text,
            "language": self.config.qwen3_language,
            "xvec_only": self.config.qwen3_x_vector_only,
            "non_streaming_mode": True,
        }
        if voice_prompt is not None:
            kwargs["voice_clone_prompt"] = voice_prompt
        else:
            kwargs["ref_audio"] = self._ref_audio_str
            kwargs["ref_text"] = self._ref_text_str
        return kwargs

    def _synth_sync(
        self,
        model: Any,
        voice_prompt: Any,
        using_faster: bool,
        text: str,
    ) -> tuple[bytes, int]:
        try:
            import torch

            ctx: Any = torch.inference_mode()
        except ImportError:
            from contextlib import nullcontext

            ctx = nullcontext()

        with ctx:
            if using_faster:
                wavs, sr = model.generate_voice_clone(**self._faster_kwargs(text, voice_prompt))
            else:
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
        model, voice_prompt, using_faster = await self._ensure_loaded()
        pcm_bytes, sr = await asyncio.to_thread(
            self._synth_sync, model, voice_prompt, using_faster, cleaned
        )
        self.sample_rate = sr
        return pcm_bytes

    async def synthesize_pcm16_stream(self, text: str) -> AsyncIterator[bytes]:
        """Stream PCM16 audio chunks as CUDA-graph decoding produces them."""
        cleaned = text.strip()
        if not cleaned:
            return

        model, voice_prompt, using_faster = await self._ensure_loaded()
        if not using_faster or not hasattr(model, "generate_voice_clone_streaming"):
            pcm = await self.synthesize_pcm16(cleaned)
            if pcm:
                yield pcm
            return

        loop = asyncio.get_running_loop()
        chunk_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop_event = threading.Event()

        def _producer() -> None:
            try:
                kwargs = self._faster_kwargs(cleaned, voice_prompt)
                kwargs["chunk_size"] = self.config.qwen3_chunk_size
                for audio_chunk, sr, _timing in model.generate_voice_clone_streaming(**kwargs):
                    if stop_event.is_set():
                        break
                    pcm = _float32_to_pcm16(audio_chunk)
                    if pcm:
                        loop.call_soon_threadsafe(chunk_q.put_nowait, ("chunk", (pcm, int(sr))))
            except Exception as exc:
                loop.call_soon_threadsafe(chunk_q.put_nowait, ("error", exc))
            finally:
                loop.call_soon_threadsafe(chunk_q.put_nowait, ("done", None))

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        try:
            while True:
                kind, payload = await chunk_q.get()
                if kind == "chunk":
                    pcm, sr = payload
                    self.sample_rate = sr
                    yield pcm
                elif kind == "error":
                    raise payload
                elif kind == "done":
                    break
        finally:
            stop_event.set()
            await asyncio.to_thread(thread.join, 5.0)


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
