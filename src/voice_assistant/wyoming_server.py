"""Wyoming Protocol TCP server exposing GPU STT (faster-whisper) & cloned TTS (Qwen3-TTS)
directly to Home Assistant's Assist pipeline."""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from voice_assistant import __version__
from voice_assistant.config import AppConfig
from voice_assistant.streaming import SentenceBuffer, clean_for_speech
from voice_assistant.stt import NullSTT, STTEngine
from voice_assistant.tts import NullTTS, TTSEngine

logger = logging.getLogger(__name__)

_WYOMING_AUDIO_FRAME_BYTES = 4096  # ~85 ms at 24 kHz mono PCM16


def build_wyoming_info(config: AppConfig, stt: STTEngine, tts: TTSEngine) -> Info:
    """Build the Wyoming Info advertisement for Home Assistant discovery."""
    attribution = Attribution(
        name="Local + Frontier Voice Assistant",
        url="https://github.com/nheske/voice-assistant",
    )

    asr_programs: list[AsrProgram] = []
    if not isinstance(stt, NullSTT):
        asr_programs.append(
            AsrProgram(
                name="voice-assistant-whisper",
                description="GPU faster-whisper STT with model-name vocabulary bias",
                attribution=attribution,
                installed=True,
                version=__version__,
                models=[
                    AsrModel(
                        name=config.stt.model_size,
                        description=f"faster-whisper ({config.stt.model_size})",
                        attribution=attribution,
                        installed=True,
                        version=__version__,
                        languages=[config.stt.language or "en"],
                    )
                ],
            )
        )

    tts_programs: list[TtsProgram] = []
    if not isinstance(tts, NullTTS):
        voice_name = (
            "cloned-voice" if config.tts.engine.lower() == "qwen3" else config.tts.kokoro_voice
        )
        tts_programs.append(
            TtsProgram(
                name="voice-assistant-tts",
                description=f"Streaming local TTS ({config.tts.engine})",
                attribution=attribution,
                installed=True,
                version=__version__,
                supports_synthesize_streaming=True,
                voices=[
                    TtsVoice(
                        name=voice_name,
                        description=f"{config.tts.engine} ({voice_name})",
                        attribution=attribution,
                        installed=True,
                        version=__version__,
                        languages=["en"],
                    )
                ],
            )
        )

    return Info(asr=asr_programs, tts=tts_programs)


class VoiceAssistantWyomingHandler(AsyncEventHandler):
    """Handles Wyoming STT and TTS events over a Home Assistant TCP connection."""

    def __init__(
        self,
        wyoming_info: Info,
        stt: STTEngine,
        tts: TTSEngine,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info = wyoming_info
        self.stt = stt
        self.tts = tts

        # STT turn state
        self._audio_buf = bytearray()
        self._audio_rate = 16000

        # Streaming TTS turn state
        self._is_streaming = False
        self._stream_buf: SentenceBuffer | None = None
        self._stream_audio_started = False

    async def _emit_sentence_audio(self, sentence: str, *, emit_start_once: bool) -> bool:
        """Synthesize a sentence via streaming TTS and write Wyoming AudioChunk events."""
        cleaned = clean_for_speech(sentence)
        if not cleaned:
            return False

        emitted = False
        async for pcm in self.tts.synthesize_pcm16_stream(cleaned):
            if not pcm:
                continue
            rate = self.tts.sample_rate
            if not emit_start_once or not self._stream_audio_started:
                self._stream_audio_started = True
                await self.write_event(AudioStart(rate=rate, width=2, channels=1).event())
            for offset in range(0, len(pcm), _WYOMING_AUDIO_FRAME_BYTES):
                frame = pcm[offset : offset + _WYOMING_AUDIO_FRAME_BYTES]
                await self.write_event(
                    AudioChunk(rate=rate, width=2, channels=1, audio=frame).event()
                )
            emitted = True
        return emitted

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info.event())
            return True

        # --- Speech-to-Text (ASR) ---
        if Transcribe.is_type(event.type):
            self._audio_buf.clear()
            self._audio_rate = 16000
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            self._audio_buf.clear()
            self._audio_rate = audio_start.rate
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            self._audio_rate = chunk.rate
            self._audio_buf.extend(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            pcm_bytes = bytes(self._audio_buf)
            self._audio_buf.clear()
            transcript = await self.stt.transcribe_pcm16(
                pcm_bytes,
                sample_rate=self._audio_rate,
            )
            logger.info("Wyoming STT transcript: %s", transcript)
            await self.write_event(Transcript(text=transcript).event())
            return True

        # --- Text-to-Speech (Non-streaming single request) ---
        if Synthesize.is_type(event.type):
            if self._is_streaming:
                # Home Assistant sends a compatibility Synthesize event during streaming:
                # [synthesize-start] -> [synthesize-chunk]+ -> [synthesize]? -> [synthesize-stop]
                logger.debug("Ignoring compatibility Synthesize event during streaming TTS.")
                return True
            synth = Synthesize.from_event(event)
            logger.info("Wyoming TTS request (%d chars)", len(synth.text))
            self._stream_audio_started = False
            await self._emit_sentence_audio(synth.text, emit_start_once=True)
            if not self._stream_audio_started:
                await self.write_event(
                    AudioStart(rate=self.tts.sample_rate, width=2, channels=1).event()
                )
            await self.write_event(AudioStop().event())
            return True

        # --- Text-to-Speech (Incremental LLM token streaming) ---
        if SynthesizeStart.is_type(event.type):
            self._is_streaming = True
            self._stream_buf = SentenceBuffer()
            self._stream_audio_started = False
            logger.info("Wyoming streaming TTS started")
            return True

        if SynthesizeChunk.is_type(event.type):
            if self._stream_buf is None:
                self._stream_buf = SentenceBuffer()
            chunk_evt = SynthesizeChunk.from_event(event)
            for sentence in self._stream_buf.push(chunk_evt.text):
                await self._emit_sentence_audio(sentence, emit_start_once=True)
            return True

        if SynthesizeStop.is_type(event.type):
            if self._stream_buf is not None:
                for sentence in self._stream_buf.flush():
                    await self._emit_sentence_audio(sentence, emit_start_once=True)
                self._stream_buf = None
            if self._stream_audio_started:
                await self.write_event(AudioStop().event())
            await self.write_event(SynthesizeStopped().event())
            self._is_streaming = False
            logger.info("Wyoming streaming TTS finished")
            return True

        return True


def create_wyoming_server(
    config: AppConfig,
    stt: STTEngine,
    tts: TTSEngine,
    *,
    host: str | None = None,
    port: int | None = None,
) -> tuple[AsyncTcpServer, Any]:
    """Create a configured Wyoming AsyncTcpServer and its handler factory."""
    wyoming_info = build_wyoming_info(config, stt, tts)
    server = AsyncTcpServer(
        host if host is not None else config.wyoming.host,
        port if port is not None else config.wyoming.port,
    )
    handler_factory = partial(VoiceAssistantWyomingHandler, wyoming_info, stt, tts)
    return server, handler_factory
