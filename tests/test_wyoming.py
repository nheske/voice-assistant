"""End-to-end TCP tests for the Wyoming STT + TTS server."""

from __future__ import annotations

import asyncio

import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from tests.test_router import _make_config
from tests.test_server import _MockSTT, _MockTTS
from voice_assistant.wyoming_server import create_wyoming_server


@pytest.mark.asyncio
async def test_wyoming_describe_stt_tts_and_streaming():
    cfg = _make_config()
    stt = _MockSTT("Switch to Qwen smart")
    tts = _MockTTS()

    server, handler_factory = create_wyoming_server(cfg, stt, tts, host="127.0.0.1", port=0)
    await server.start(handler_factory)
    assert server._server is not None
    port = server._server.sockets[0].getsockname()[1]

    try:
        async with AsyncTcpClient("127.0.0.1", port) as client:
            # 1. Describe -> Info advertising both ASR and streaming TTS
            await client.write_event(Describe().event())
            evt = await client.read_event()
            assert evt is not None and Info.is_type(evt.type)
            info = Info.from_event(evt)
            assert len(info.asr) == 1
            assert len(info.tts) == 1
            assert info.tts[0].supports_synthesize_streaming is True

            # 2. STT: Transcribe -> AudioStart/Chunk/Stop -> Transcript
            await client.write_event(Transcribe(language="en").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            await client.write_event(
                AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x00" * 1600).event()
            )
            await client.write_event(AudioStop().event())

            evt = await client.read_event()
            assert evt is not None and Transcript.is_type(evt.type)
            assert Transcript.from_event(evt).text == "Switch to Qwen smart"

            # 3. Non-streaming TTS: Synthesize -> AudioStart -> AudioChunk(s) -> AudioStop
            await client.write_event(Synthesize(text="Switched to Local Qwen Smart.").event())
            audio_bytes = bytearray()
            saw_start = False
            while True:
                evt = await client.read_event()
                assert evt is not None
                if AudioStart.is_type(evt.type):
                    saw_start = True
                    assert AudioStart.from_event(evt).rate == 24000
                elif AudioChunk.is_type(evt.type):
                    audio_bytes.extend(AudioChunk.from_event(evt).audio)
                elif AudioStop.is_type(evt.type):
                    break
            assert saw_start and len(audio_bytes) > 0

            # 4. Streaming TTS: Home Assistant sends a compatibility Synthesize before Stop
            await client.write_event(SynthesizeStart().event())
            await client.write_event(SynthesizeChunk(text="The capital of Peru is Lima.").event())
            await client.write_event(Synthesize(text="The capital of Peru is Lima.").event())
            await client.write_event(SynthesizeStop().event())

            stream_audio = bytearray()
            saw_stopped = False
            while True:
                evt = await asyncio.wait_for(client.read_event(), timeout=5.0)
                assert evt is not None
                if AudioChunk.is_type(evt.type):
                    stream_audio.extend(AudioChunk.from_event(evt).audio)
                elif SynthesizeStopped.is_type(evt.type):
                    saw_stopped = True
                    break
            # MockTTS returns 128 bytes per sentence; ensure compatibility Synthesize did NOT repeat
            assert saw_stopped and len(stream_audio) == 128
    finally:
        await server.stop()
