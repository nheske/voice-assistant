"""PC & Raspberry Pi Wi-Fi satellite client (text, push-to-talk, and VAD modes)."""

from __future__ import annotations

import asyncio
import collections
import json
import queue
import sys
import threading
from typing import Any

import numpy as np
import websockets

INPUT_SAMPLE_RATE = 16000
INPUT_CHUNK_SAMPLES = 480  # 30 ms at 16 kHz


class AudioPlayer:
    """Non-blocking PCM16 audio output stream backed by sounddevice."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._sample_rate = 24000
        self._sd: Any = None
        self._playing = threading.Event()

        if self.enabled:
            try:
                import sounddevice as sd

                self._sd = sd
            except ImportError:
                print(
                    "[audio] sounddevice is not installed; falling back to text-only output. "
                    "Install with: uv sync --extra all",
                    file=sys.stderr,
                )
                self.enabled = False

    @property
    def is_playing(self) -> bool:
        return self._playing.is_set()

    def start_turn(self, sample_rate: int) -> None:
        if not self.enabled or self._sd is None:
            return
        self.stop()
        self._sample_rate = sample_rate
        self._queue = queue.Queue()
        self._playing.set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def push(self, pcm_bytes: bytes) -> None:
        if self.enabled and self._thread is not None:
            self._queue.put(pcm_bytes)

    def finish_turn(self) -> None:
        if not self.enabled or self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=60)
        self._thread = None
        self._playing.clear()

    def stop(self) -> None:
        if self._thread is not None:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._queue.put(None)
            self._thread.join(timeout=2)
            self._thread = None
        self._playing.clear()

    def _run(self) -> None:
        try:
            with self._sd.RawOutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="int16",
            ) as stream:
                while True:
                    chunk = self._queue.get()
                    if chunk is None:
                        break
                    stream.write(chunk)
        except Exception as exc:
            print(f"\n[audio playback error] {exc}", file=sys.stderr)
        finally:
            self._playing.clear()


async def _receive_turn_response(
    ws: Any,
    player: AudioPlayer,
) -> dict[str, Any]:
    """Read server events for one assistant turn until `response_end`."""
    printed_header = False

    while True:
        raw = await ws.recv()
        if isinstance(raw, bytes):
            player.push(raw)
            continue

        msg = json.loads(raw)
        msg_type = msg.get("type")

        if msg_type == "transcript":
            text = msg.get("text", "")
            stt_ms = msg.get("stt_ms")
            timing = f" ({stt_ms} ms)" if stt_ms is not None else ""
            print(f"\nYou{timing}: {text}")

        elif msg_type == "route":
            label = msg.get("model_label", msg.get("model_id", ""))
            tag = " [one-shot]" if msg.get("one_shot") else ""
            print(f"{label}{tag}: ", end="", flush=True)
            printed_header = True

        elif msg_type == "response_delta":
            if not printed_header:
                print("Assistant: ", end="", flush=True)
                printed_header = True
            print(msg.get("text", ""), end="", flush=True)

        elif msg_type == "audio_response_start":
            player.start_turn(int(msg.get("sample_rate", 24000)))

        elif msg_type == "tts_warning":
            print(f"\n[TTS note] {msg.get('message')}", file=sys.stderr)

        elif msg_type == "error":
            print(f"\n[Server error] {msg.get('message')}", file=sys.stderr)
            player.stop()
            return msg

        elif msg_type == "response_end":
            if printed_header:
                print()
            timings = msg.get("timings_ms", {})
            if timings:
                summary = ", ".join(f"{k}={v}ms" for k, v in timings.items())
                print(f"  [{summary}]")
            await asyncio.to_thread(player.finish_turn)
            return msg


async def _run_text_mode(ws: Any, player: AudioPlayer, want_audio: bool) -> None:
    print("Text mode ready. Type a message (or 'quit' to exit).")
    print("Try: 'switch to gemini', 'ask chatgpt what is 2+2', 'which model', 'clear history'\n")
    while True:
        try:
            text = await asyncio.to_thread(input, "You > ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        text = text.strip()
        if not text:
            continue
        if text.lower() in {"quit", "exit", "/quit"}:
            break
        await ws.send(json.dumps({"type": "text_input", "text": text, "want_audio": want_audio}))
        await _receive_turn_response(ws, player)


async def _run_ptt_mode(ws: Any, player: AudioPlayer, want_audio: bool) -> None:
    import sounddevice as sd

    print("Push-to-Talk mode ready.")
    print("Press ENTER to start speaking, then ENTER again to send (Ctrl+C to quit).\n")

    while True:
        try:
            await asyncio.to_thread(input, "Press ENTER to speak...")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        chunks: list[bytes] = []

        def callback(
            indata: bytes,
            _frames: int,
            _time_info: Any,
            _status: Any,
            buf: list[bytes] = chunks,
        ) -> None:
            buf.append(bytes(indata))

        print("Listening... (press ENTER to stop)")
        with sd.RawInputStream(
            samplerate=INPUT_SAMPLE_RATE,
            blocksize=INPUT_CHUNK_SAMPLES,
            channels=1,
            dtype="int16",
            callback=callback,
        ):
            try:
                await asyncio.to_thread(input, "")
            except (EOFError, KeyboardInterrupt):
                print()
                break

        pcm = b"".join(chunks)
        if not pcm:
            continue

        await ws.send(json.dumps({"type": "audio_start", "sample_rate": INPUT_SAMPLE_RATE}))
        for offset in range(0, len(pcm), 8192):
            await ws.send(pcm[offset : offset + 8192])
        await ws.send(json.dumps({"type": "audio_end", "want_audio": want_audio}))

        await _receive_turn_response(ws, player)


async def _run_vad_mode(
    ws: Any,
    player: AudioPlayer,
    want_audio: bool,
    *,
    rms_threshold: float = 0.018,
    silence_seconds: float = 0.85,
) -> None:
    """Simple hands-free RMS Voice Activity Detection loop (Ctrl+C to exit)."""
    import sounddevice as sd

    print(
        f"Hands-free VAD mode ready (threshold={rms_threshold}, silence={silence_seconds}s). "
        "Speak anytime, Ctrl+C to quit.\n"
    )

    chunk_duration = INPUT_CHUNK_SAMPLES / INPUT_SAMPLE_RATE
    pre_roll_chunks = max(1, int(0.30 / chunk_duration))
    silence_limit = max(1, int(silence_seconds / chunk_duration))

    loop = asyncio.get_running_loop()
    audio_q: asyncio.Queue[bytes] = asyncio.Queue()

    def callback(indata: bytes, _frames: int, _time_info: Any, _status: Any) -> None:
        if not player.is_playing:
            loop.call_soon_threadsafe(audio_q.put_nowait, bytes(indata))

    with sd.RawInputStream(
        samplerate=INPUT_SAMPLE_RATE,
        blocksize=INPUT_CHUNK_SAMPLES,
        channels=1,
        dtype="int16",
        callback=callback,
    ):
        pre_roll: collections.deque[bytes] = collections.deque(maxlen=pre_roll_chunks)
        while True:
            # Wait for speech onset
            captured: list[bytes] = []
            silent_count = 0
            in_speech = False

            while True:
                chunk = await audio_q.get()
                samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(samples * samples)))

                if not in_speech:
                    pre_roll.append(chunk)
                    if rms >= rms_threshold:
                        in_speech = True
                        captured.extend(pre_roll)
                        pre_roll.clear()
                        print("\n[listening...]", flush=True)
                else:
                    captured.append(chunk)
                    if rms < rms_threshold:
                        silent_count += 1
                        if silent_count >= silence_limit:
                            break
                    else:
                        silent_count = 0

            pcm = b"".join(captured)
            await ws.send(json.dumps({"type": "audio_start", "sample_rate": INPUT_SAMPLE_RATE}))
            for offset in range(0, len(pcm), 8192):
                await ws.send(pcm[offset : offset + 8192])
            await ws.send(json.dumps({"type": "audio_end", "want_audio": want_audio}))

            await _receive_turn_response(ws, player)

            # Drain any residual queued frames captured right before playback
            while not audio_q.empty():
                try:
                    audio_q.get_nowait()
                except asyncio.QueueEmpty:
                    break


async def run_client(
    *,
    server_url: str,
    satellite_id: str,
    mode: str,
    play_audio: bool,
    vad_threshold: float = 0.018,
) -> None:
    ws_url = f"{server_url.rstrip('/')}/ws/satellite/{satellite_id}"
    player = AudioPlayer(enabled=play_audio)

    print(f"Connecting to {ws_url} ...")
    async with websockets.connect(ws_url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        print(
            f"Connected as '{satellite_id}' | Active model: "
            f"{ready.get('active_model_label')} ({ready.get('active_model')})"
        )

        want_audio = player.enabled

        if mode == "text":
            await _run_text_mode(ws, player, want_audio)
        elif mode == "ptt":
            await _run_ptt_mode(ws, player, want_audio)
        elif mode == "vad":
            await _run_vad_mode(ws, player, want_audio, rms_threshold=vad_threshold)
        else:
            raise ValueError(f"Unknown client mode: {mode}")
