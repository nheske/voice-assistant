"""Record a clean 5-12 second reference voice clip + transcript for Qwen3-TTS cloning."""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PROMPT = (
    "Good morning! Today is a bright, crisp day, and I am setting up my new home voice assistant. "
    "Whether I ask a quick question or switch models on the fly, I want it to sound completely "
    "natural and clear."
)


def _save_wav(path: Path, pcm16_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record a 5-12 second reference WAV + verbatim transcript for Qwen3-TTS."
    )
    parser.add_argument(
        "--out",
        default="voices/my_voice.wav",
        help="Output WAV path (default: voices/my_voice.wav)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=24000,
        help="Recording sample rate in Hz (default: 24000)",
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_PROMPT,
        help="Exact text you will read aloud during recording",
    )
    args = parser.parse_args(argv)

    try:
        import sounddevice as sd
    except ImportError:
        print(
            "sounddevice is not installed. Run: uv sync --extra audio",
            file=sys.stderr,
        )
        return 1

    wav_path = Path(args.out)
    txt_path = wav_path.with_suffix(".txt")

    print("\n=== Qwen3-TTS Voice Sample Recorder ===")
    print("Tip: Speak in a quiet room at a normal, relaxed pace for ~8-12 seconds.\n")
    print("Read this exact text aloud:\n")
    print(f'  "{args.text}"\n')

    while True:
        input("Press ENTER to start recording...")
        chunks: list[bytes] = []

        def callback(
            indata: bytes,
            _frames: int,
            _time_info: Any,
            _status: Any,
            buf: list[bytes] = chunks,
        ) -> None:
            buf.append(bytes(indata))

        print("Recording... (press ENTER when finished)")
        with sd.RawInputStream(
            samplerate=args.sample_rate,
            channels=1,
            dtype="int16",
            callback=callback,
        ):
            input()

        pcm = b"".join(chunks)
        duration = len(pcm) / (2 * args.sample_rate)
        if duration < 2.0:
            print(f"Clip was only {duration:.1f}s — try aiming for 5-12 seconds.\n")
            continue

        print(f"Captured {duration:.1f}s of audio. Playing back so you can check quality...")
        samples = np.frombuffer(pcm, dtype=np.int16)
        sd.play(samples, samplerate=args.sample_rate)
        sd.wait()

        choice = input("Keep this recording? [Y/n]: ").strip().lower()
        if choice in {"", "y", "yes"}:
            _save_wav(wav_path, pcm, args.sample_rate)
            txt_path.write_text(args.text.strip() + "\n", encoding="utf-8")
            print(f"\nSaved audio:      {wav_path}")
            print(f"Saved transcript: {txt_path}")
            print("Qwen3-TTS is ready to use this voice profile!")
            return 0
        print("Okay, let's record another take.\n")


if __name__ == "__main__":
    sys.exit(main())
