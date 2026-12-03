"""Quick smoke test for Qwen3-TTS voice cloning using config/config.yaml."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave
from pathlib import Path

from voice_assistant.config import load_config
from voice_assistant.tts import create_tts_engine


async def _run(text: str, out_path: Path, play: bool) -> int:
    cfg = load_config()
    tts = create_tts_engine(cfg.tts)

    t0 = time.perf_counter()
    await tts.warmup()
    load_s = time.perf_counter() - t0
    print(f"Loaded {cfg.tts.engine} ({cfg.tts.qwen3_model_id}) in {load_s:.2f}s")

    t1 = time.perf_counter()
    pcm = await tts.synthesize_pcm16(text)
    synth_s = time.perf_counter() - t1

    duration_s = len(pcm) / (2 * tts.sample_rate) if pcm else 0.0
    rtf = synth_s / duration_s if duration_s > 0 else 0.0
    print(
        f"Synthesized {duration_s:.2f}s of audio in {synth_s:.2f}s "
        f"(RTF={rtf:.2f}x, sample_rate={tts.sample_rate} Hz)"
    )

    try:
        import torch

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"Peak GPU VRAM allocated: {peak_gb:.2f} GB")
    except ImportError:
        pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        wf.writeframes(pcm)
    print(f"Saved cloned sample: {out_path.resolve()}")

    if play and pcm:
        import numpy as np
        import sounddevice as sd

        samples = np.frombuffer(pcm, dtype=np.int16)
        sd.play(samples, samplerate=tts.sample_rate)
        sd.wait()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test Qwen3-TTS voice cloning end-to-end.")
    parser.add_argument(
        "--text",
        default=(
            "Hello! Your local voice assistant is online and speaking in your cloned voice. "
            "Just say switch to Gemini or ask ChatGPT whenever you want a frontier model."
        ),
        help="Sentence to synthesize",
    )
    parser.add_argument(
        "--out",
        default="outputs/test_clone.wav",
        help="Output WAV path (default: outputs/test_clone.wav)",
    )
    parser.add_argument("--play", action="store_true", help="Play the generated audio immediately")
    args = parser.parse_args(argv)
    return asyncio.run(_run(args.text, Path(args.out), args.play))


if __name__ == "__main__":
    sys.exit(main())
