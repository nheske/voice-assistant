"""Quick smoke test & latency benchmark for Qwen3-TTS voice cloning using config/config.yaml."""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

from voice_assistant.config import load_config
from voice_assistant.tts import Qwen3TTS, _float32_to_pcm16


def _run_sync(text: str, out_path: Path, play: bool) -> int:
    cfg = load_config()
    if cfg.tts.engine.lower() != "qwen3":
        print(f"Expected tts.engine='qwen3' in config.yaml, got '{cfg.tts.engine}'.")
        return 1

    tts = Qwen3TTS(cfg.tts)

    t0 = time.perf_counter()
    model, voice_prompt, using_faster = tts._load_sync()
    load_s = time.perf_counter() - t0
    backend = "faster-qwen3-tts (CUDA graphs)" if using_faster else "standard qwen-tts"
    print(f"Loaded {backend} [{cfg.tts.qwen3_model_id}] in {load_s:.2f}s")

    t1 = time.perf_counter()
    ttfa_s: float | None = None
    pcm_chunks: list[bytes] = []
    sr_out = 24000

    if using_faster and hasattr(model, "generate_voice_clone_streaming"):
        kw = tts._faster_kwargs(text, voice_prompt)
        kw["chunk_size"] = cfg.tts.qwen3_chunk_size
        for audio_chunk, sr, _timing in model.generate_voice_clone_streaming(**kw):
            pcm = _float32_to_pcm16(audio_chunk)
            if not pcm:
                continue
            if ttfa_s is None:
                ttfa_s = time.perf_counter() - t1
            pcm_chunks.append(pcm)
            sr_out = int(sr)
    else:
        pcm, sr_out = tts._synth_sync(model, voice_prompt, using_faster, text)
        ttfa_s = time.perf_counter() - t1
        if pcm:
            pcm_chunks.append(pcm)

    synth_s = time.perf_counter() - t1
    pcm_all = b"".join(pcm_chunks)
    duration_s = len(pcm_all) / (2 * sr_out) if pcm_all else 0.0
    rtf = synth_s / duration_s if duration_s > 0 else 0.0

    ttfa_ms = (ttfa_s * 1000.0) if ttfa_s is not None else 0.0
    print(
        f"Synthesized {duration_s:.2f}s of audio in {synth_s:.2f}s "
        f"({len(pcm_chunks)} chunks) | TTFA={ttfa_ms:.0f}ms | RTF={rtf:.2f}x | sr={sr_out} Hz"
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
        wf.setframerate(sr_out)
        wf.writeframes(pcm_all)
    print(f"Saved cloned sample: {out_path.resolve()}")

    if play and pcm_all:
        import numpy as np
        import sounddevice as sd

        samples = np.frombuffer(pcm_all, dtype=np.int16)
        sd.play(samples, samplerate=sr_out)
        sd.wait()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Qwen3-TTS voice cloning end-to-end.")
    parser.add_argument(
        "--text",
        default="The weather looks clear and mild across the city today.",
        help="Sentence to synthesize",
    )
    parser.add_argument(
        "--out",
        default="outputs/test_clone_fast.wav",
        help="Output WAV path (default: outputs/test_clone_fast.wav)",
    )
    parser.add_argument("--play", action="store_true", help="Play the generated audio immediately")
    args = parser.parse_args(argv)
    return _run_sync(args.text, Path(args.out), args.play)


if __name__ == "__main__":
    sys.exit(main())
