"""Download Kokoro v1.0 ONNX model and voices bundle into ./models/kokoro/."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

FILES = {
    "kokoro-v1.0.onnx": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/kokoro-v1.0.onnx"
    ),
    "voices-v1.0.bin": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/voices-v1.0.bin"
    ),
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already exists: {dest} ({dest.stat().st_size / 1_048_576:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    print(f"Downloading {dest.name} ...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1_048_576):
                fh.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100.0 / total
                    done_mb = downloaded / 1_048_576
                    total_mb = total / 1_048_576
                    print(f"\r  {done_mb:.1f} / {total_mb:.1f} MB ({pct:.0f}%)", end="", flush=True)
        print()
    tmp.replace(dest)
    print(f"Saved: {dest}")


def main() -> int:
    target_dir = Path("models/kokoro")
    for filename, url in FILES.items():
        download_file(url, target_dir / filename)
    print("\nKokoro TTS files are ready!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
