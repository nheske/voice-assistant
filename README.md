# Local + Frontier Wi-Fi Voice Assistant

A modular "Alexa replacement" voice assistant split into:

- **PC Brain Server (`voice-assistant server`)** — Runs on your NVIDIA GPU PC over home Wi-Fi:
  - **STT**: `faster-whisper` (local GPU/CPU transcription from streamed 16 kHz PCM)
  - **Unified Model Router**: Switches seamlessly between **Local AI** (Ollama: Qwen fast/smart, etc.) and **Frontier AI** (OpenAI ChatGPT, Google Gemini) via OpenAI-compatible streaming APIs while **sharing conversation history**
  - **Streaming TTS**: **`Qwen3-TTS`** (default — true zero-shot voice cloning from a 5–12s clip, using `0.6B-Base` on 8 GB VRAM or `1.7B-Base` on 24 GB VRAM) with **`kokoro-onnx`** and **`piper-tts`** available as lightweight CPU fallbacks
- **Satellite Client (`voice-assistant client`)** — Runs right now on your PC mic/speakers (Push-to-Talk, VAD, or Text CLI) and later on a Raspberry Pi Zero 2 W / Pi 4 + USB speakerphone over Wi-Fi using the same WebSocket protocol.

---

## Quick Start

### 1. Install dependencies (Python 3.11 via `uv`)

```powershell
# Full stack including Qwen3-TTS voice cloning (CUDA PyTorch on Windows/Linux x64) + STT + audio
uv sync --extra all-cloning --extra dev
```

*(If you want the lightweight preset-voice Kokoro CPU fallback instead, set `tts.engine: "kokoro"` in `config/config.yaml` and run `uv run python scripts/download_tts.py`.)*

### 2. Record (or drop in) your voice reference clip for Qwen3-TTS

Record an 8–12 second clip + matching verbatim transcript straight from your PC mic:

```powershell
uv run python scripts/record_voice.py
```

This saves `voices/my_voice.wav` and `voices/my_voice.txt` (or you can drop your own existing WAV and matching `.txt` transcript into `voices/`).

### 3. Configure local & frontier models

1. **Local Ollama models** (ensure Ollama is running):
   ```powershell
   ollama pull qwen2.5:7b
   ```
   *(Edit `config/config.yaml` to match whatever models you pull — e.g. `qwen3:8b`, `qwen2.5:14b`, or `qwen2.5:32b` on an RTX 3090.)*

2. **Frontier API keys** (optional — only needed for ChatGPT / Gemini):
   ```powershell
   Copy-Item .env.example .env
   ```
   Add `OPENAI_API_KEY` and/or `GEMINI_API_KEY` in `.env`.

### 4. Run the Brain Server

```powershell
uv run voice-assistant server
```

Pass `--preload` to load Whisper & Qwen3-TTS (and precompute your voice clone prompt) at startup instead of on the first turn.

### 5. Connect a Client (in a second terminal)

```powershell
# Push-to-Talk with PC mic & speaker
uv run voice-assistant client --mode ptt

# Hands-free Voice Activity Detection (VAD)
uv run voice-assistant client --mode vad

# Keyboard text mode (great for testing routing & TTS without speaking)
uv run voice-assistant client --mode text

# Connect from a Raspberry Pi on the same Wi-Fi network
uv run voice-assistant client --server ws://<PC_LAN_IP>:8000 --id living-room --mode vad
```

---

## Voice Commands

| Intent | Example phrases |
| --- | --- |
| **Persistent model switch** | *"Switch to Gemini"*, *"Use ChatGPT"*, *"Change model to local"*, *"Use Qwen smart"* |
| **Switch + ask immediately** | *"Switch to Gemini and explain how heat pumps work"* |
| **One-shot query** (keeps current default) | *"Ask ChatGPT what the capital of Peru is"*, *"Ask big Qwen to review this idea"* |
| **Check active model** | *"Which model are you using?"*, *"Current model"* |
| **List configured models** | *"List models"*, *"What models do you have?"* |
| **Reset shared memory** | *"Clear history"*, *"New conversation"*, *"Start over"* |

---

## WebSocket Protocol (`/ws/satellite/{satellite_id}`)

- **Client -> Server**:
  - `{"type": "audio_start", "sample_rate": 16000}`
  - Binary frames: raw 16-bit signed LE mono PCM audio chunks
  - `{"type": "audio_end", "want_audio": true}`
  - Or text mode: `{"type": "text_input", "text": "...", "want_audio": true}`
  - Barge-in cancel: `{"type": "interrupt"}`
- **Server -> Client**:
  - `{"type": "ready", "active_model": "...", "active_model_label": "..."}`
  - `{"type": "transcript", "text": "...", "stt_ms": 180.5}`
  - `{"type": "route", "model_id": "...", "model_label": "...", "one_shot": false, "switched": false}`
  - `{"type": "response_delta", "text": "..."}`
  - `{"type": "audio_response_start", "sample_rate": 24000, "channels": 1, "sample_width": 2}`
  - Binary frames: streamed PCM16 TTS audio chunks (sentence-by-sentence)
  - `{"type": "response_end", "text": "...", "model_id": "...", "timings_ms": {...}}`

---

## Running Tests

```powershell
uv run pytest
```
