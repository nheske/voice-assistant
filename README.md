# Local + Frontier Wi-Fi Voice Assistant

A modular "Alexa replacement" voice assistant split into:

- **PC Brain Server (`voice-assistant server`)** — Runs on your NVIDIA GPU PC over home Wi-Fi:
  - **STT**: `faster-whisper` (local GPU/CPU transcription from streamed 16 kHz PCM)
  - **Unified Model Router**: Switches seamlessly between **Local AI** (Ollama: `qwen3.5:4b`, `qwen3.5:9b`, etc.) and **Frontier AI** (OpenAI ChatGPT, Google Gemini) via OpenAI-compatible streaming APIs while **sharing conversation history**
  - **Streaming TTS**: **`Qwen3-TTS`** accelerated with **`faster-qwen3-tts`** CUDA graphs + chunk-by-chunk audio streaming (true zero-shot voice cloning from a 5–12s clip, sub-second time-to-first-audio on an RTX 4070; uses `0.6B-Base` on 8 GB VRAM or `1.7B-Base` on 24 GB VRAM), with **`kokoro-onnx`** and **`piper-tts`** available as lightweight CPU fallbacks
- **Satellite Client (`voice-assistant client`)** — Runs right now on your PC mic/speakers (Push-to-Talk, VAD, or Text CLI) and later on a Raspberry Pi Zero 2 W / Pi 4 + USB speakerphone over Wi-Fi using the same WebSocket protocol.

---

## Quick Start

### 1. Install dependencies (Python 3.11 via `uv`)

```powershell
# Full stack: Qwen3-TTS + faster-qwen3-tts CUDA graphs + CUDA PyTorch + Whisper + audio
uv sync --extra all-cloning --extra dev
```

*(If you want the lightweight preset-voice Kokoro CPU fallback instead, set `tts.engine: "kokoro"` in `config/config.yaml` and run `uv run python scripts/download_tts.py`.)*

### 2. Record (or drop in) your voice reference clip for Qwen3-TTS

Record an 8–12 second clip + matching verbatim transcript straight from your PC mic:

```powershell
uv run python scripts/record_voice.py
```

Or drop an existing 5–12s mono 24 kHz `.wav` and its verbatim `.txt` transcript into `voices/` and point `tts.qwen3_ref_audio` / `tts.qwen3_ref_text_path` at them in `config/config.yaml`.

You can smoke-test & benchmark voice cloning anytime:
```powershell
uv run python scripts/test_voice_clone.py --play
```

### 3. Configure local & frontier models

1. **Local Ollama models** (ensure Ollama is running):
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull qwen3.5:9b
   ```
   *(Configured in `config/config.yaml` with `extra_body: { reasoning_effort: "none" }` so Ollama disables hidden thinking tokens for fast spoken replies. On a 24 GB RTX 3090 later, you can upgrade `qwen-smart` to `qwen3.5:27b`.)*

2. **Frontier API keys** (optional — only needed for ChatGPT / Gemini):
   ```powershell
   Copy-Item .env.example .env
   ```
   Add `OPENAI_API_KEY` and/or `GEMINI_API_KEY` in `.env`.

### 4. Run the Brain Server

```powershell
# Recommended: preload Whisper + Qwen3-TTS CUDA graphs on startup (~17s once)
uv run voice-assistant server --preload
```

### 5. Connect a Client (in a second terminal)

```powershell
# Push-to-Talk with PC mic & speaker (press Enter to start/stop speaking)
uv run voice-assistant client --mode ptt

# Hands-free Voice Activity Detection (VAD)
uv run voice-assistant client --mode vad

# Keyboard text mode (speaks replies in your cloned voice)
uv run voice-assistant client --mode text

# Keyboard text mode without speaker playback (silent text-only)
uv run voice-assistant client --mode text --no-audio

# Connect from a Raspberry Pi or another machine on the same Wi-Fi network
uv run voice-assistant client --server ws://<PC_LAN_IP>:8000 --id living-room --mode vad
```

---

## Voice & Text Commands

All commands work identically whether spoken into the mic, typed in `--mode text`, or sent via `POST /chat`. Conversation history is shared across all models until you reset it.

| Intent | Example phrases |
| --- | --- |
| **Persistent model switch** | *"Switch to Gemini"*, *"Switch to ChatGPT"*, *"Use local"*, *"Switch to Qwen smart"*, *"Use big Qwen"* |
| **Switch + ask immediately** | *"Switch to Gemini and explain how heat pumps work"* |
| **One-shot query** *(keeps current default)* | *"Ask ChatGPT what the capital of Peru is"*, *"Ask big Qwen to review this idea"*, *"Ask Gemini to summarize that"* |
| **Check current / active model** | *"Which model are you using?"*, *"What model is active?"*, *"Current model"* |
| **List all configured models** | *"List models"*, *"What models do you have?"*, *"Available models"* |
| **Reset shared conversation memory** | *"Clear history"*, *"New conversation"*, *"Reset chat"*, *"Start over"* |
| **Hot-reload `config.yaml` & `.env`** *(no server restart!)* | *"Reload config"*, *"Reload models"*, *"Reload settings"* |

### Configured Model IDs & Aliases (`config/config.yaml`)

| Model ID | Backing Model | Provider | Spoken Aliases |
| --- | --- | --- | --- |
| `qwen-fast` *(default)* | `qwen3.5:4b` | Ollama (local) | `local`, `qwen`, `qwen fast`, `qwen 3.5`, `qwen 4b`, `fast local` |
| `qwen-smart` | `qwen3.5:9b` | Ollama (local) | `qwen smart`, `big qwen`, `qwen 9b`, `qwen 3.5 9b`, `smart`, `smart local` |
| `chatgpt` | `gpt-4o-mini` | OpenAI | `chatgpt`, `chat gpt`, `gpt`, `openai`, `open ai` |
| `gemini` | `gemini-2.5-flash` | Google Gemini | `gemini`, `google`, `google gemini` |

---

## HTTP REST API (Text Requests & Remote Control)

The server exposes a REST API on port `8000` (replace `127.0.0.1` with `<PC_LAN_IP>` from another device on your Wi-Fi):

### Check server health & active model
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### List all models, aliases, and whether each provider is configured
```powershell
Invoke-RestMethod http://127.0.0.1:8000/models | ConvertTo-Json -Depth 4
```

### Send a text request (supports normal prompts AND all voice commands!)
```powershell
# Normal question to the active model
Invoke-RestMethod -Method Post http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"text": "Give me a one-sentence fun fact about Mars."}'

# One-shot to another model
Invoke-RestMethod -Method Post http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"text": "Ask big Qwen why the sky is blue."}'

# Check active model or switch models via text
Invoke-RestMethod -Method Post http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"text": "Which model are you using?"}'
```

### Switch the active model directly by ID
```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/models/active `
  -ContentType "application/json" `
  -Body '{"model_id": "qwen-smart"}'
```

### Clear shared conversation history
```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/chat/reset
```

### Hot-reload `config/config.yaml` & `.env` (no restart, keeps CUDA graphs loaded!)
```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/config/reload
```

---

## WebSocket Protocol (`/ws/satellite/{satellite_id}`)

Used by the PC client and future Wi-Fi satellites (Raspberry Pi / ESP32 bridge):

- **Client -> Server**:
  - Audio turn:
    - `{"type": "audio_start", "sample_rate": 16000}`
    - Binary frames: raw 16-bit signed LE mono PCM audio chunks
    - `{"type": "audio_end", "want_audio": true}`
  - Text turn (same pipeline, optionally with TTS audio streamed back):
    - `{"type": "text_input", "text": "...", "want_audio": true}`
  - Barge-in cancel:
    - `{"type": "interrupt"}`
- **Server -> Client**:
  - `{"type": "ready", "active_model": "...", "active_model_label": "..."}`
  - `{"type": "transcript", "text": "...", "stt_ms": 180.5}`
  - `{"type": "route", "model_id": "...", "model_label": "...", "one_shot": false, "switched": false}`
  - `{"type": "response_delta", "text": "..."}`
  - `{"type": "audio_response_start", "sample_rate": 24000, "channels": 1, "sample_width": 2}`
  - Binary frames: streamed PCM16 TTS audio chunks (chunk-by-chunk as GPU decodes)
  - `{"type": "response_end", "text": "...", "model_id": "...", "timings_ms": {...}}`

---

## Home Assistant & Third Reality Satellite Integration

The server automatically runs a **Wyoming STT + TTS server on port `10300`** and **OpenAI-compatible `/v1/chat/completions` on port `8000`** alongside the WebSocket server. See [docs/home-assistant.md](docs/home-assistant.md) for the step-by-step setup guide and canned custom sentences.

---

## Running Tests & Linter

```powershell
uv run pytest -v
uv run ruff check src tests scripts
```
