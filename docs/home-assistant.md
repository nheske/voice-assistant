# Home Assistant + Third Reality Voice Satellite Setup Guide

This guide connects **Home Assistant OS** (running in VirtualBox) and your **Third Reality Voice/Music Assistant Dev Edition** directly to your PC Brain (`c:\dev\python\voice-assistant`) for GPU Whisper STT, Local+Frontier AI routing, and cloned Qwen3-TTS audio.

---

## Architecture Overview

```text
Third Reality Dev Edition (Wake word + Mic + Speaker)
   │  ESPHome Native API (port 6053, auto-discovered)
   ▼
Home Assistant OS (VirtualBox VM — Bridged Adapter)
   ├─ Speech-to-Text (STT) ──► PC Brain Wyoming (port 10300) ──► faster-whisper (GPU)
   ├─ Canned Commands      ──► HA Local Intents + Custom Sentences (lights, model switch)
   ├─ Conversation Agent   ──► PC Brain /v1/chat/completions (port 8000) ──► ModelRouter
   │                           (Qwen 4B / 9B / ChatGPT / Gemini + shared history)
   └─ Text-to-Speech (TTS) ──► PC Brain Wyoming (port 10300) ──► FasterQwen3TTS (cloned voice!)
```

> **Note on Speech-to-Phrase vs. Whisper:**
> Home Assistant's **Speech-to-Phrase** add-on is closed-vocabulary (it can only recognize smart-home commands and custom sentences—it cannot transcribe open-ended AI questions).
> Using our **Wyoming `faster-whisper` on your GPU** gives you ~250 ms transcription for **both** canned commands *and* open-ended AI chats, while Home Assistant's **"Prefer handling commands locally"** option still executes smart-home commands & custom sentences locally first!

---

## Step 1: Prepare Your Windows PC Brain

1. **Find your Windows PC's LAN IP** (in PowerShell):
   ```powershell
   (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notmatch 'Loopback|vEthernet' -and $_.IPAddress -notlike '169.254.*' }).IPAddress
   ```
   *(e.g. `192.168.1.50` — let's call this `<PC_LAN_IP>`.)*

2. **Allow ports `8000` (HTTP/OpenAI API) and `10300` (Wyoming STT+TTS) on your Private home network** (run PowerShell as Administrator once):
   ```powershell
   New-NetFirewallRule -DisplayName "Voice Assistant HTTP (8000)" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
   New-NetFirewallRule -DisplayName "Voice Assistant Wyoming (10300)" -Direction Inbound -Protocol TCP -LocalPort 10300 -Action Allow -Profile Private
   ```

3. **Start the PC Brain server** (this launches BOTH port `8000` and Wyoming port `10300` together):
   ```powershell
   uv run voice-assistant server --preload
   ```
   You should see:
   `Wyoming STT+TTS server listening on 0.0.0.0:10300 (for Home Assistant)`

---

## Step 2: Add GPU Whisper STT & Cloned Qwen3-TTS to Home Assistant (Wyoming)

1. Open Home Assistant in your browser (`http://<HA_IP>:8123`).
2. Go to **Settings -> Devices & Services -> + Add Integration**.
3. Search for **Wyoming Protocol**.
4. Enter:
   - **Host:** `<PC_LAN_IP>`
   - **Port:** `10300`
5. Click **Submit**.
   Because our Wyoming server advertises both ASR and TTS on port `10300`, Home Assistant will automatically register **both**:
   - **STT:** `voice-assistant-whisper` (`distil-small.en` on GPU with `"Qwen"` prompt bias)
   - **TTS:** `voice-assistant-tts` (`cloned-voice` powered by `FasterQwen3TTS` CUDA-graph streaming!)

---

## Step 3: Connect Our Unified ModelRouter as Home Assistant's Conversation Agent (Zero HACS!)

Our server implements Home Assistant's **built-in Ollama API** (`/api/tags`, `/api/show`, `/api/chat`) on port `8000` (as well as OpenAI `/v1/chat/completions`), so you don't need HACS or any custom component:

1. In Home Assistant, go to **Settings -> Devices & Services -> + Add Integration**.
2. Search for **Ollama** (built-in!).
3. Enter **URL:** `http://<PC_LAN_IP>:8000` -> Submit!
4. When prompted to pick a model / configure the Conversation Agent, select **`voice-assistant-router:latest`**.
   - Even though Home Assistant thinks it's talking to one Ollama model, our router transparently handles persistent switching (*"Switch to big Qwen"*, *"Switch to Gemini"*), one-shot queries (*"Ask ChatGPT..."*), `"Quinn" -> "Qwen"` homophones, and shared conversation history across local & frontier models!

*(If you also want **Shopping List** support, go to **Settings -> Devices & Services -> + Add Integration -> Shopping List** — it's built into Home Assistant too!)*

---

## Step 4: (Optional) Add Canned Custom Sentences Inside Home Assistant

Even without custom sentences, saying *"Switch to smart"*, *"Switch to Gemini"*, or *"Clear history"* already works through our `ModelRouter` in `< 1 ms`.

If you **also** want Home Assistant's local intent engine to intercept those canned phrases deterministically *before* calling the Conversation Agent (so they work even with "Prefer handling commands locally" and show up cleanly in HA Assist debug traces):

1. Copy `homeassistant/custom_sentences/en/voice_assistant.yaml` into `/config/custom_sentences/en/voice_assistant.yaml` in Home Assistant.
2. Add the contents of `homeassistant/configuration_snippet.yaml` into `/config/configuration.yaml` (replacing `192.168.1.XXX` with `<PC_LAN_IP>`).
3. Restart Home Assistant (or reload YAML configuration).

---

## Step 5: Create Your Assist Pipeline & Test Before the Speaker Arrives

1. In Home Assistant, go to **Settings -> Voice assistants -> + Add assistant**.
2. Name it (e.g. **My Voice Brain**) and select:
   - **Conversation agent:** your `voice-assistant-router` OpenAI-compatible agent *(check **"Prefer handling commands locally"** if you want HA to handle lights/switches + custom sentences first!)*
   - **Speech-to-text:** `voice-assistant-whisper`
   - **Text-to-speech:** `voice-assistant-tts` -> voice `cloned-voice`
3. Click **Create**, then click the **Assist (chat/mic) icon** in the top-right corner of Home Assistant to test text and voice right away!

---

## Step 6: Pair Your Third Reality Voice/Music Assistant Dev Edition

When your speaker arrives:
1. Power it on and connect it to the **same home Wi-Fi** network as Home Assistant and your PC Brain.
2. Home Assistant will automatically discover it under **Settings -> Devices & Services -> ESPHome** (port `6053`). Click **Configure** to adopt it.
3. Open the device page in Home Assistant, set its **Assist pipeline** to **My Voice Brain**, and pick your wake word (e.g. *"Hey Jarvis"* or *"Okay Nabu"*).
4. Talk to the speaker:
   - *"Hey Jarvis, turn on the office light"* -> handled locally by Home Assistant
   - *"Hey Jarvis, switch to smart"* -> switches PC Brain to `qwen3.5:9b`, confirms in your cloned voice
   - *"Hey Jarvis, ask Gemini to explain heat pumps"* -> one-shot frontier query, streams back in your cloned voice!
