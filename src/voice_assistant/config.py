"""Configuration loading and validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class WyomingConfig(BaseModel):
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 10300


class STTConfig(BaseModel):
    engine: str = "faster-whisper"  # "faster-whisper" | "none"
    model_size: str = "distil-small.en"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    compute_type: str = "auto"  # "auto" | "float16" | "int8" | "int8_float16"
    language: str | None = "en"
    vad_filter: bool = True
    beam_size: int = 2
    initial_prompt: str | None = (
        "Qwen, Qwen fast, Qwen smart, big Qwen, ChatGPT, Gemini, Ollama, local model."
    )


class TTSConfig(BaseModel):
    engine: str = "qwen3"  # "qwen3" | "kokoro" | "piper" | "none"
    # Qwen3-TTS settings (true zero-shot voice cloning on GPU)
    qwen3_model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    qwen3_ref_audio: str = "voices/my_voice.wav"
    qwen3_ref_text: str = ""
    qwen3_ref_text_path: str = "voices/my_voice.txt"
    qwen3_language: str = "English"
    qwen3_device: str = "auto"  # "auto" | "cuda:0" | "cpu"
    qwen3_dtype: str = "auto"  # "auto" | "bfloat16" | "float16" | "float32"
    qwen3_x_vector_only: bool = False
    qwen3_use_cuda_graphs: bool = True
    qwen3_chunk_size: int = 8  # Codec steps per streamed chunk (~8/12s = 0.67s)
    qwen3_max_seq_len: int = 1024
    qwen3_temperature: float = 0.65  # Lower = more consistent speaker timbre across sentences
    qwen3_top_p: float = 0.9
    qwen3_top_k: int = 50
    qwen3_non_streaming_mode: bool = True  # Required for clean faster-qwen3-tts CUDA-graph output
    # Kokoro settings (lightweight CPU/ONNX preset-voice fallback)
    kokoro_model_path: str = "models/kokoro/kokoro-v1.0.onnx"
    kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin"
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = 1.05
    kokoro_lang: str = "en-us"
    # Piper settings (used only if engine == "piper")
    piper_model_path: str = "models/piper/en_US-lessac-medium.onnx"


class ConversationConfig(BaseModel):
    default_model: str = "qwen-fast"
    max_history_messages: int = 20
    system_prompt: str = (
        "You are a helpful, concise voice assistant. "
        "Your responses are spoken aloud, so keep answers conversational and avoid markdown."
    )


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str | None = None
    default_api_key: str | None = None

    def resolve_api_key(self) -> str | None:
        if self.api_key_env:
            env_val = os.getenv(self.api_key_env, "").strip()
            if env_val:
                return env_val
        return self.default_api_key


class ModelConfig(BaseModel):
    label: str
    provider: str
    model: str
    aliases: list[str] = Field(default_factory=list)
    temperature: float = 0.7
    max_tokens: int | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    wyoming: WyomingConfig = Field(default_factory=WyomingConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    models: dict[str, ModelConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_references(self) -> AppConfig:
        if not self.models:
            raise ValueError("At least one model must be defined under 'models'.")
        if self.conversation.default_model not in self.models:
            raise ValueError(
                f"default_model '{self.conversation.default_model}' is not in configured models: "
                f"{list(self.models.keys())}"
            )
        for model_id, model_cfg in self.models.items():
            if model_cfg.provider not in self.providers:
                raise ValueError(
                    f"Model '{model_id}' references unknown provider '{model_cfg.provider}'."
                )
        return self


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load configuration from YAML and apply environment overrides."""
    load_dotenv(override=True)

    resolved_path = Path(
        config_path
        or os.getenv("VOICE_ASSISTANT_CONFIG")
        or "config/config.yaml"
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path.resolve()}")

    with resolved_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    cfg = AppConfig.model_validate(raw)

    ollama_override = os.getenv("OLLAMA_BASE_URL", "").strip()
    if ollama_override and "ollama" in cfg.providers:
        cfg.providers["ollama"].base_url = ollama_override

    return cfg
