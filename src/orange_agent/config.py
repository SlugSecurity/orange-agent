from __future__ import annotations

import os
from pathlib import Path

import tomli
from pydantic import BaseModel, Field


class DeviceConfig(BaseModel):
    cuda_device: str = "cuda:0"


class STTConfig(BaseModel):
    model: str = "distil-large-v3"
    compute_type: str = "float16"
    language: str = "en"
    beam_size: int = 1


class TTSConfig(BaseModel):
    model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"


class OpenRouterConfig(BaseModel):
    base_url: str = "https://openrouter.ai/api/v1"


class LLMConfig(BaseModel):
    provider: str = "ollama"
    model: str = "qwen3:8b"
    max_history: int = 20
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    vad_threshold: float = 0.5
    silence_duration: float = 1.0
    batch_window: float = 3.0
    capture_device: str = "BotSpeaker"
    output_device: str = "BotMic"
    monitor_device: str = ""


class Config(BaseModel):
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)


class ProfileConfig(BaseModel):
    voice_transcript: str
    personality_prompt: str


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f:
            data = tomli.load(f)
    else:
        data = {}

    config = Config(**data)

    if api_key := os.environ.get("OPENROUTER_API_KEY"):
        config._openrouter_api_key = api_key
    if base_url := os.environ.get("OLLAMA_BASE_URL"):
        config.llm.ollama.base_url = base_url

    return config


def load_profile(
    name: str, profiles_dir: str = "profiles"
) -> tuple[ProfileConfig, Path]:
    profile_dir = Path(profiles_dir) / name
    toml_path = profile_dir / "profile.toml"
    audio_path = profile_dir / "reference.wav"

    if not toml_path.exists():
        raise FileNotFoundError(f"profile config not found: {toml_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"reference audio not found: {audio_path}")

    with open(toml_path, "rb") as f:
        data = tomli.load(f)

    return ProfileConfig(**data), audio_path
