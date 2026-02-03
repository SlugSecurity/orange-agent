from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

from orange_agent.config import TTSConfig
from orange_agent.console import log


class TTSEngine:
    def __init__(self, config: TTSConfig, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.voice_prompt = None

        try:
            import flash_attn

            attn = "flash_attention_2"
        except ImportError:
            attn = "sdpa"

        self.model = Qwen3TTSModel.from_pretrained(
            config.model,
            device_map=device,
            dtype=torch.bfloat16,
            attn_implementation=attn,
        )

    def load_voice_profile(self, audio_path: str | Path, transcript: str):
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"voice profile not found: {audio_path}")

        if not transcript:
            raise ValueError("voice transcript required for voice cloning")

        self.voice_prompt = self.model.create_voice_clone_prompt(
            ref_audio=str(audio_path),
            ref_text=transcript,
        )
        log("tts", f"voice profile loaded from {audio_path}")

    def synthesize(
        self, text: str, language: str = "English"
    ) -> tuple[np.ndarray, int]:
        if self.voice_prompt is None:
            raise RuntimeError("call load_voice_profile() before synthesize()")

        wavs, sr = self.model.generate_voice_clone(
            text=text,
            language=language,
            voice_clone_prompt=self.voice_prompt,
        )

        return wavs[0], sr
