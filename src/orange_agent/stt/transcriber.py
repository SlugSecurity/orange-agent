from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

from orange_agent.config import STTConfig
from orange_agent.console import debug


class Transcriber:
    def __init__(self, config: STTConfig, device: str = "cuda"):
        self.config = config

        device_index = 0
        if ":" in device:
            device, device_index = device.rsplit(":", 1)
            device_index = int(device_index)

        self.model = WhisperModel(
            config.model,
            device=device,
            device_index=device_index,
            compute_type=config.compute_type,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.ndim > 1:
            audio = audio[:, 0]

        duration = len(audio) / sample_rate
        rms = float(np.sqrt(np.mean(audio**2)))
        debug("stt", f"duration={duration:.2f}s rms={rms:.6f} samples={len(audio)}")

        if duration < 0.3:
            return ""

        if rms < 0.001:
            return ""

        segments, _ = self.model.transcribe(
            audio,
            language=self.config.language,
            beam_size=self.config.beam_size,
        )

        parts = []
        for seg in segments:
            debug(
                "stt",
                f"seg: no_speech={seg.no_speech_prob:.3f} text='{seg.text.strip()}'",
            )
            if seg.no_speech_prob > 0.9:
                continue
            text = seg.text.strip()
            if text:
                parts.append(text)

        return " ".join(parts)
