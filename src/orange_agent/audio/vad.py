from __future__ import annotations

import numpy as np
import torch
from silero_vad import load_silero_vad


class VoiceActivityDetector:
    def __init__(self, threshold: float = 0.5, sample_rate: int = 16000):
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.model = load_silero_vad()

    def is_speech(self, chunk: np.ndarray) -> bool:
        if chunk.ndim > 1:
            chunk = chunk[:, 0]

        tensor = torch.from_numpy(chunk).float()
        confidence = self.model(tensor, self.sample_rate).item()
        return confidence >= self.threshold

    def reset(self):
        self.model.reset_states()
