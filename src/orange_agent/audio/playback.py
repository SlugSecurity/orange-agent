from __future__ import annotations

import numpy as np
import sounddevice as sd


class AudioPlayer:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def play(
        self, audio: np.ndarray, sample_rate: int | None = None, blocking: bool = True
    ):
        sr = sample_rate or self.sample_rate
        sd.play(audio, samplerate=sr)
        if blocking:
            sd.wait()

    def stop(self):
        sd.stop()
