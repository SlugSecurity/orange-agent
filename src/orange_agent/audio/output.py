from __future__ import annotations

import subprocess
import threading

import numpy as np


OUTPUT_RATE = 48000


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio

    ratio = dst_rate / src_rate
    n_out = int(len(audio) * ratio)
    indices = np.arange(n_out) / ratio
    indices = np.clip(indices, 0, len(audio) - 1)

    idx_floor = np.floor(indices).astype(np.int64)
    idx_ceil = np.minimum(idx_floor + 1, len(audio) - 1)
    frac = (indices - idx_floor).astype(np.float32)

    return audio[idx_floor] * (1 - frac) + audio[idx_ceil] * frac


class AudioOutput:
    def __init__(self, output_device: str = "BotMic", monitor_device: str = ""):
        self.sink_name = output_device
        self.monitor_device = monitor_device or "@DEFAULT_SINK@"
        self._playing = False
        self._stop_event = threading.Event()
        self._procs: list[subprocess.Popen] = []
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play(self, audio: np.ndarray, sample_rate: int):
        self._stop_event.clear()
        self._playing = True
        procs: list[subprocess.Popen] = []

        try:
            resampled = resample_linear(audio, sample_rate, OUTPUT_RATE)
            pcm = resampled.astype(np.float32).tobytes()

            bot_proc = subprocess.Popen(
                [
                    "pacat",
                    "--device",
                    self.sink_name,
                    "--format=float32le",
                    f"--rate={OUTPUT_RATE}",
                    "--channels=1",
                    "--raw",
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            procs.append(bot_proc)

            if self.monitor_device:
                monitor_proc = subprocess.Popen(
                    [
                        "pacat",
                        "--device",
                        self.monitor_device,
                        "--format=float32le",
                        f"--rate={OUTPUT_RATE}",
                        "--channels=1",
                        "--raw",
                    ],
                    stdin=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                procs.append(monitor_proc)

            with self._lock:
                self._procs = list(procs)

            chunk_bytes = OUTPUT_RATE * 4 // 10
            offset = 0
            while offset < len(pcm) and not self._stop_event.is_set():
                end = offset + chunk_bytes
                try:
                    for proc in procs:
                        proc.stdin.write(pcm[offset:end])
                except (BrokenPipeError, OSError):
                    break
                offset = end

            stopped = self._stop_event.is_set()

            for proc in procs:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

            if stopped:
                for proc in procs:
                    proc.terminate()

            for proc in procs:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        finally:
            with self._lock:
                self._procs = []
            self._playing = False

    def stop(self):
        self._stop_event.set()

        with self._lock:
            for proc in self._procs:
                try:
                    proc.terminate()
                except OSError:
                    pass
