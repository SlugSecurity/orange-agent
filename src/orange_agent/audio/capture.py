from __future__ import annotations

import queue
import subprocess
import threading

import numpy as np


CAPTURE_RATE = 48000
CAPTURE_CHANNELS = 2
CHUNK_FRAMES = 1536
BYTES_PER_CHUNK = CHUNK_FRAMES * CAPTURE_CHANNELS * 4


class AudioCapture:
    def __init__(self, device_name: str = "BotSpeaker"):
        self.source = f"{device_name}.monitor"
        self.queue: queue.Queue[np.ndarray] = queue.Queue()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def _reader(self):
        assert self._process is not None
        try:
            while not self._stop_event.is_set():
                data = self._process.stdout.read(BYTES_PER_CHUNK)
                if not data:
                    break
                chunk = np.frombuffer(data, dtype=np.float32).reshape(
                    -1, CAPTURE_CHANNELS
                )
                self.queue.put(chunk)
        except (OSError, ValueError):
            pass

    def start(self):
        self._stop_event.clear()
        self._process = subprocess.Popen(
            [
                "parec",
                "--device",
                self.source,
                "--format=float32le",
                f"--rate={CAPTURE_RATE}",
                f"--channels={CAPTURE_CHANNELS}",
                "--raw",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()

        if self._process is not None:
            try:
                self._process.stdout.close()
            except OSError:
                pass

            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None

        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def get_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self):
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
