from __future__ import annotations

import enum
import time
import threading
from pathlib import Path

import numpy as np

from orange_agent.audio.capture import AudioCapture, CAPTURE_RATE
from orange_agent.audio.output import AudioOutput, resample_linear
from orange_agent.audio.vad import VoiceActivityDetector
from orange_agent.config import Config, ProfileConfig
from orange_agent.console import log, heard, reply, timing, warn, debug
from orange_agent.llm.brain import Brain
from orange_agent.stt.transcriber import Transcriber
from orange_agent.tts.engine import TTSEngine


TARGET_RATE = 16000
BARGE_IN_THRESHOLD = 0.6


class State(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    SILENCE_WAIT = "silence_wait"
    BATCH_WAIT = "batch_wait"


def to_mono_16k(chunk: np.ndarray) -> np.ndarray:
    if chunk.ndim > 1:
        mono = chunk.mean(axis=1)
    else:
        mono = chunk
    return resample_linear(mono, CAPTURE_RATE, TARGET_RATE)


class Pipeline:
    def __init__(
        self,
        config: Config,
        profile: ProfileConfig,
        reference_audio: Path,
        scenario: str = "",
    ):
        self.config = config
        self.profile = profile
        self._running = False

        audio_cfg = config.audio

        self.capture = AudioCapture(audio_cfg.capture_device)
        self.output = AudioOutput(audio_cfg.output_device, audio_cfg.monitor_device)
        self.vad = VoiceActivityDetector(audio_cfg.vad_threshold, TARGET_RATE)

        self.stt = Transcriber(config.stt, config.device.cuda_device)
        self.brain = Brain(
            config.llm,
            profile.personality_prompt,
            scenario_prompt=scenario,
            api_key=getattr(config, "_openrouter_api_key", None),
        )
        self.tts = TTSEngine(config.tts, config.device.cuda_device)
        self.tts.load_voice_profile(reference_audio, profile.voice_transcript)

        self.silence_duration = audio_cfg.silence_duration
        self.batch_window = audio_cfg.batch_window

        self.state = State.IDLE
        self.segments: list[np.ndarray] = []
        self.current_segment: list[np.ndarray] = []
        self.silence_start: float = 0.0
        self.batch_start: float = 0.0

        self._speech_during_playback: float = 0.0

        self._stt_result: list[str] = []
        self._stt_thread: threading.Thread | None = None

    def run(self):
        self._running = True
        self.capture.start()
        log("pipeline", "listening...")

        try:
            while self._running:
                chunk = self.capture.get_chunk(timeout=0.1)
                if chunk is None:
                    self._check_timeouts()
                    continue

                mono_16k = to_mono_16k(chunk)
                speech = self.vad.is_speech(mono_16k)

                if self.output.is_playing:
                    self._handle_barge_in(speech, len(mono_16k) / TARGET_RATE)
                    continue

                self._process_vad(speech, mono_16k)
                self._check_timeouts()

        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        self._running = False
        self.output.stop()
        self.capture.stop()
        log("pipeline", "stopped")

    def _process_vad(self, speech: bool, chunk: np.ndarray):
        now = time.monotonic()

        if self.state == State.IDLE:
            if speech:
                self.state = State.LISTENING
                self.current_segment.append(chunk)
                debug("vad", "speech start")

        elif self.state == State.LISTENING:
            self.current_segment.append(chunk)
            if not speech:
                self.state = State.SILENCE_WAIT
                self.silence_start = now

        elif self.state == State.SILENCE_WAIT:
            if speech:
                self.state = State.LISTENING
                self.current_segment.append(chunk)
            else:
                self.current_segment.append(chunk)

        elif self.state == State.BATCH_WAIT:
            if speech:
                self.state = State.LISTENING
                self.current_segment.append(chunk)
                debug("vad", "speech start (new segment)")

    def _check_timeouts(self):
        now = time.monotonic()

        if self.state == State.SILENCE_WAIT:
            if now - self.silence_start >= self.silence_duration:
                self._flush_segment()
                self._start_stt_async()
                self.state = State.BATCH_WAIT
                self.batch_start = now

        elif self.state == State.BATCH_WAIT:
            if now - self.batch_start >= self.batch_window:
                self._process_batch()

    def _flush_segment(self):
        if not self.current_segment:
            return

        segment = np.concatenate(self.current_segment)
        self.segments.append(segment)
        self.current_segment.clear()
        debug("pipeline", f"flushed segment ({len(segment) / TARGET_RATE:.1f}s)")

    def _start_stt_async(self):
        if not self.segments:
            return

        audio = np.concatenate(self.segments)
        self.segments.clear()
        t0 = time.monotonic()

        def run():
            text = self.stt.transcribe(audio, TARGET_RATE)
            timing("stt", "transcribed", time.monotonic() - t0)
            if text:
                self._stt_result.append(text)

        self._stt_thread = threading.Thread(target=run, daemon=True)
        self._stt_thread.start()

    def _process_batch(self):
        if self._stt_thread:
            self._stt_thread.join()
            self._stt_thread = None

        if self.segments:
            audio = np.concatenate(self.segments)
            self.segments.clear()
            t0 = time.monotonic()
            text = self.stt.transcribe(audio, TARGET_RATE)
            timing("stt", "transcribed", time.monotonic() - t0)
            if text:
                self._stt_result.append(text)

        self.state = State.IDLE
        self.vad.reset()

        if not self._stt_result:
            debug("pipeline", "no speech recognized")
            return

        full_text = " ".join(self._stt_result)
        self._stt_result.clear()
        heard(full_text)

        t0 = time.monotonic()
        reply_text = self.brain.reply(full_text)
        timing("llm", "replied", time.monotonic() - t0)
        reply(reply_text)

        t0 = time.monotonic()
        audio, sr = self.tts.synthesize(reply_text)
        timing("tts", "synthesized", time.monotonic() - t0)
        self._play_with_barge_in(audio, sr)

    def _play_with_barge_in(self, audio: np.ndarray, sr: int):
        self._speech_during_playback = 0.0
        self.capture.drain()

        play_thread = threading.Thread(
            target=self.output.play,
            args=(audio, sr),
            daemon=True,
        )
        play_thread.start()

        barged = False
        while play_thread.is_alive():
            chunk = self.capture.get_chunk(timeout=0.05)
            if chunk is None:
                continue
            mono_16k = to_mono_16k(chunk)
            speech = self.vad.is_speech(mono_16k)
            if self._check_barge_in(speech, len(mono_16k) / TARGET_RATE):
                self.output.stop()
                barged = True
                break

        if barged:
            self.state = State.LISTENING
            self.current_segment.clear()
            warn("pipeline", "barge-in, stopping playback")
        else:
            self.vad.reset()
            self.capture.drain()

    def _check_barge_in(self, speech: bool, duration: float) -> bool:
        if speech:
            self._speech_during_playback += duration
        else:
            self._speech_during_playback = max(
                0, self._speech_during_playback - duration * 0.5
            )

        return self._speech_during_playback >= BARGE_IN_THRESHOLD

    def _handle_barge_in(self, speech: bool, duration: float):
        if speech:
            self._speech_during_playback += duration
        else:
            self._speech_during_playback = max(
                0, self._speech_during_playback - duration * 0.5
            )

        if self._speech_during_playback >= BARGE_IN_THRESHOLD:
            warn("pipeline", "barge-in, stopping playback")
            self.output.stop()
            self._speech_during_playback = 0.0
            self.state = State.LISTENING
            self.current_segment.clear()
