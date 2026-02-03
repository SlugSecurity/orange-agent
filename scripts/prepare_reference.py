"""
takes any audio/video file, transcribes it, and converts it to the format
qwen3 tts expects for voice cloning. outputs a reference.wav and prints
the transcript for your profile.toml.

usage: python scripts/prepare_reference.py input.mp3 --profile tate
       python scripts/prepare_reference.py clip.mp4 --profile tate --language en
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel


SAMPLE_RATE = 24000


def convert_to_wav(input_path: str, output_path: str):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", input_path,
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-sample_fmt", "s16",
            output_path,
        ],
        check=True,
        capture_output=True,
    )


def transcribe(audio_path: str, model_name: str, language: str) -> str:
    model = WhisperModel(model_name, device="cuda", compute_type="float16")

    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]

    segments, _ = model.transcribe(audio, language=language, beam_size=1)

    parts = []
    for seg in segments:
        text = seg.text.strip()
        if text and seg.no_speech_prob < 0.9:
            parts.append(text)

    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="prepare reference audio for voice cloning")
    parser.add_argument("input", help="input audio/video file")
    parser.add_argument("--profile", required=True, help="profile name, saves to profiles/<name>/reference.wav")
    parser.add_argument("--language", default="en", help="language code for transcription")
    parser.add_argument("--model", default="distil-large-v3", help="whisper model for transcription")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"file not found: {input_path}")
        sys.exit(1)

    profile_dir = Path("profiles") / args.profile
    profile_dir.mkdir(parents=True, exist_ok=True)
    output_path = profile_dir / "reference.wav"

    print(f"converting {input_path} to mono {SAMPLE_RATE}Hz wav...")
    convert_to_wav(str(input_path), str(output_path))

    audio, sr = sf.read(str(output_path), dtype="float32")
    duration = len(audio) / sr
    print(f"saved {output_path} ({duration:.1f}s)")

    print("transcribing...")
    transcript = transcribe(str(output_path), args.model, args.language)
    print()
    print(f"transcript: {transcript}")
    print()
    print("add this to your profile.toml:")
    print(f'voice_transcript = "{transcript}"')


if __name__ == "__main__":
    main()
