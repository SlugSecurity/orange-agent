"""
usage: python scripts/record_reference.py              (record 10s, save as reference.wav)
       python scripts/record_reference.py -d 20        (record 20s)
       python scripts/record_reference.py -n myvoice   (save as myvoice.wav)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import sounddevice as sd
import soundfile as sf

VOICE_DIR = Path("voice_profiles")
SAMPLE_RATE = 44100


def main():
    parser = argparse.ArgumentParser(
        description="record reference audio for voice cloning"
    )
    parser.add_argument("-n", "--name", default="reference")
    parser.add_argument("-d", "--duration", type=int, default=10)
    args = parser.parse_args()

    VOICE_DIR.mkdir(exist_ok=True)
    output_path = VOICE_DIR / f"{args.name}.wav"

    print(f"will record {args.duration}s at {SAMPLE_RATE}Hz")
    print("speak clearly with minimal background noise")
    print()
    input("press enter when ready...")

    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    print("recording...")
    audio = sd.rec(
        int(args.duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    sf.write(str(output_path), audio, SAMPLE_RATE)
    print(f"saved {output_path} ({args.duration}s)")
    print()
    print("now set these in config.toml:")
    print(f'  voice_profile = "{output_path}"')
    print(f'  voice_transcript = "<exact words you spoke>"')


if __name__ == "__main__":
    main()
