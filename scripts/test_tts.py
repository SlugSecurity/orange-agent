"""
usage: python scripts/test_tts.py "text to speak"
       python scripts/test_tts.py                     (uses default phrase)
       python scripts/test_tts.py -o output.wav "text" (save to specific file)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import soundfile as sf

from orange_agent.config import load_config
from orange_agent.audio.playback import AudioPlayer
from orange_agent.tts.engine import TTSEngine


def main():
    parser = argparse.ArgumentParser(description="test tts voice cloning")
    parser.add_argument(
        "text",
        nargs="*",
        default=[
            "What is the meaning of life? I think it comes down to discipline, hard work, and never making excuses."
        ],
    )
    parser.add_argument("-o", "--output", default="output.wav")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()

    text = " ".join(args.text)
    config = load_config()

    print("loading tts model...")
    tts = TTSEngine(config.tts, device=config.device.cuda_device)
    tts.load_voice_profile()

    if tts.voice_prompt is None:
        print("no voice profile loaded, exiting")
        sys.exit(1)

    print(f"synthesizing: {text}")
    audio, sr = tts.synthesize(text)

    sf.write(args.output, audio, sr)
    print(f"saved {args.output} ({len(audio) / sr:.1f}s)")

    if not args.no_play:
        player = AudioPlayer(sample_rate=sr)
        player.play(audio, sample_rate=sr, blocking=True)


if __name__ == "__main__":
    main()
