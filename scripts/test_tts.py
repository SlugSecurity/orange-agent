"""
usage: python scripts/test_tts.py --profile tate "text to speak"
       python scripts/test_tts.py --profile tate --generate --scenario "voice call"
       python scripts/test_tts.py --profile tate -o output.wav "text"
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import sounddevice as sd
import soundfile as sf
from openai import OpenAI

from orange_agent.config import load_config, load_profile
from orange_agent.llm.brain import BASE_VOICE_PROMPT
from orange_agent.tts.engine import TTSEngine


def generate_phrase(config, profile, scenario: str = "") -> str:
    if config.llm.provider == "ollama":
        client = OpenAI(
            base_url=config.llm.ollama.base_url,
            api_key="ollama",
        )
    elif config.llm.provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        client = OpenAI(
            base_url=config.llm.openrouter.base_url,
            api_key=api_key,
        )
    else:
        raise ValueError(f"unknown provider: {config.llm.provider}")

    parts = [BASE_VOICE_PROMPT]
    if scenario:
        parts.append(scenario)
    parts.append(profile.personality_prompt)
    system_prompt = "\n\n".join(parts)

    response = client.chat.completions.create(
        model=config.llm.model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Say something."},
        ],
    )

    return response.choices[0].message.content or ""


def main():
    parser = argparse.ArgumentParser(description="test tts with a profile")
    parser.add_argument("text", nargs="*")
    parser.add_argument("--profile", required=True, help="profile name from profiles/")
    parser.add_argument("--generate", action="store_true", help="generate a phrase via LLM instead of providing text")
    parser.add_argument("--scenario", default="", help="scenario context for --generate")
    parser.add_argument("-o", "--output", help="save to wav file")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()

    if not args.text and not args.generate:
        parser.error("provide text or use --generate")

    config = load_config()
    profile, reference_audio = load_profile(args.profile)

    if args.generate:
        print("generating phrase...")
        text = generate_phrase(config, profile, args.scenario)
    else:
        text = " ".join(args.text)

    print(f"text: {text}")

    print("loading tts...")
    tts = TTSEngine(config.tts, device=config.device.cuda_device)
    tts.load_voice_profile(reference_audio, profile.voice_transcript)

    print("synthesizing...")
    audio, sr = tts.synthesize(text)
    print(f"done ({len(audio) / sr:.1f}s)")

    if args.output:
        sf.write(args.output, audio, sr)
        print(f"saved {args.output}")

    if not args.no_play:
        sd.play(audio, samplerate=sr)
        sd.wait()


if __name__ == "__main__":
    main()
