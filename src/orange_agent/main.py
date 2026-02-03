from __future__ import annotations

import argparse

from orange_agent.config import load_config, load_profile
from orange_agent.console import log
from orange_agent.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description="orange-agent voice pipeline")
    parser.add_argument("--profile", required=True, help="profile name from profiles/")
    parser.add_argument(
        "--scenario", default="", help="scenario context for the conversation"
    )
    parser.add_argument("--config", default="config.toml", help="config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    profile, reference_audio = load_profile(args.profile)

    log("main", f"profile={args.profile} llm={config.llm.provider}/{config.llm.model}")
    log(
        "main",
        f"capture={config.audio.capture_device} output={config.audio.output_device}",
    )

    pipeline = Pipeline(config, profile, reference_audio, scenario=args.scenario)
    pipeline.run()


if __name__ == "__main__":
    main()
