"""Command-line entry point for the zero-shot manipulation demo."""

from __future__ import annotations

import argparse
import json

from core.config import load_config
from core.evaluate import run_episode, run_interactive_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot robotic manipulation via LLM.")
    parser.add_argument(
        "--task",
        default="Put the red cube into the tray.",
        help="Natural-language manipulation instruction.",
    )
    parser.add_argument("--gui", action="store_true", help="Render the PyBullet GUI.")
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Keep one simulation alive and accept multiple tasks from stdin.",
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "openai"],
        default=None,
        help="Planner backend. Defaults to LLM_PROVIDER or mock.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()

    sim_config = config.sim.__class__(**{**config.sim.__dict__, "gui": args.gui or config.sim.gui})
    llm_provider = args.provider or config.llm.provider
    llm_config = config.llm.__class__(**{**config.llm.__dict__, "provider": llm_provider})
    config = config.__class__(llm=llm_config, sim=sim_config)

    if args.interactive:
        run_interactive_session(config)
    else:
        report = run_episode(args.task, config)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
