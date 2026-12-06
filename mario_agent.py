import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path

import gymnasium as gym
import requests

from game_harness.agent import Agent
from game_harness.environment import MarioEnvironment
from game_harness.memory import Memory
from game_harness.model import ModelClient
from game_harness.recorder import Recorder

PROMPT_PATH = Path(__file__).with_name("system_prompt.txt")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive, finite number of seconds")
    return number


def temperature(value):
    number = float(value)
    if not 0 <= number <= 2:
        raise argparse.ArgumentTypeError("must be from 0 to 2")
    return number


def image_size(value):
    text = value.strip().lower()
    if text == "native":
        return None
    parts = text.split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("must be WxH (e.g. 192x192) or native")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError("must be WxH (e.g. 192x192) or native") from None
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("width and height must be positive integers")
    return width, height


def parse_args():
    parser = argparse.ArgumentParser(description="Run a visual, model-only game learning experiment.")
    parser.add_argument("--env", default="SuperMarioBros-1-1-v0", help="Gymnasium environment ID")
    parser.add_argument("--display", choices=("human", "none"), default="human")
    parser.add_argument("--window-scale", type=positive_int, default=4)
    parser.add_argument("--fps", type=positive_int, default=60, help="target live display FPS (default: 60)")
    parser.add_argument("--observation-frames", type=int, choices=(1, 2, 3), default=2,
                        help="images per action decision after the opening frames (default: 2)")
    parser.add_argument("--image-size", type=image_size, default=(192, 192),
                        help="model input image WxH or native to keep emulator resolution (default: 192x192)")
    parser.add_argument("--max-decisions", type=positive_int, help="total successful action decisions across attempts")
    parser.add_argument("--max-attempts", type=positive_int, help="stop after this many attempts")
    parser.add_argument("--reflect-every", type=positive_int, default=20,
                        help="reflect every N actions during an attempt (default: 20)")
    parser.add_argument("--format-retries", type=nonnegative_int, default=2)
    parser.add_argument("--memory-file", type=Path, help="persistent memory JSON (default: memory/<env>.json)")
    parser.add_argument("--reset-memory", action="store_true", help="clear persistent memory before this run")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL") or "http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default=os.getenv("LLM_MODEL") or "mario-vlm")
    parser.add_argument("--timeout", type=positive_seconds, default=120)
    parser.add_argument("--temperature", type=temperature, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        prompt = PROMPT_PATH.read_bytes().decode("utf-8")
        with (
            closing(ModelClient(args.base_url, args.model, args.timeout, os.getenv("LLM_API_KEY"))) as model,
            closing(MarioEnvironment(args.env, args.display == "human", args.window_scale, args.fps)) as env,
        ):
            memory_path = args.memory_file or Path("memory") / (args.env.replace("/", "_") + ".json")
            memory = Memory(memory_path, reset=args.reset_memory)
            recorder = Recorder(args.runs_dir, prompt, {
                "model": model.name, "endpoint": model.url, "environment": args.env,
                "memory_file": str(memory.path), "memory_reset": args.reset_memory,
                "initial_memory": memory.snapshot(), "options": {
                    key: value for key, value in vars(args).items() if not isinstance(value, Path)
                },
            })
            agent = Agent(env, model, memory, recorder, prompt, args)
            print(f"{args.env} | {model.name} | {model.url}", flush=True)
            print(f"Audit log: {recorder.path}", flush=True)
            result = "error"
            try:
                result = agent.run()
            except KeyboardInterrupt:
                result = "interrupted"
                raise
            finally:
                if agent.evaluation.attempts and agent.evaluation.current["outcome"] == "in_progress":
                    attempt = agent.evaluation.current
                    attempt["outcome"] = result
                    recorder.event("attempt_end", **attempt)
                summary = agent.evaluation.summary()
                summary["result"] = result
                recorder.finish(summary)
                print(json.dumps({key: value for key, value in summary.items() if key != "by_attempt"},
                                 ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (gym.error.Error, RuntimeError, ValueError, OSError, requests.RequestException) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
