import argparse
from contextlib import closing
import ipaddress
import json
import math
import os
from pathlib import Path
from urllib.parse import urlparse

import gymnasium as gym
import requests

from game_harness.agent import (
    Agent,
    DEFAULT_DECISION_MAX_TOKENS,
    DEFAULT_REFLECTION_MAX_TOKENS,
    detect_thinking_state,
)
from game_harness.environment import MarioEnvironment
from game_harness.memory import Memory
from game_harness.model import ModelClient
from game_harness.recorder import Recorder

DECISION_PROMPT_PATH = Path(__file__).with_name("decision_prompt.txt")
REFLECTION_PROMPT_PATH = Path(__file__).with_name("reflection_prompt.txt")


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


RESERVED_BODY_KEYS = frozenset({"model", "messages", "stream", "response_format"})


def json_object_arg(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        raise argparse.ArgumentTypeError("must be a JSON object") from None
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    disallowed = sorted(RESERVED_BODY_KEYS.intersection(parsed))
    if disallowed:
        raise argparse.ArgumentTypeError(
            f"cannot override reserved field(s): {', '.join(disallowed)}"
        )
    return parsed


def is_local_base_url(base_url):
    """Return True when base_url targets a local or LAN host (e.g. llama-server)."""
    host = (urlparse(base_url).hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host == "localhost" or host.endswith((".localhost", ".local")):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a visual, model-only game learning experiment.")
    parser.add_argument("--env", default="SuperMarioBros-1-1-v0", help="Gymnasium environment ID")
    parser.add_argument("--display", choices=("human", "none"), default="human")
    parser.add_argument("--window-scale", type=positive_int, default=4)
    parser.add_argument("--fps", type=positive_int, default=60, help="target live display FPS (default: 60)")
    parser.add_argument("--observation-frames", type=int, choices=(1, 2, 3), default=3,
                        help="images per action decision after the opening frames (default: 3)")
    parser.add_argument("--image-size", type=image_size, default=None,
                        help="model input image WxH or native to keep emulator resolution (default: native)")
    parser.add_argument("--max-decisions", type=positive_int, help="total successful action decisions across attempts")
    parser.add_argument("--max-attempts", type=positive_int, default=99, help="stop after this many attempts")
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
    parser.add_argument("--response-format", choices=("json_schema", "json_object", "none"), default="json_schema",
                        help="Chat Completions response_format mode (default: json_schema)")
    parser.add_argument("--extra-body", type=json_object_arg, default=None,
                        help="extra JSON object merged into every request body (local endpoints default to disabling thinking)")
    parser.add_argument("--reflection-extra-body", type=json_object_arg, default=None,
                        help="extra JSON object merged into reflection requests, overriding --extra-body keys (local endpoints default to enabling thinking)")
    parser.add_argument("--decision-max-tokens", type=positive_int, default=DEFAULT_DECISION_MAX_TOKENS,
                        help=f"max_tokens for decision requests (default: {DEFAULT_DECISION_MAX_TOKENS}; auto-raised on reasoning/truncation)")
    parser.add_argument("--reflection-max-tokens", type=positive_int, default=DEFAULT_REFLECTION_MAX_TOKENS,
                        help=f"max_tokens for reflection requests (default: {DEFAULT_REFLECTION_MAX_TOKENS})")
    parser.add_argument("--adaptive-thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="temporarily apply --reflection-extra-body on stalled/high-risk decisions (default: enabled)")
    args = parser.parse_args(argv)
    if args.extra_body is None and args.reflection_extra_body is None and is_local_base_url(args.base_url):
        args.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        args.reflection_extra_body = {"chat_template_kwargs": {"enable_thinking": True}}
    return args


def main():
    args = parse_args()
    try:
        prompts = {
            "decision": DECISION_PROMPT_PATH.read_bytes().decode("utf-8"),
            "reflection": REFLECTION_PROMPT_PATH.read_bytes().decode("utf-8"),
        }
        with (
            closing(ModelClient(args.base_url, args.model, args.timeout, os.getenv("LLM_API_KEY"))) as model,
            closing(MarioEnvironment(args.env, args.display == "human", args.window_scale, args.fps)) as env,
        ):
            memory_path = args.memory_file or Path("memory") / (args.env.replace("/", "_") + ".json")
            memory = Memory(memory_path, reset=args.reset_memory)
            recorder = Recorder(args.runs_dir, prompts, {
                "model": model.name, "endpoint": model.url, "environment": args.env,
                "memory_file": str(memory.path), "memory_reset": args.reset_memory,
                "initial_memory": memory.snapshot(), "options": {
                    key: value for key, value in vars(args).items() if not isinstance(value, Path)
                },
            })
            agent = Agent(env, model, memory, recorder, prompts, args)
            print(f"{args.env} | {model.name} | {model.url}", flush=True)
            print(f"Audit log: {recorder.path}", flush=True)
            decision_thinking = detect_thinking_state(args.extra_body)
            merged_reflection_extra = dict(args.extra_body or {})
            merged_reflection_extra.update(args.reflection_extra_body or {})
            reflection_thinking = detect_thinking_state(merged_reflection_extra)
            adaptive_active = bool(args.adaptive_thinking and args.reflection_extra_body)
            print(
                f"Modes: decision thinking={decision_thinking} | "
                f"reflection thinking={reflection_thinking} | "
                f"adaptive-thinking={'on' if adaptive_active else 'off'}",
                flush=True,
            )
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
