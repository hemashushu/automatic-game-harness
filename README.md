<h1 align="center">Automatic Game Harness</h1>

<p align="center">
  <em>A vision-only, self-exploring game agent that learns through reflection and memory.</em>
</p>

<p align="center">
  <img src="assets/banner.svg" width="460" height="200" alt="Hand-drawn game research workstation in soft cream colors, with an observation eye, a controller, and a memory notebook connected in a reflection loop">
</p>

<p align="center">
  <a href="#setup">Quick Start</a> ·
  <a href="DESIGN.md">Experiment Design</a> ·
  <a href="CLI.md">CLI Reference</a>
</p>

This is an experimental harness that tests whether a vision-language model can figure out how to play a video game on its own. Running on an NES emulator (starting with Super Mario Bros. 1-1), the model sees screenshots, chooses controller buttons and hold durations, reflects on what happened, and builds up written memory notes across attempts—all without weight updates or game-specific hints.

## Architecture

![Game harness architecture showing the live controller loop, the model API, reflection and memory, and the audit and evaluation outputs](architecture.png)

## Memory system

![Memory and reflection system showing periodic, milestone, and attempt-end triggers, non-privileged context, incremental note patches, and the three-layer memory loop](memory_system.png)

## Setup

Install dependencies from the repository root using `uv` and Python 3.13:

```bash
uv sync --locked --python 3.13
```

## Running the agent

The agent talks to any OpenAI-compatible Chat Completions API that supports multiple image inputs and `json_schema` structured outputs. That can be a local inference server (such as llama.cpp, vLLM, or Unsloth Studio) or a remote API provider.

> [!IMPORTANT]
> Turn off your model's thinking/reasoning mode on the API or inference server before running. Leaving thinking enabled makes every game step wait much longer and can interfere with returning clean, compact JSON actions.

For example, to connect to a local inference API on port `8888`:

```bash
LLM_API_KEY="your-api-key" uv run --locked --python 3.13 mario_agent.py \
  --base-url http://localhost:8888/ \
  --model unsloth/Qwen3.5-9B-GGUF:Q6_K
```

By default, this opens a live game window, sends two resized `192×192` screenshots per decision (`t-8` and `t`), and pauses the game while waiting for the model's response. Close the window or press `Ctrl+C` to stop.

If you want to run a controlled experiment without a display window and with fixed limits and a fresh memory file:

```bash
LLM_API_KEY="your-api-key" uv run --locked --python 3.13 mario_agent.py \
  --base-url http://localhost:8888/ \
  --model unsloth/Qwen3.5-9B-GGUF:Q6_K \
  --display none --max-attempts 10 --max-decisions 500 \
  --memory-file memory/trial-a.json --reset-memory --runs-dir runs/trial-a
```

## Outputs

- **Memory**: Long-term `episodic` and `semantic` notes are saved to `memory/<env>.json` (or `--memory-file`) and reused on the next run unless `--reset-memory` is passed.
- **Audit logs**: Each run writes a folder under `runs/` with `summary.json` (outcomes, furthest distance, and average latency), `events.jsonl` (full trace of every prompt, response, action, and memory update), and `frames/`.

For all flags and environment variables, see [CLI.md](CLI.md). For the rules and mechanics of the experiment, see [DESIGN.md](DESIGN.md).

## Tests

Run the unit test suite from the repository root:

```bash
uv run --locked --python 3.13 -m unittest discover -s tests -v
```
