# CLI Reference

Run `mario_agent.py` from the repository root:

```text
uv run --locked --python 3.13 mario_agent.py [OPTIONS]
```

All options are optional. Run `uv run --locked --python 3.13 mario_agent.py --help` to print the built-in help message.

## Common examples

Connect to a local OpenAI-compatible API:

```bash
LLM_API_KEY="your-api-key" uv run --locked --python 3.13 mario_agent.py \
  --base-url http://localhost:8888/ \
  --model unsloth/Qwen3.5-9B-GGUF:Q6_K
```

Run headless with fixed attempt/decision limits and an isolated memory file:

```bash
uv run --locked --python 3.13 mario_agent.py \
  --display none --max-attempts 5 --max-decisions 300 \
  --memory-file memory/trial-a.json --reset-memory --runs-dir runs/trial-a
```

Send 3 full-resolution screenshots per decision instead of the default 2 resized images:

```bash
uv run --locked --python 3.13 mario_agent.py --observation-frames 3 --image-size native
```

## Game and display options

| Option | Default | Description |
| --- | --- | --- |
| `--env ENV` | `SuperMarioBros-1-1-v0` | Gymnasium environment ID to run (for example, `SuperMarioBros-1-2-v0`). |
| `--display {human,none}` | `human` | Show the live game window (`human`) or run headless without a window (`none`). |
| `--window-scale N` | `4` | Scale factor for the live window. At `4`, the 256×240 NES screen opens at 1024×960. |
| `--fps N` | `60` | Target frame rate while executing an action in `human` mode. Simulation pauses during model inference. |
| `--observation-frames {1,2,3}` | `2` | Max screenshots sent per action decision: `1` (`t`), `2` (`t-8`, `t`), or `3` (`t-8`, `t-4`, `t`). |
| `--image-size {WxH,native}` | `192x192` | Resize screenshots sent to the model to `WxH`, or pass `native` to keep the emulator's original resolution. |

## Experiment limits

| Option | Default | Description |
| --- | --- | --- |
| `--max-attempts N` | Unlimited | Stop after running at most `N` attempts. |
| `--max-decisions N` | Unlimited | Stop after `N` accepted action decisions across all attempts. |
| `--reflect-every N` | `20` | Trigger a `periodic_reflection` every `N` accepted actions within an attempt. |
| `--format-retries N` | `2` | Retry up to `N` extra times when the model returns invalid JSON or illegal values. |

Reflections and retries also count toward `inference_calls` in `summary.json`. A run ends when the game is cleared, `--max-attempts` or `--max-decisions` is reached, retries run out, the API fails, or you press `Ctrl+C` / close the window.

## Model API connection

The target endpoint must be an OpenAI-compatible Chat Completions API that accepts multiple `image_url` inputs and `response_format` with `json_schema`.

| Option / Env Var | Default | Description |
| --- | --- | --- |
| `--base-url URL` / `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | API base URL. `/v1` is appended automatically if missing, then `/chat/completions` is called. |
| `--model MODEL` / `LLM_MODEL` | `mario-vlm` | Model name or ID expected by the API server. |
| `LLM_API_KEY` | Unset | Bearer token sent in the `Authorization` header when set. |
| `--timeout SECONDS` | `120` | HTTP read timeout in seconds (connection timeout is fixed at 5 seconds). |
| `--temperature NUMBER` | `0.5` | Sampling temperature from `0` to `2`. |

Command-line flags (`--base-url`, `--model`) override `LLM_BASE_URL` and `LLM_MODEL`.

## Memory, logs, and help

| Option | Default | Description |
| --- | --- | --- |
| `--memory-file PATH` | `memory/<env>.json` | JSON file used to load and save `episodic` and `semantic` notes (`/` in `<env>` becomes `_`). |
| `--reset-memory` | Off | Clear the selected memory file before starting the run. |
| `--runs-dir PATH` | `runs` | Root directory where per-run folders (`events.jsonl`, `frames/`, `summary.json`) are saved. |
| `-h`, `--help` | Off | Show command-line help and exit. |

See [DESIGN.md](DESIGN.md) for how the observation loop, reflection triggers, and memory layers work.
