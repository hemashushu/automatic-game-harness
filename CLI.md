# CLI Reference

Run `cli.py` from the repository root:

```text
uv run --locked --python 3.13 cli.py [OPTIONS]
```

All options are optional. Run `uv run --locked --python 3.13 cli.py --help` to print the built-in help message.

## Common examples

Connect to a local OpenAI-compatible API:

```bash
LLM_API_KEY="your-api-key" uv run --locked --python 3.13 cli.py \
  --base-url http://localhost:8888/ \
  --model unsloth/Qwen3.5-9B-GGUF:Q6_K
```

Connect to DeepSeek (`deepseek-flash`) with `json_object` format, thinking disabled for decisions, and thinking enabled for reflections:

```bash
LLM_API_KEY="your-deepseek-key" uv run --locked --python 3.13 cli.py \
  --base-url https://api.deepseek.com \
  --model deepseek-flash \
  --response-format json_object \
  --extra-body '{"thinking":{"type":"disabled"}}' \
  --reflection-extra-body '{"thinking":{"type":"enabled"}}'
```

Run headless with fixed attempt/decision limits and an isolated memory file:

```bash
uv run --locked --python 3.13 cli.py \
  --display none --max-attempts 5 --max-decisions 300 \
  --memory-file memory/trial-a.json --reset-memory --runs-dir runs/trial-a
```

Resize screenshots to `192x192` or drop to 2 images per decision for lower latency:

```bash
uv run --locked --python 3.13 cli.py --observation-frames 2 --image-size 192x192
```

## Game and display options

| Option | Default | Description |
| --- | --- | --- |
| `--env ENV` | `SuperMarioBros-1-1-v0` | Gymnasium environment ID to run (for example, `SuperMarioBros-1-2-v0`). |
| `--display {human,none}` | `human` | Show the live game window (`human`) or run headless without a window (`none`). |
| `--window-scale N` | `4` | Scale factor for the live window. At `4`, the 256×240 NES screen opens at 1024×960. |
| `--fps N` | `60` | Target frame rate while executing an action in `human` mode. Simulation pauses during model inference. |
| `--observation-frames {1,2,3}` | `3` | Max screenshots sent per action decision using a multi-scale window scaled to prior action duration: `1` (`t`), `2` (`t-12..24`, `t`), or `3` (`t-16..24`, `t-6..8`, `t`). |
| `--image-size {WxH,native}` | `native` | Keep the emulator's original resolution (`native`), or resize screenshots sent to the model to `WxH` (for example, `192x192`). |

## Experiment limits

| Option | Default | Description |
| --- | --- | --- |
| `--max-attempts N` | 99 | Stop after running at most `N` attempts. |
| `--max-decisions N` | Unlimited | Stop after `N` accepted action decisions across all attempts. |
| `--reflect-every N` | `20` | Trigger a `periodic_reflection` every `N` accepted actions within an attempt. |
| `--format-retries N` | `2` | Retry up to `N` extra times when the model returns invalid JSON or illegal values. |

Reflections and retries also count toward `inference_calls` in `summary.json`. A run ends when the game is cleared, `--max-attempts` or `--max-decisions` is reached, decision retries run out, the API fails, or you press `Ctrl+C` / close the window (if reflection format retries run out, that reflection is skipped and the run continues).

## Model API connection

The target endpoint must be an OpenAI-compatible Chat Completions API that accepts multiple `image_url` inputs. Requests always set `"stream": false`.

| Option / Env Var | Default | Description |
| --- | --- | --- |
| `--base-url URL` / `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | API base URL. `/v1` is appended automatically if missing, then `/chat/completions` is called. |
| `--model MODEL` / `LLM_MODEL` | `mario-vlm` | Model name or ID expected by the API server. |
| `LLM_API_KEY` | Unset | Bearer token sent in the `Authorization` header when set. |
| `--timeout SECONDS` | `120` | HTTP read timeout in seconds (connection timeout is fixed at 5 seconds). |
| `--temperature NUMBER` | `0.5` | Sampling temperature from `0` to `2`. |
| `--response-format {json_schema,json_object,none}` | `json_schema` | Structured output mode. Use `json_object` for APIs (like DeepSeek) that do not support `json_schema`. |
| `--extra-body JSON` | Unset (local: `enable_thinking: false`) | Extra JSON object merged into every request body (for example, `'{"thinking":{"type":"disabled"}}'`). When both `--extra-body` and `--reflection-extra-body` are omitted and `--base-url` targets a local/LAN host, defaults to `{"chat_template_kwargs":{"enable_thinking":false}}`; pass `'{}'` to leave server defaults unchanged. |
| `--reflection-extra-body JSON` | Unset (local: `enable_thinking: true`) | Extra JSON object merged into reflection requests only (overrides `--extra-body` keys). When both `--extra-body` and `--reflection-extra-body` are omitted on a local/LAN `--base-url`, defaults to `{"chat_template_kwargs":{"enable_thinking":true}}`. |
| `--decision-max-tokens N` | `768` | `max_tokens` budget for decision requests (auto-raised to `3072` when reasoning output or `finish_reason="length"` truncation is detected). |
| `--reflection-max-tokens N` | `8192` | `max_tokens` budget for reflection requests (increase if thinking mode truncates output). |
| `--adaptive-thinking` / `--no-adaptive-thinking` | Enabled | Temporarily apply `--reflection-extra-body` on stalled, post-surprise, or recurring failure-zone decisions (capped at `3072` `max_tokens`). |

Command-line flags (`--base-url`, `--model`) override `LLM_BASE_URL` and `LLM_MODEL`.

## Memory, logs, and help

| Option | Default | Description |
| --- | --- | --- |
| `--memory-file PATH` | `memory/<env>.json` | JSON file used to load and save `episodic` and `semantic` notes (`/` in `<env>` becomes `_`). |
| `--reset-memory` | Off | Clear the selected memory file before starting the run. |
| `--runs-dir PATH` | `runs` | Root directory where per-run folders (`events.jsonl`, `frames/`, `summary.json`) are saved. |
| `-h`, `--help` | Off | Show command-line help and exit. |

See [DESIGN.md](DESIGN.md) for how the observation loop, reflection triggers, and memory layers work.
