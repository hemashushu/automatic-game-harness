# Command-line reference

Run the agent from the repository root after starting a compatible model server. See the [quick start](README.md#quick-start) for the local llama.cpp setup.

```text
uv run --locked --python 3.13 mario_agent.py [OPTIONS]
```

All agent arguments are optional flags. The default command opens a live Super Mario Bros. 1-1 window and connects to the local `mario-vlm` model. Run `uv run --locked --python 3.13 mario_agent.py --help` for the terminal reference.

## Example runs

### Watch the agent with three screenshots per decision

```bash
uv run --locked --python 3.13 mario_agent.py --observation-frames 3
```

### Run without a window and set both experiment limits

```bash
uv run --locked --python 3.13 mario_agent.py \
  --display none --max-attempts 3 --max-decisions 300
```

### Start a comparison run with its own empty memory file

```bash
uv run --locked --python 3.13 mario_agent.py \
  --memory-file memory/control-a.json --reset-memory --runs-dir runs/control-a
```

## Game and display options

| Flag | Default | Behavior |
| --- | --- | --- |
| `--env ENV` | `SuperMarioBros-1-1-v0` | Select a Gymnasium environment. Use `SuperMarioBros-1-2-v0` for World 1-2. |
| `--display {human,none}` | `human` | Open a live game window with `human`, or run headless with `none`. |
| `--window-scale N` | `4` | Set the initial window scale as a positive integer. The default 1-1 window is 1024 × 960. |
| `--fps N` | `60` | Set the target frame rate during action execution in window mode. Use a positive integer. The simulator pauses while waiting for the model. |
| `--observation-frames {1,2,3}` | `2` | Set the maximum number of screenshots per action decision. |
| `--image-size {WxH,native}` | `192x192` | Resize screenshots sent to the model to `WxH`, or pass `native` to keep full emulator resolution. |

The default two-image setting samples the current game frame and the frame 8 steps earlier. The three-image setting adds the frame 4 steps earlier, and the single-image setting sends only the current frame. Early in an attempt, the agent sends only distinct frames that are available. Reflection has its own sampling schedule and uses up to three images. The model chooses each action's hold duration, from 1 to 60 game frames.

## Experiment limits

| Flag | Default | Behavior |
| --- | --- | --- |
| `--max-attempts N` | Unlimited | Cap the number of attempts started in a run. Use a positive integer. |
| `--max-decisions N` | Unlimited | Cap accepted action decisions across attempts. Use a positive integer. |
| `--reflect-every N` | `20` | Schedule a reflection every N accepted actions within the current attempt. Use a positive integer. |
| `--format-retries N` | `2` | Allow N additional requests after invalid output from a decision or reflection. Use a nonnegative integer. |

Reflections and format retries count toward recorded inference calls. The decision budget counts accepted actions. When game outcomes or the decision budget end an attempt, the agent requests a final reflection. A clear, an exhausted budget, a model service failure, or exhausted format retries ends the run. Press `Ctrl+C` or close the game window to stop manually.

## Model connection

The server must accept Chat Completions requests with multiple images and JSON Schema response formats.

| Flag or environment variable | Default | Behavior |
| --- | --- | --- |
| `--base-url URL` / `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | Set the base URL. The agent adds `/v1` if needed, then requests `/chat/completions`. |
| `--model MODEL` / `LLM_MODEL` | `mario-vlm` | Select a model name or alias recognized by the server. |
| `LLM_API_KEY` | Unset | Supply a bearer token for servers that require authentication. |
| `--timeout SECONDS` | `120` | Set the HTTP read timeout in seconds. Positive decimals are allowed. The connection timeout is 5 seconds. |
| `--temperature NUMBER` | `0.5` | Set sampling temperature between 0 and 2, inclusive. |

The `--base-url` and `--model` flags take precedence over their corresponding environment variables.

## Memory, logs, and help

| Flag | Default | Behavior |
| --- | --- | --- |
| `--memory-file PATH` | `memory/<environment-id>.json` | Load episodic and semantic memory at startup and save updates to the same file. |
| `--reset-memory` | Off | Empty the selected long-term memory file at startup. Pair it with a dedicated `--memory-file` when starting an independent trial. |
| `--runs-dir PATH` | `runs` | Set the root directory for run artifacts. Each run gets its own subdirectory for the event log, screenshots, prompt copy, and summary. |
| `-h`, `--help` | Off | Show command-line help and exit. |

Relative paths resolve from the working directory. See the [design guide](GAME_HARNESS_DESIGN_GUIDE.md) for the observation format, memory lifecycle, and audit records.
