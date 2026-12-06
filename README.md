# Automatic Game Harness

Can a general-purpose vision-language model get better at a game by playing, reflecting, and remembering what happened? This project studies that question in an NES emulator, starting with Super Mario Bros. 1-1. The model chooses the buttons and how long to hold them. The harness shows the game, applies those inputs, and records the results. Learning in this experiment comes from the model's own notes while its weights stay fixed.

## Architecture

![Game harness architecture showing the live controller loop, the model server, reflection and memory, and the audit and evaluation outputs](architecture.png)

## Quick start

Run these commands from the repository root. The local setup uses `uv`, Python 3.13, and a vision-capable `llama-server`.

```bash
uv sync --locked --python 3.13
```

Download the following two files into `models/`, or use the copies you already have. [Qwen's GGUF files on Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/main) · [ModelScope mirror](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF)

- `Qwen3VL-4B-Instruct-Q4_K_M.gguf`
- `mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf`

Start the model server in the first terminal and leave it running. An existing server at the same address with the same model alias can be reused.

```bash
llama-server \
  -m models/Qwen3VL-4B-Instruct-Q4_K_M.gguf \
  --mmproj models/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf \
  --alias mario-vlm --reasoning off -fa on -c 2048 -ub 1024 -np 1 \
  --host 127.0.0.1 --port 8080
```

Once the server is ready, start the agent in a second terminal from the same directory.

```bash
uv run --locked --python 3.13 mario_agent.py
```

The default run opens a live 1-1 window and connects to `http://127.0.0.1:8080/v1` as `mario-vlm`. The game pauses during inference and resumes when the model supplies a valid action. Close the window or press `Ctrl+C` to stop. For another provider, use a Chat Completions endpoint that accepts multiple images and JSON Schema. Connection options and environment variables are listed in the [CLI reference](CLI.md).

## Run a controlled experiment

For an independent run, choose a separate memory file and a fixed budget. The following example starts with empty memory, runs headless, and stops after at most three attempts or 300 accepted action decisions.

```bash
uv run --locked --python 3.13 mario_agent.py \
  --display none --max-attempts 3 --max-decisions 300 \
  --memory-file memory/control-a.json --reset-memory --runs-dir runs/control-a
```

Each action decision gets up to two screenshots resized to 192 × 192 by default. Use `--observation-frames 3` for a three-image comparison, `--observation-frames 1` for a single frame, and `--image-size native` to keep full emulator resolution. Both multi-frame settings cover the same range of recent game frames when enough history is available. The reflection schedule and observation format are described in the [design](DESIGN.md).

By default, episodic and semantic notes are stored in `memory/<environment-id>.json` when the model updates them. Reuse the file to carry those notes into another run. The agent prints the path to its audit directory under `runs/`. Start with `summary.json` for outcomes and timings. Use `events.jsonl` and `call_id` to trace a controller action back to the model response, screenshots, and memory that informed it.

## Development

Run the tests from the repository root.

```bash
uv run --locked --python 3.13 -m unittest discover -s tests -v
```

The tests exercise the response format, action execution, reflection and memory persistence, and behavior when the model service fails. See the [design](DESIGN.md) for the rules that a valid experiment must preserve.
