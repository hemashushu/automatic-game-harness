# Experiment Design

## What this experiment tests

The goal of this project is simple: can a vision-language model learn how to play a video game on its own using only a memory system, without changing its weights and without being told how the game works?

In each run, the model sees the game screen, picks controller buttons, sees what happened next, reflects on its attempts, and writes notes to memory. Over multiple tries, we want to see if those notes help it figure out the controls, avoid traps, and make progress—or even beat the level. Clearing the game is not required for the experiment to be useful; smaller models may never beat a level, and seeing where and why they get stuck is part of the result.

## What the harness gives the model (and what it hides)

To keep the test fair, the harness acts strictly as the eyes, hands, and notebook for the model:

- **Two fixed system prompts ([`decision_prompt.txt`](decision_prompt.txt) and [`reflection_prompt.txt`](reflection_prompt.txt))**: Loaded once at startup and never changed during a run. Neither mentions Mario, enemies, pipes, or any game-specific rules; they only tell the model its general goal, what the input JSON means, and the dedicated JSON format for decisions vs. reflections.
- **Basic game state and screenshots**: Each turn, the model receives recent screenshots (three native-resolution `256×240` images by default: 8 frames ago, 4 frames ago, and the current frame), the attempt number, the current game frame, the status (`in_progress`, `failed`, `cleared`, etc.), `held_buttons` still pressed from the prior action, its own recent actions, and its saved memory notes.
- **No hidden shortcuts or game spoilers**: The harness never reads emulator RAM to give hints, never runs look-ahead simulations or save-state branching, never injects scripted combos, and never overrides the model's button choices. The emulator's horizontal `x_pos` is recorded in the logs for evaluation only—it is never shown to the model.

## How a game step works

1. The game pauses while the model looks at the current state and returns a compact JSON action: which buttons to press (`buttons`) and how many game frames to hold them (`frames`, from 1 to 24). Returning `[]` releases all buttons.
2. Keeping the same button listed across consecutive actions holds that button down continuously without releasing it.
3. The harness runs the emulator one frame at a time for that duration (stopping early if the attempt ends), records the actual frames executed, and pauses again for the next decision.
4. If the model returns invalid JSON or an illegal button combination, the harness sends the error message back and allows a small number of retries (`--format-retries`). If decision retries run out or the API server fails, the run stops; if reflection format retries run out, that reflection is skipped so gameplay continues. When `--reflection-extra-body` is configured, `--adaptive-thinking` (enabled by default) temporarily enables thinking for single high-risk decisions—after a visual stall, right after a `surprise_reflection`, or when approaching a recurring prior failure frame zone—with automatic fallback to base `--extra-body` on retry.

## Reflection and memory

Every so often, the harness asks the model to pause and reflect instead of picking a button:

- **`surprise_reflection`**: Triggered automatically (with cooldown) when an action causes a sharp pure-visual scene/palette transition.
- **`periodic_reflection`**: Every 20 actions by default (`--reflect-every`).
- **`milestone_reflection`**: Once per attempt (after at least 2 completed attempts) if the model survives significantly longer than its previous best (`max(best_prior_frames + 60, int(best_prior_frames * 1.5))`), so it can capture what worked while it is still fresh.
- **`attempt_end_reflection`**: Whenever an attempt ends in a clear, failure, timeout, or budget limit.

During reflection, the model gets up to 3 trailing screenshots (`t-24`, `t-12`, and `t`) plus up to 2 high-change keyframes retained from earlier in the current segment, a compressed log of all actions from frame 0 of the current attempt (`attempt_actions`), and non-privileged history from earlier attempts (`attempt_history`, including past survival frame counts and cumulative `button_counts` so it can notice underused buttons).

The model maintains a four-part structured memory backed by `MemoryStore` (`JsonMemoryStore` in `memory.py`, SQLite-ready):

| Layer | Purpose | How it is stored |
| --- | --- | --- |
| `working` + `goals` | Active tactical scratchpad & hierarchical goals | `working` is session-only (<= 480 chars); `goals` (`g1..`, up to 6) persist in JSON |
| `knowledge` | World facts, map links, item/entity rules, unresolved clues | Saved as structured `{id, title, text, tags, status, evidence_ids}` entries |
| `skills` | Verified reusable multi-step control procedures | Saved as structured `{id, title, text, tags, status, evidence_ids}` entries |
| `episodes` | Compressed timeline of notable attempt events | Saved as structured `{id, title, text, tags, status, evidence_ids}` entries |

During slow-loop reflection (up to 3 rounds), the model maintains memory and retrieves distant clues via six tools (`memory_search`, `memory_get`, `memory_upsert`, `memory_delete`, `goal_update`, `pin_context`), following `evidence_ids` back to source episodes when checking or revising rules. Fast `decision` calls stay tool-free and receive only `goals`, up to 5 pinned `active_context` entries, and `working`.

## Logs and evaluation

Every run creates a timestamped folder under `runs/` containing:

- `decision_prompt.txt`, `reflection_prompt.txt`, and their SHA-256 hashes
- `events.jsonl` (every model request, raw HTTP response, latency, action, memory change, and reflection, linked by `call_id`)
- `frames/` (the exact PNG images sent to the model)
- `summary.json` (total attempts, clears, clear rate, game frames, furthest horizontal distance, inference count, and average latency)

To compare runs fairly (for example, fresh memory vs. carried-over memory), keep the model, system prompt, environment, observation settings, and budgets the same, and give each trial its own `--memory-file` and `--runs-dir`.

## Code layout

| File | Role |
| --- | --- |
| [`mario_agent.py`](mario_agent.py) | CLI arguments, startup, and cleanup |
| [`game_harness/environment.py`](game_harness/environment.py), [`game_harness/action.py`](game_harness/action.py) | NES emulator wrapper, live window display, and button validation |
| [`game_harness/agent.py`](game_harness/agent.py), [`game_harness/observation.py`](game_harness/observation.py) | Main loop, prompt assembly, screenshot resizing/caching, and action history |
| [`game_harness/model.py`](game_harness/model.py) | OpenAI-compatible HTTP client |
| [`game_harness/memory.py`](game_harness/memory.py), [`game_harness/reflection.py`](game_harness/reflection.py) | Incremental memory storage and reflection triggers |
| [`game_harness/recorder.py`](game_harness/recorder.py), [`game_harness/evaluation.py`](game_harness/evaluation.py) | Audit logging and run summary metrics |
