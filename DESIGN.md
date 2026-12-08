# Experiment Design

## What this experiment tests

The goal of this project is simple: can a vision-language model learn how to play a video game on its own using only a memory system, without changing its weights and without being told how the game works?

In each run, the model sees the game screen, picks controller buttons, sees what happened next, reflects on its attempts, and writes notes to memory. Over multiple tries, we want to see if those notes help it figure out the controls, avoid traps, and make progress—or even beat the level. Clearing the game is not required for the experiment to be useful; smaller models may never beat a level, and seeing where and why they get stuck is part of the result.

## What the harness gives the model (and what it hides)

To keep the test fair, the harness acts strictly as the eyes, hands, and notebook for the model:

- **Two fixed system prompts ([`decision_prompt.txt`](decision_prompt.txt) and [`reflection_prompt.txt`](reflection_prompt.txt))**: Loaded once at startup and never changed during a run (SHA-256 hashes logged). Neither mentions Mario, enemies, pipes, or any game-specific rules; they only explain the general goal, input fields, and the JSON schema for decisions vs. reflections.
- **Basic game state and screenshots**: Each decision receives a multi-scale window of recent screenshots (`256×240` native resolution by default, or nearest-neighbor resized when `--image-size` is set; 3 images at `(t-16, t-6, t)` scaling up to `(t-24, t-8, t)` after long actions by default), the attempt number, current game frame, status (`in_progress`, `failed`, `cleared`, etc.), `held_buttons` and `held_frames` carried across consecutive actions, recent actions, read-only fast-loop memory (`goals`, up to 5 pinned `active_context` entries, and `working`), plus `scene_recall` (entries dynamically recalled when the current screen visually matches a previously recorded scene).
- **No hidden shortcuts or game spoilers**: The harness never reads emulator RAM to give hints, never runs look-ahead simulations or save-state branching, never injects scripted combos, and never overrides the model's button choices. The emulator's horizontal `x_pos` is recorded in the logs for offline evaluation only—it is never shown to the model.

## How a game step works

1. The game pauses while the model looks at the current state and returns a compact JSON action: which buttons to press (`buttons`) and how many game frames to hold them (`frames`, from 1 to 24). Returning `[]` releases all buttons.
2. Keeping the same button listed across consecutive actions holds that button down continuously without releasing it.
3. The harness runs the emulator one frame at a time for that duration (stopping early if the attempt ends), records the actual frames executed along with visual pixel/histogram deltas, and pauses again for the next decision.
4. Fields in each request are ordered from least to most frequently changing to maximize KV prefix cache reuse across turns.
5. **Tolerant parsing and fallback**: Model responses go through tolerant JSON object extraction (stripping `<think>...</think>` blocks if present) and length/count clipping so minor formatting noise or verbosity does not crash long runs. Invalid JSON or illegal button combinations trigger error feedback up to `--format-retries` times; if a non-adaptive response hits `finish_reason="length"` truncation, the harness automatically raises the `max_tokens` budget (up to `3072` baseline / `8192` retry for decisions, or `16384` retry for reflections) so reasoning does not exhaust the budget before the JSON output. If decision retries run out or `llama-server` fails, the run stops; if reflection retries run out, that reflection is skipped (`reflection_skipped`) and gameplay continues.
6. **Adaptive slow-thinking (`--adaptive-thinking`)**: Fast `decision` turns normally run tool-free with thinking disabled (`768` default `max_tokens`, configurable via `--decision-max-tokens`; pass `--decision-thinking` to keep thinking enabled for every decision). When `--adaptive-thinking` is enabled (the default; pass `--no-adaptive-thinking` to disable) and `--decision-thinking` is off, the harness temporarily enables `chat_template_kwargs.enable_thinking = true` for a single decision (capped at `3072` `max_tokens`, cooldown 3 decisions) upon high-risk or unexpected conditions:
   - `post_surprise`: the decision immediately following a `surprise_reflection`
   - `visual_stall`: consecutive actions with held buttons and negligible screen change (`pixel_delta < 0.001` across `>= 2` decisions and `>= 8` frames)
   - `recurring_failure_zone`: approaching a frame count where the agent previously failed repeatedly
   - `sustained_action_hold`: holding a non-directional button continuously for `>= 48` frames
   If an escalated decision fails formatting, retry automatically falls back to `enable_thinking = false` and base decision `max_tokens`.

## Reflection and memory

### Event-driven triggers and keyframe window

During gameplay, [`reflection.py`](game_harness/reflection.py) pauses the fast loop to reflect on four triggers:

- **`surprise_reflection`**: Triggered automatically (with a 4-decision cooldown) when an action causes a sharp pure-visual transition (`frame_hist_delta >= 0.25` and `frame_pixel_delta >= 0.15`), such as entering a new room or hitting a sudden screen change, without reading RAM.
- **`periodic_reflection`**: Every 20 accepted actions by default (`--reflect-every`).
- **`milestone_reflection`**: Once per attempt (after at least 2 completed attempts) when survival exceeds `max(best_prior_frames + 60, int(best_prior_frames * 1.5))`, capturing what worked while fresh.
- **`attempt_end_reflection`**: Whenever an attempt ends in a clear, failure, timeout, or budget limit.

[`observation.py`](game_harness/observation.py) keeps a per-action keyframe buffer across the active reflection segment. During reflection, the model receives up to 3 trailing screenshots (`t-24`, `t-12`, and `t`) plus up to 2 earlier high-delta keyframes from that segment, alongside `attempt_actions` (compressed from frame 0 with `consecutive_decisions` counts) and non-privileged `attempt_history` (prior survival frames and cumulative `button_counts` to reveal underused inputs).

### Four-part structured memory (`MemoryStore`)

Long-term experience is managed by a backend-agnostic `MemoryStore` interface ([`game_harness/memory.py`](game_harness/memory.py)), currently backed by `JsonMemoryStore` (atomic JSON writes with automatic migration from legacy v2 memory files, pure-Python BM25 + tag + substring search, LRU recency promotion on update, and SQLite-ready semantics):

| Layer | Purpose | Limits & storage |
| --- | --- | --- |
| `working` + `goals` | Active tactical scratchpad & hierarchical goals | `working` is session-only (`<= 480` chars); `goals` (`g1..`, up to `6`) persist on disk |
| `knowledge` (`k*`) | World facts, map links, entity/item rules, unresolved clues | Up to `200` entries; `{id, title, text, tags, status, evidence_ids}` |
| `skills` (`s*`) | Verified reusable multi-step control procedures | Up to `200` entries; `{id, title, text, tags, status, evidence_ids}` |
| `episodes` (`e*`) | Compressed timeline of notable attempt events | Up to `200` entries; `{id, title, text, tags, status, evidence_ids}` |

Inspired by mental-state-driven memory principles (MindMem, arXiv:2611.16223):

- **Source-linked verification (`status`, `evidence_ids`)**: Knowledge and skill entries carry a `status` (`hypothesis`, `verified`, or `contradicted`) and `evidence_ids` linking back to supporting `episodes`, letting reflection trace and falsify superstitious rules when outcomes contradict earlier evidence. `evidence_ids` are validated against existing non-self entry IDs on upsert and load, and dangling references are automatically pruned when entries are deleted or evicted. Absolute frame references (e.g., `Frame 160` or `frame_160` tags) are stripped from persisted memory entries, goals, and `working` while preserving relative hold durations (e.g., `12 frames`), keeping notes landmark-anchored instead of tied to per-attempt frame counts. Upserting `knowledge` or `skills` with a matching explicit title updates the existing entry in place to avoid duplicates; `contradicted` entries are automatically unpinned, and newly `verified` `knowledge`/`skills` rotate into full `pinned_ids` slots via LRU (preferring eviction of unverified `hypothesis` entries first) so smaller models that omit `pin_context` still surface fresh verified lessons in `active_context`.
- **State-to-intention translation**: Reflection organizes findings across three game-agnostic dimensions—**self** (verified controls, abilities, resources), **world** (entities, map connections, interactive mechanics), and **progress/unresolved** (goals and suspended clues)—and translates durable lessons into concrete `goals`, pinned `active_context`, and a sawtooth-compacted `working` scratchpad for the next segment.

### Dual-speed tool architecture

Targeted specifically at local `llama-server` (e.g., via Unsloth Studio), `cli.py` toggles `chat_template_kwargs.enable_thinking` to `false` for decisions and `true` for reflections by default (`--decision-thinking` / `--no-reflection-thinking` override each mode, and `--adaptive-thinking` remains enabled by default):

- **Slow loop (`reflection`, thinking enabled, default `max_tokens=8192`)**: Runs up to `3` tool rounds (`MAX_TOOL_CALLS_PER_ROUND = 6`) against `MemoryStore` using six tools—`memory_search`, `memory_get`, `memory_upsert`, `memory_delete`, `goal_update`, and `pin_context`—receiving `slow_context()` (`counts`, `unresolved_count`, `scene_matches`, `recent_index`, `active_context`, `goals`, `working`).
- **Fast loop (`decision`, thinking disabled by default)**: Remains completely tool-free and KV-cache-friendly, receiving read-only `fast_context()` (`goals`, up to `5` curated entries in `active_context`, and `working`) alongside up to `3` location-recalled entries in `scene_recall`.

### Pure-visual scene signatures (`scene_sigs`)

To surface location-relevant notes automatically without reading emulator RAM or leaking coordinates:

- **Encoding (`encode_scene_signature` in [`game_harness/observation.py`](game_harness/observation.py))**: Each frame is converted to RGB, downsampled to a `16×12` grid with `Image.Resampling.BOX` averaging, compressed from 576 raw `uint8` bytes via `zlib` (level 1), and ASCII base64-encoded (cached per frame index in `Observation`).
- **Attachment (`reflection_scene_signatures` + `JsonMemoryStore.upsert`)**: During reflection, up to two deduplicated signatures from the current segment (`t-24` approach frame and `t` current frame, deduplicated at similarity `>= 0.97` with `max_dx=1`) are captured automatically. New entries store these signatures (up to `3` distinct signatures per entry); updates to an existing entry only append signatures when it has none yet or visually matches the current screen (`similarity >= 0.80`), preserving the original landmark of remotely updated entries.
- **Matching & recall (`scene_signature_similarity` + `recall_by_scene`)**: Decoded `(12, 16, 3)` arrays are compared across horizontal column shifts `dx` in `[-3, +3]` (~19% screen width) using mean-centered cosine (Pearson) similarity, falling back to L1 similarity for uniform solid-color screens. Entries scoring `>= 0.86` (excluding `contradicted` entries and, in fast `decision` calls, already-pinned `active_context` IDs) are ranked with small category and verification bonuses (`skills > knowledge > episodes`, `verified > hypothesis`) into `scene_recall` (up to `3` entries in the dynamic tail of `decision` requests to preserve KV prefix caching) and `memory.scene_matches` (up to `5` compact summaries in `slow_context()`).
- **Isolation**: `scene_sigs` are persisted in `memory/<env>.json` (omitted when empty) and stripped from all LLM-visible views (`fast_context`, `slow_context`, `get`, `search`) and `events.jsonl` snapshots.

## Logs and evaluation

Every run creates a timestamped folder under `runs/` containing:

- `decision_prompt.txt`, `reflection_prompt.txt`, and their SHA-256 hashes
- `events.jsonl` (every model request, raw HTTP response, latency, action, `memory_tools` round, and reflection/skip event, linked by `call_id`)
- `frames/` (the exact PNG images sent to the model)
- `summary.json` (total attempts, clears, clear rate, game frames, furthest horizontal distance, inference count, and average latency)

To compare runs fairly (for example, fresh memory vs. carried-over memory), keep the model, system prompts, environment, observation settings, and budgets the same, and give each trial its own `--memory-file` and `--runs-dir`.

## Code layout

| File | Role |
| --- | --- |
| [`cli.py`](cli.py) | CLI arguments, prompt loading, startup, and cleanup |
| [`game_harness/environment.py`](game_harness/environment.py), [`game_harness/action.py`](game_harness/action.py) | NES emulator wrapper, live window display, and button validation (`1–24` hold frames) |
| [`game_harness/agent.py`](game_harness/agent.py), [`game_harness/observation.py`](game_harness/observation.py) | Dual-speed loop, adaptive thinking, prompt assembly, visual deltas, keyframe caching, and action history |
| [`game_harness/model.py`](game_harness/model.py) | Local `llama-server` HTTP client |
| [`game_harness/memory.py`](game_harness/memory.py), [`game_harness/reflection.py`](game_harness/reflection.py) | `MemoryStore` (`JsonMemoryStore`), BM25 search, slow-loop memory tools, and event-driven reflection triggers |
| [`game_harness/recorder.py`](game_harness/recorder.py), [`game_harness/evaluation.py`](game_harness/evaluation.py) | Audit logging, recurring failure-zone tracking, and run summary metrics |
