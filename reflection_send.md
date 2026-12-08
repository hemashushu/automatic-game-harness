# Reflection Request Structure (`reflection_send.md`)

This document describes the exact payload sent to the model during **reflection** calls (`Agent.consult` when `event != "decision"` in [`game_harness/agent.py`](game_harness/agent.py)).

---

## 1. HTTP Request Envelope

- **Method & Endpoint**: `POST <base_url>/v1/chat/completions` (`ModelClient` appends `/v1/chat/completions` if `base_url` does not end with `/v1`).
- **Headers**: `Content-Type: application/json` (plus `Authorization: Bearer <api_key>` when configured).
- **Top-Level Request JSON**:
  - `model` (`string`): Model identifier passed via `--model` / `LLM_MODEL`.
  - `messages` (`array`, length `2`):
    1. `{"role": "system", "content": "<reflection_prompt.txt>"}`
    2. `{"role": "user", "content": [{"type": "text", "text": "<compact JSON string of data>"}, ...images]}`
  - `stream` (`boolean`): Always `false`.
  - `temperature` (`float`): `--temperature` (default `0.5`).
  - `max_tokens` (`integer`): `--reflection-max-tokens` (default `8192`). On a retry triggered by `finish_reason == "length"`, escalated via `min(max(sent_max_tokens * 2, 8192), 16384)`.
  - `response_format` (`object`, omitted when `--response-format none`):
    - `--response-format json_schema` (default):
      ```json
      {
        "type": "json_schema",
        "json_schema": {
          "name": "reflection",
          "strict": true,
          "schema": {
            "type": "object",
            "properties": {
              "reflection": {
                "anyOf": [
                  {"type": "string", "maxLength": 800},
                  {"type": "null"}
                ]
              },
              "working": {
                "anyOf": [
                  {"type": "string", "maxLength": 480},
                  {"type": "null"}
                ]
              },
              "tool_calls": {
                "type": "array",
                "maxItems": 6,
                "items": {
                  "type": "object",
                  "properties": {
                    "name": {
                      "type": "string",
                      "enum": [
                        "memory_search",
                        "memory_get",
                        "memory_upsert",
                        "memory_delete",
                        "goal_update",
                        "pin_context"
                      ]
                    },
                    "arguments": {"type": "object"}
                  },
                  "required": ["name", "arguments"],
                  "additionalProperties": false
                }
              }
            },
            "required": ["reflection", "working", "tool_calls"],
            "additionalProperties": false
          }
        }
      }
      ```
    - `--response-format json_object`: `{"type": "json_object"}`.
    - `--response-format none`: Field omitted.
  - **Extra Body Parameters**: Merges `--extra-body` with `--reflection-extra-body` (reflection overrides colliding keys). When `--base-url` targets a local or LAN host and neither flag is provided, `cli.py` automatically sets `chat_template_kwargs: {"enable_thinking": true}` on reflection requests.

---

## 2. User JSON Payload (`data`)

Serialized as compact single-line JSON (`json.dumps(data, ensure_ascii=False, separators=(",", ":"))`). Fields are ordered from least to most frequently changing to maximize KV prefix cache reuse:

| Order | Field | Type | Description |
| --- | --- | --- | --- |
| 1 | `available_buttons` | `string[]` | Valid controller button names for the environment (e.g. `["right", "left", "down", "up", "a", "b"]`). |
| 2 | `max_hold_frames` | `integer` | Maximum hold duration per decision (`24`). |
| 3 | `memory` | `object` | Output of `MemoryStore.slow_context(scene_sig=current_sig)` (see Section 2.1). |
| 4 | `attempt` | `integer` | Current 1-based attempt number. |
| 5 | `recent_actions` | `array[]` | Recent raw decisions (kept between `6` and `12` rows in a sliding window): `[start_frame, buttons, requested_frames, executed_frames, outcome]`. |
| 6 | `event` | `string` | Reflection trigger: `"periodic_reflection"`, `"milestone_reflection"`, `"surprise_reflection"`, or `"attempt_end_reflection"`. |
| 7 | `outcome` | `string` | Current or final attempt outcome: `"in_progress"`, `"failed"`, `"cleared"`, `"truncated"`, or `"budget_exhausted"`. |
| 8 | `frame` | `integer` | Cumulative game frames executed so far in the current attempt. |
| 9 | `attempt_history` | `object` | Cross-attempt summary (see Section 2.2). |
| 10 | `attempt_actions` | `array[]` | Compressed action trace from frame `0` of the current attempt (see Section 2.3). |
| 11 | `image_frames` | `integer[]` | Exact frame numbers of the attached images, ordered oldest to newest. |

### 2.1 `memory` (`slow_context`)

- `counts`: `{"knowledge": int, "skills": int, "episodes": int}` — total stored entries per category (up to `200` each).
- `unresolved_count` (`integer`): Total entries across all categories carrying the `"unresolved"` tag.
- `goals` (`object[]`): All stored goals (up to `6`), including `"active"`, `"completed"`, and `"blocked"`:
  - Each goal: `{"id": "g1", "title": "<=100 chars", "status": "active|completed|blocked", "parent_id": str|null}` plus optional `"notes": "<=240 chars"` if non-empty.
- `pinned_ids` (`string[]`): Up to `5` currently pinned entry IDs.
- `active_context` (`object[]`): Full public entries for `pinned_ids`:
  - `{id, title, text, tags, status, evidence_ids}` plus `scene_sigs` when non-empty (`category` and empty `scene_sigs` are omitted by `_public_entry`).
- `scene_matches` (`object[]`): Up to `5` entries whose stored `scene_sigs` match the current frame (`similarity >= 0.86`, excluding `contradicted` entries):
  - `{id, category, title, status, similarity}`.
- `recent_index` (`object`): Compact summaries for the most recent entries:
  - `knowledge`: up to last `8` entries
  - `skills`: up to last `8` entries
  - `episodes`: up to last `6` entries
  - Summary schema: `{id, category, title, tags, status, snippet (<=140 chars), evidence_ids}`.
- `working` (`string`): Current tactical scratchpad (`<= 480` chars; `""` when empty).

### 2.2 `attempt_history`

- `completed_attempts` (`integer`): Number of finished prior attempts.
- `best_prior_frames` (`integer`): Highest frame count achieved across completed prior attempts (`0` if none).
- `recent` (`array[]`): Up to the last `5` completed attempts (plus the best prior attempt prepended if it falls outside those last `5`), each formatted as `[attempt, frames, decisions, outcome]`.
- `button_counts` (`object`): Cumulative usage counts across all decisions in the run, keyed by button name plus `"release"` when `buttons == []`.

### 2.3 `attempt_actions`

- Compresses all decisions in the current attempt from frame `0`.
- Consecutive decisions with identical `buttons` and `outcome == "in_progress"` are merged into `[start_frame, buttons, total_executed_frames, consecutive_decisions, outcome]`.
- Bounded to `40` rows: if longer, returns the first `20` rows, a placeholder `["...", omitted_count]`, and the last `20` rows.

### 2.4 Dynamic Fields (Multi-Round Tool Loops & Retries)

Reflection runs up to `3` rounds (`MAX_REFLECTION_TOOL_ROUNDS = 3`):

- `tool_results` (`object[]`, optional): Present on round 2+ when an earlier round returned `"reflection": null` with lookup `tool_calls`. Each item is `{"round": int, "results": [{"name": str, "arguments": dict, "result": any}, ...]}`. When a mutating tool or `working` update ran, `data["memory"]` is also refreshed via `slow_context()` before the next round.
- `final_reflection_round` (`boolean`, optional): Set to `true` on round `3` of `3` to require a nonblank `reflection` string.
- `format_error` (`string`, optional): Appended after an invalid or truncated response during format retries (`--format-retries`, default `2`), then removed once accepted.

---

## 3. Attached Images

Selected by `Observation.sample_reflection_encoded(trailing_offsets=(24, 12, 0), max_keyframes=2)` and encoded as `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`:

1. **Trailing frames (1–3 images)**: Sampled at offsets `(24, 12, 0)` from the latest frame (deduplicated by frame index if the attempt is younger than 24 frames).
2. **Segment keyframes (0–2 images)**: Up to `2` earlier frames since the previous reflection (`frame < oldest_trailing - 4` and `score > 0`) ranked by visual change `score = hist_delta * 2.0 + pixel_delta`.
3. **Ordering & cleanup**: Up to `5` total images sorted oldest to newest (matching `image_frames`). All candidate keyframes are cleared when reflection completes or is skipped.

---

## 4. Concrete Example (`user` text JSON)

```json
{
  "available_buttons": ["right", "left", "down", "up", "a", "b"],
  "max_hold_frames": 24,
  "memory": {
    "counts": {"knowledge": 2, "skills": 1, "episodes": 1},
    "unresolved_count": 1,
    "goals": [
      {"id": "g1", "title": "Advance right past first Goomba", "status": "active", "parent_id": null}
    ],
    "pinned_ids": ["k1", "s1"],
    "active_context": [
      {
        "id": "k1",
        "title": "Question Block Spawn",
        "text": "Hitting the low ? block from underneath spawns a coin or mushroom.",
        "tags": ["world1-1", "block"],
        "status": "verified",
        "evidence_ids": ["e1"]
      },
      {
        "id": "s1",
        "title": "Safe Enemy Stomp",
        "text": "Tap a briefly while moving right to land cleanly on top of Goombas.",
        "tags": ["combat"],
        "status": "hypothesis",
        "evidence_ids": ["e1"]
      }
    ],
    "scene_matches": [
      {"id": "k1", "category": "knowledge", "title": "Question Block Spawn", "status": "verified", "similarity": 0.942}
    ],
    "recent_index": {
      "knowledge": [
        {
          "id": "k1",
          "category": "knowledge",
          "title": "Question Block Spawn",
          "tags": ["world1-1", "block"],
          "status": "verified",
          "snippet": "Hitting the low ? block from underneath spawns a coin or mushroom.",
          "evidence_ids": ["e1"]
        },
        {
          "id": "k2",
          "category": "knowledge",
          "title": "Tall Pipe Ahead",
          "tags": ["unresolved"],
          "status": "hypothesis",
          "snippet": "Need full jump hold to clear the tall green pipe.",
          "evidence_ids": []
        }
      ],
      "skills": [
        {
          "id": "s1",
          "category": "skills",
          "title": "Safe Enemy Stomp",
          "tags": ["combat"],
          "status": "hypothesis",
          "snippet": "Tap a briefly while moving right to land cleanly on top of Goombas.",
          "evidence_ids": ["e1"]
        }
      ],
      "episodes": [
        {
          "id": "e1",
          "category": "episodes",
          "title": "Attempt 1 Block & Goomba Contact",
          "tags": ["attempt_1"],
          "status": "verified",
          "snippet": "Attempt 1 hit ? block at frame 72, then collided with Goomba at frame 160.",
          "evidence_ids": []
        }
      ]
    },
    "working": "Move right, test jumping under ? blocks, and avoid ground contact with Goombas."
  },
  "attempt": 2,
  "recent_actions": [
    [130, ["right"], 24, 24, "in_progress"],
    [154, ["right", "a"], 12, 8, "failed"]
  ],
  "event": "attempt_end_reflection",
  "outcome": "failed",
  "frame": 162,
  "attempt_history": {
    "completed_attempts": 1,
    "best_prior_frames": 160,
    "recent": [[1, 160, 14, "failed"]],
    "button_counts": {"right": 21, "a": 6}
  },
  "attempt_actions": [
    [0, ["right"], 96, 4, "in_progress"],
    [96, ["right", "a"], 34, 3, "in_progress"],
    [130, ["right"], 24, 1, "in_progress"],
    [154, ["right", "a"], 8, 1, "failed"]
  ],
  "image_frames": [72, 112, 138, 150, 162]
}
```
