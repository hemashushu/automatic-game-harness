# Decision Request Structure (`decision_send.md`)

This document describes the exact payload sent to the model during **fast gameplay decision** calls (`Agent.consult` when `event == "decision"` in [`game_harness/agent.py`](game_harness/agent.py)).

---

## 1. HTTP Request Envelope

- **Method & Endpoint**: `POST <base_url>/v1/chat/completions` (`ModelClient` appends `/v1/chat/completions` if `base_url` does not end with `/v1`).
- **Headers**: `Content-Type: application/json` (plus `Authorization: Bearer <api_key>` when configured).
- **Top-Level Request JSON**:
  - `model` (`string`): Model identifier passed via `--model` / `LLM_MODEL`.
  - `messages` (`array`, length `2`):
    1. `{"role": "system", "content": "<decision_prompt.txt>"}`
    2. `{"role": "user", "content": [{"type": "text", "text": "<compact JSON string of data>"}, ...images]}`
  - `stream` (`boolean`): Always `false`.
  - `temperature` (`float`): `--temperature` (default `0.5`).
  - `max_tokens` (`integer`):
    - **Normal decision**: `max(--decision-max-tokens (default 768), _decision_token_floor)`. `_decision_token_floor` starts at `0`, or automatically rises to `3072` if `--extra-body` enables thinking, reasoning output is detected while thinking is not `"off"`, or a normal decision hits `finish_reason == "length"`.
    - **Adaptive thinking decision**: `max(effective_decision_max_tokens, 3072)` on attempt `0`; if rejected or truncated, retries fall back to normal decision `max_tokens` and `base_extra_body`.
  - `response_format` (`object`, omitted when `--response-format none`):
    - `--response-format json_schema` (default):
      ```json
      {
        "type": "json_schema",
        "json_schema": {
          "name": "decision",
          "strict": true,
          "schema": {
            "type": "object",
            "properties": {
              "buttons": {
                "type": "array",
                "items": {"type": "string", "enum": ["<available_buttons...>"]},
                "maxItems": "<len(available_buttons)>"
              },
              "frames": {
                "type": "integer",
                "minimum": 1,
                "maximum": 24
              }
            },
            "required": ["buttons", "frames"],
            "additionalProperties": false
          }
        }
      }
      ```
    - `--response-format json_object`: `{"type": "json_object"}`.
    - `--response-format none`: Field omitted.
  - **Extra Body Parameters**:
    - **Normal decision**: Uses `--extra-body`. When `--base-url` targets a local or LAN host and neither `--extra-body` nor `--reflection-extra-body` is passed, `cli.py` automatically sets `chat_template_kwargs: {"enable_thinking": false}`.
    - **Adaptive thinking decision** (when `--adaptive-thinking` is enabled, `reflection_extra_body` is present, and a trigger fires): Overlays `--reflection-extra-body` (with any `max_tokens` key stripped) onto `--extra-body` for attempt `0` only. Triggers are:
      - `post_surprise`: Immediately after a `surprise_reflection`.
      - `visual_stall`: `consecutive_stalls >= 2` and `consecutive_stall_frames >= 8` (`VISUAL_STALL_COOLDOWN = 2`).
      - `recurring_failure_zone`: `current_frame` within `[death_frame - 36, death_frame + 12]` of `>= 2` prior failed attempts (`ADAPTIVE_THINKING_COOLDOWN = 3`).
      - `sustained_action_hold`: Any non-directional button held continuously for `>= 48` frames (`ADAPTIVE_THINKING_COOLDOWN = 3`).

---

## 2. User JSON Payload (`data`)

Serialized as compact single-line JSON (`json.dumps(data, ensure_ascii=False, separators=(",", ":"))`). Fields are ordered from least to most frequently changing to maximize KV prefix cache reuse:

| Order | Field | Type | Description |
| --- | --- | --- | --- |
| 1 | `available_buttons` | `string[]` | Valid controller button names (e.g. `["right", "left", "down", "up", "a", "b"]`). |
| 2 | `max_hold_frames` | `integer` | Maximum hold duration per decision (`24`). |
| 3 | `memory` | `object` | Output of `MemoryStore.fast_context()` (see Section 2.1). |
| 4 | `attempt` | `integer` | Current 1-based attempt number. |
| 5 | `recent_actions` | `array[]` | Recent raw decisions (`6` to `12` rows in chunked window): `[start_frame, buttons, requested_frames, executed_frames, outcome]`. |
| 6 | `event` | `string` | Always `"decision"`. |
| 7 | `outcome` | `string` | Always `"in_progress"` during decisions. |
| 8 | `frame` | `integer` | Cumulative frames executed so far in the current attempt. |
| 9 | `held_buttons` | `string[]` | Buttons held during the immediately preceding decision (`[]` at frame `0` or after a release). |
| 10 | `held_frames` | `object` | Map `{button: consecutive_frames}` showing how long each button in `held_buttons` has remained continuously held (`{}` when none). |
| 11 | `scene_recall` | `object[]` | Up to `3` non-pinned, non-contradicted entries matching the current frame visually (`similarity >= 0.86`, see Section 2.2). |
| 12 | `image_frames` | `integer[]` | Exact frame numbers of the attached images, ordered oldest to newest. |
| 13 | `format_error` | `string` *(optional)* | Present only on format/truncation retries to explain why the previous response was rejected. |

### 2.1 `memory` (`fast_context`)

Kept intentionally compact and read-only for low latency:

- `goals` (`object[]`): Only non-completed goals (`status != "completed"`), each with `{id, title, status, parent_id}` and optional `notes`.
- `active_context` (`object[]`): Up to `5` pinned entries stripped down to `{id, category, title, text}` (`tags`, `status`, `evidence_ids`, and `scene_sigs` are omitted).
- `working` (`string`): Current tactical scratchpad (`<= 480` chars; `""` when empty).

*(Note: `counts`, `unresolved_count`, `pinned_ids`, `scene_matches`, `recent_index`, `attempt_history`, and `attempt_actions` are NOT sent during decisions.)*

### 2.2 `scene_recall`

Generated by `MemoryStore.recall_by_scene(current_sig, exclude_ids=self.memory.pinned_ids)` ([`game_harness/memory.py`](game_harness/memory.py)):

- Matches entries with `similarity >= 0.86` (excluding `pinned_ids` already in `active_context` and `contradicted` entries).
- Ranked by `similarity + category_bonus + status_bonus` (`skills +0.03`, `knowledge +0.015`, `verified +0.01`, ties broken by recency).
- Each item has `{id, category, title, text, similarity}` (up to `3` items).

---

## 3. Attached Images

Selected by `Observation.decision_offsets(observation_frames)` and `Observation.sample_encoded(offsets)` ([`game_harness/observation.py`](game_harness/observation.py)), encoded as `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`:

- Controlled by `--observation-frames` (`1`, `2`, or `3`; default `3`), scaled to `last_exec` (frames executed by the previous action):
  - `1`: `(0,)` — latest frame only.
  - `2`: `(far, 0)` where `far = max(12, min(24, last_exec))`.
  - `3`: `(far, mid, 0)` where `far = max(16, min(24, last_exec))` and `mid = max(6, far // 3)`.
- Deduplicated by frame index (so at frame `0` of an attempt, only `1` image is attached).
- Ordered oldest to newest (matching `image_frames`).

---

## 4. Concrete Example (`user` text JSON)

```json
{
  "available_buttons": ["right", "left", "down", "up", "a", "b"],
  "max_hold_frames": 24,
  "memory": {
    "goals": [
      {"id": "g1", "title": "Clear first Goomba and tall pipe", "status": "active", "parent_id": null}
    ],
    "active_context": [
      {
        "id": "k1",
        "category": "knowledge",
        "title": "Question Block Spawn",
        "text": "Hitting the low ? block from underneath spawns a coin or mushroom."
      },
      {
        "id": "s1",
        "category": "skills",
        "title": "Safe Enemy Stomp",
        "text": "Move right and tap 'a' briefly before contact to land on top of Goombas."
      }
    ],
    "working": "Jump onto the first Goomba (short hold 'a'), then hold 'right'+'a' to clear the tall pipe."
  },
  "attempt": 2,
  "recent_actions": [
    [96, ["right"], 24, 24, "in_progress"],
    [120, ["right", "a"], 12, 12, "in_progress"]
  ],
  "event": "decision",
  "outcome": "in_progress",
  "frame": 132,
  "held_buttons": ["right", "a"],
  "held_frames": {"right": 36, "a": 12},
  "scene_recall": [
    {
      "id": "k2",
      "category": "knowledge",
      "title": "Tall Pipe Ahead",
      "text": "Need full jump hold to clear the tall green pipe.",
      "similarity": 0.914
    }
  ],
  "image_frames": [116, 126, 132]
}
```
