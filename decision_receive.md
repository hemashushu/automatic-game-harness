# Decision Response Structure (`decision_receive.md`)

This document describes the exact response format expected from the model during **fast gameplay decision** calls, along with validation, execution semantics, truncation/retry handling, and adaptive fallback (`Agent.consult` in [`game_harness/agent.py`](game_harness/agent.py) and `Action.parse` in [`game_harness/action.py`](game_harness/action.py)).

---

## 1. HTTP Response Envelope & Extraction

- Extracted by `ModelClient._post` ([`game_harness/model.py`](game_harness/model.py)):
  - `choices[0].message.content`: `string | null`
  - `choices[0].finish_reason`: `string | null` (e.g., `"stop"`, `"length"`)
  - `choices[0].message.reasoning_content` (fallback `reasoning`): `string | null`
- Parsed by `parse_json_object(reply.content)`:
  1. Strips leading whitespace.
  2. If the text starts with `<think>` and contains `</think>`, removes the leading `<think>...</think>` block before JSON parsing.
  3. Attempts `json.loads`; if extra text surrounds the object, falls back to `JSONDecoder().raw_decode` starting at the first `{`.
  4. Must decode to a JSON object (`dict`).

---

## 2. Top-Level Decision JSON Schema

Expected single-line compact JSON object:

```json
{"buttons":["<name>"],"frames":<integer>}
```

Validated strictly by `require_keys(result, ["buttons", "frames"])` and `Action.parse(result, self.env.buttons)` across **all** `--response-format` modes (`json_schema`, `json_object`, and `none`):

| Field | Type | Constraints & Semantics |
| --- | --- | --- |
| `buttons` | `string[]` | Array of unique controller button names, each listed in `available_buttons` (length `0` to `len(available_buttons)`). `[]` releases all buttons. Opposing directions (`"left"` + `"right"`, or `"up"` + `"down"`) are forbidden. |
| `frames` | `integer` | Strict Python `int` (`type(frames) is int`, so booleans/floats/strings are rejected), from `1` through `MAX_HOLD_FRAMES` (`24`) inclusive. |

---

## 3. Execution Semantics

- **Continuous Hold vs. Release**:
  - Any button in `buttons` that also appeared in `held_buttons` remains pressed continuously without releasing between calls (important for jump height vs. re-jumping: some games require omitting a button or sending `buttons: []` for at least 1 frame before pressing it again).
- **Frame Stepping**:
  - The environment steps the chosen `buttons` up to `frames` times, stopping early if `outcome != "in_progress"` (e.g., `"failed"`, `"cleared"`, `"truncated"`).
- **No Tool Execution**:
  - Memory is strictly read-only during decisions; models cannot invoke memory tools or mutate `goals`/`working` from decision responses.

---

## 4. Validation, Truncation, & Retry Behavior

1. **Rejected Actions Are Never Executed**:
   - Any parse or validation failure (`ValueError`) injects `data["format_error"]` and retries up to `--format-retries` (default `2`) without stepping the emulator.
2. **Adaptive Thinking Fallback on Retry**:
   - If the failed/truncated attempt `0` was using adaptive thinking (`adaptive_reason is not None`), retries immediately fall back to fast `base_extra_body` and `effective_decision_max_tokens` (`thinking=off`) **without** raising `_decision_token_floor`.
3. **Normal Decision Reasoning & Truncation Escalation**:
   - If reasoning output (`reply.reasoning_content`) is observed on a non-adaptive decision where thinking is not `"off"`, `_decision_token_floor` rises to `3072` for subsequent decisions.
   - If a non-adaptive decision fails with `finish_reason == "length"`, the error reports `"response truncated at max_tokens=<N> (finish_reason=length); keep reasoning brief and return ONLY the JSON object"`, escalates the retry budget to `min(max(sent_max_tokens * 2, 3072), 8192)`, and raises `_decision_token_floor` to `3072`.
4. **Exhausted Retries**:
   - Unlike reflection (which skips gracefully), if all `format_retries + 1` attempts fail during a decision call, `Agent.consult` raises `RuntimeError` and aborts the run.

---

## 5. Concrete Examples

### Valid: Move Right and Jump for 12 Frames
```json
{"buttons":["right","a"],"frames":12}
```

### Valid: Release All Buttons for 2 Frames
```json
{"buttons":[],"frames":2}
```

### Invalid Examples (Rejected & Retried)

- Extra key (`additionalProperties: false` violated):
  - `{"buttons":["right"],"frames":6,"reason":"move"}` -> `expected exactly these fields: buttons, frames`
- Opposing directions:
  - `{"buttons":["left","right"],"frames":4}` -> `buttons must not contain opposing directions`
- Frame count out of bounds or wrong type:
  - `{"buttons":["a"],"frames":30}` -> `frames must be an integer from 1 to 24`
  - `{"buttons":["a"],"frames":true}` -> `frames must be an integer from 1 to 24`
- Unlisted or duplicate button:
  - `{"buttons":["right","right"],"frames":4}` -> `buttons must not contain duplicates`
