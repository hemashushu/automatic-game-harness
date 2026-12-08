# Reflection Response Structure (`reflection_receive.md`)

This document describes the exact response format expected from the model during **reflection** calls, along with validation, tool execution, multi-round loop semantics, and retry handling (`Agent.consult` in [`game_harness/agent.py`](game_harness/agent.py) and `MemoryStore` in [`game_harness/memory.py`](game_harness/memory.py)).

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

## 2. Top-Level Reflection JSON Schema

Expected output shape:

```json
{"reflection":"<concise analysis or null>","working":null,"tool_calls":[]}
```

### Top-Level Fields

| Field | Type | Constraints & Semantics |
| --- | --- | --- |
| `reflection` | `string \| null` | Stripped and clipped to `800` chars (`REFLECTION_LIMIT`). Must be a **nonblank string** when `tool_calls` is empty or on the final round (`final_reflection_round: true`). Setting `null` is only allowed on rounds `1`–`2` alongside a non-empty `tool_calls` array to run an intermediate lookup round. |
| `working` | `string \| null` | Stripped of absolute frame references and clipped to `480` chars (`WORKING_LIMIT`). `null` keeps the existing `working` string unchanged; `""` clears it; a non-empty string replaces it. |
| `tool_calls` | `array` | List of at most `6` tool-call objects (`MAX_TOOL_CALLS_PER_ROUND = 6`; extra elements beyond 6 are truncated). |

### `response_format` Mode Differences

- **`json_schema` (default)**: `require_keys` enforces exact keys `{"reflection", "working", "tool_calls"}` (`additionalProperties: false`).
- **`json_object` / `none`**: Rejects any key outside `{"reflection", "working", "tool_calls"}`, requires at least one of `reflection` or `tool_calls`, and defaults omitted keys to `"reflection": None`, `"working": None`, `"tool_calls": []`.

---

## 3. `tool_calls` Item & Memory Tool Schemas

Each item in `tool_calls` is validated by `MemoryStore.validate_tool_call`:

```json
{"name": "<tool_name>", "arguments": { ... }}
```

*(Compatibility note: if `arguments` is a JSON-encoded string, it is parsed as JSON; if `arguments` is omitted and top-level extra keys are present, those flat keys are treated as `arguments`.)*

### 3.1 `memory_search` (Read-Only)
Searches entries via tag/category/status filtering + BM25/substring ranking.

| Argument | Type | Required | Constraints & Default |
| --- | --- | --- | --- |
| `query` | `string` | No | Search query (default `""`; empty query returns most recent matches). |
| `category` | `string \| null` | No | `"knowledge"`, `"skills"`, or `"episodes"`. |
| `tags` | `string[] \| null` | No | Up to `6` tags (lowercased, `<= 32` chars each); all specified tags must match (`subset`). |
| `status` | `string \| null` | No | `"hypothesis"`, `"verified"`, or `"contradicted"`. |
| `limit` | `integer` | No | Positive integer (`type(limit) is int` and `>= 1`), capped at `10` (default `5`). |

- **Returns**: List of entry summaries `{id, category, title, tags, status, snippet (<=140 chars), evidence_ids}`.

### 3.2 `memory_get` (Read-Only)
Fetches full public entries by ID (e.g., following `evidence_ids`).

| Argument | Type | Required | Constraints |
| --- | --- | --- | --- |
| `ids` | `string[]` | Yes | List of nonblank strings (at most `10` IDs used). |

- **Returns**: `{"entries": [...], "missing": [...]}` where each found entry has `{id, title, text, tags, status, evidence_ids}` (plus `scene_sigs` if non-empty).

### 3.3 `memory_upsert` (Mutating)
Creates a new entry or updates an existing entry in place.

| Argument | Type | Required | Constraints & Side Effects |
| --- | --- | --- | --- |
| `category` | `string` | Yes | `"knowledge"`, `"skills"`, or `"episodes"`. |
| `text` | `string` | Yes | Nonblank string (`content` alias also accepted), normalized to single-line whitespace, stripped of absolute frame references (while keeping relative durations like `12 frames`), and clipped to `500` chars (`NOTE_LIMIT`). |
| `title` | `string` | No | Stripped of absolute frame references and clipped to `120` chars (`TITLE_LIMIT`). If omitted or blank after sanitization, derived from the first line of `text` (`<= 60` chars). |
| `tags` | `string[]` | No | Up to `6` unique tags (lowercased, `<= 32` chars; frame-number tags like `frame_160` are dropped). On update, empty list preserves existing tags. |
| `status` | `string` | No | `"hypothesis"`, `"verified"`, or `"contradicted"`. Defaults to `"verified"` for `episodes` and `"hypothesis"` for `knowledge`/`skills`. |
| `evidence_ids` | `string[]` | No | Up to `6` strings; validated against existing non-self IDs in `_entry_index()` (invalid IDs such as frame numbers and self-references are filtered out; merged on update). |
| `id` | `string` | No | Nonblank existing entry ID (`entry_id` alias also accepted). |

- **Deduplication, scene signatures, & pinning side effects**:
  - Matching occurs by `id`, then exact `text`, then normalized `title` (case/punctuation/whitespace-insensitive) for `knowledge`/`skills` when an explicit `title` is given.
  - Current reflection `scene_sigs` (`reflection_scene_signatures()`) are automatically attached (only merged on update when visually near the existing entry's location, `similarity >= 0.80`).
  - Marking an entry `"contradicted"` automatically removes it from `pinned_ids`.
  - Upserting a non-contradicted `knowledge`/`skills` entry auto-pins it (or promotes it to MRU in `pinned_ids`); when `pinned_ids` is full (`5`), newly `"verified"` `knowledge`/`skills` evict the oldest unverified `"hypothesis"` slot first, or else the oldest LRU slot.
  - If a category exceeds `200` entries (`MAX_ENTRIES_PER_CATEGORY`), the oldest entries are evicted and their IDs are pruned from `pinned_ids` and all `evidence_ids`.
- **Returns**: `{"id": str, "action": "added"|"updated", "entry": {...}}`.

### 3.4 `memory_delete` (Mutating)
Removes an obsolete or duplicate entry.

| Argument | Type | Required | Constraints |
| --- | --- | --- | --- |
| `id` | `string` | Yes | Nonblank entry ID (`entry_id` alias also accepted). |

- **Side effects**: Removes the entry, removes `id` from `pinned_ids`, and prunes `id` from all remaining entries' `evidence_ids`.
- **Returns**: `{"id": str, "deleted": bool}`.

### 3.5 `goal_update` (Mutating)
Replaces the persisted goal stack (`self.goals`, up to `6` goals).

| Argument | Type | Required | Constraints |
| --- | --- | --- | --- |
| `goals` | `object[]` | Yes | Up to `6` goal objects (`MAX_GOALS = 6`), each with unique `id`. |

Each goal object supports:
- `title` (`string`, required): Stripped of absolute frame references, nonblank, clipped to `100` chars.
- `id` (`string`, optional): Auto-assigned `g1`, `g2`, ... if omitted or blank.
- `status` (`string`, optional): `"active"` (default), `"completed"`, or `"blocked"`.
- `parent_id` (`string | null`, optional): Parent goal ID or `null`.
- `notes` (`string`, optional): Stripped of absolute frame references and clipped to `240` chars (omitted from stored dict if empty).

- **Returns**: `{"goals": [...]}`.

### 3.6 `pin_context` (Mutating)
Curates which entry IDs appear in `active_context` during fast decisions.

| Argument | Type | Required | Constraints |
| --- | --- | --- | --- |
| `ids` | `string[]` | Yes | List of nonblank entry IDs. Existing IDs are deduplicated and kept up to `5` (`MAX_PINNED`); unknown IDs are reported in `ignored`. |

- **Returns**: `{"pinned_ids": [...], "ignored": [...]}`.

---

## 4. Multi-Round Execution & Error Handling

1. **Tool Execution Order**: Every accepted response executes its `tool_calls` sequentially in order (so an `episodes` entry created earlier in `tool_calls` can be cited by ID in a later `memory_upsert` in the same round), then applies `working` if non-`null`.
2. **Intermediate vs. Final Round**:
   - If `reflection` is non-`null`: reflection finishes immediately, clears segment keyframes, and logs `memory_update` + `reflection`.
   - If `reflection` is `null` (allowed only on rounds `1`–`2` with non-empty `tool_calls`): tool outputs are appended to `data["tool_results"]`, `data["memory"]` is refreshed if anything mutated, and the next round starts (`MAX_REFLECTION_TOOL_ROUNDS = 3`).
3. **Validation & Truncation Retries**:
   - Invalid JSON, invalid fields/tool schemas, or `finish_reason == "length"` injects `data["format_error"]` and retries up to `--format-retries` (default `2`).
   - On `finish_reason == "length"`, the retry raises `max_tokens` to `min(max(sent_max_tokens * 2, 8192), 16384)`.
   - If all retries in a round fail, reflection is gracefully skipped (`reflection_skipped` event logged) rather than aborting the run.

---

## 5. Concrete Examples

### Intermediate Lookup Round (Round 1)
```json
{"reflection":null,"working":null,"tool_calls":[{"name":"memory_get","arguments":{"ids":["e1"]}},{"name":"memory_search","arguments":{"tags":["unresolved"],"limit":5}}]}
```

### Final Reflection Round
```json
{"reflection":"Attempt 2 confirmed Goombas defeat Mario on horizontal contact, while jumping cleanly onto the top defeats them. Updated s1 to verified and set a new goal to clear the tall green pipe.","working":"Jump onto the first Goomba (short hold 'a'), then hold 'right'+'a' to clear the tall pipe.","tool_calls":[{"name":"memory_upsert","arguments":{"category":"episodes","title":"Attempt 2 Goomba Stomp Success","text":"Stomped first Goomba cleanly before the first green pipe, then reached the tall pipe.","tags":["attempt_2","combat"],"status":"verified"}},{"name":"memory_upsert","arguments":{"category":"skills","id":"s1","title":"Safe Enemy Stomp","text":"Move right and tap 'a' briefly before contact to land on top of Goombas.","tags":["combat"],"status":"verified","evidence_ids":["e2"]}},{"name":"goal_update","arguments":{"goals":[{"id":"g1","title":"Clear first Goomba and tall pipe","status":"active","parent_id":null}]}}]}
```
