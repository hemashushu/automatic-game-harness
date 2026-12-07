# Roadmap

This document records the planned architectural improvements to make the harness better at capturing unexpected discoveries, sustaining long-horizon exploration, and generalizing beyond short platformers to genres such as RPGs—while remaining strictly game-agnostic (no RAM hints or game-specific spoilers).

## 1. Event-Driven Reflection & Visual Surprise Triggers

Currently, reflections only fire on fixed step intervals (`periodic_reflection`), survival-frame milestones (`milestone_reflection`), or attempt boundaries (`attempt_end_reflection`). This misses transient discoveries (e.g., hidden blocks, spawned power-ups, secret rooms, dialogue popups, or scene transitions) and does not scale to long single-session games like RPGs where Game Over rarely occurs.

- **Pure-visual surprise trigger (`surprise_reflection`)**: Detect abrupt visual or HUD transitions between consecutive action boundaries using pixel/histogram deltas (e.g., sudden palette/background shifts when entering an underground room, map transitions, battle screens, or sudden score/status changes), without reading emulator RAM.
- **Model-requested reflection (optional, cooldown-gated)**: Allow the fast decision loop to raise a lightweight signal when it notices an unexpected phenomenon and wants to pause and think.

## 2. Keyframe-Aware Reflection Window

Currently, `Observation` retains only the last 25 frames (~0.4 seconds at 60 FPS), and reflection always inspects `(t-24, t-12, t)`. An unexpected item spawn or secret trigger from 10 steps earlier has already been evicted by the time `periodic_reflection` runs.

- **Per-action keyframe buffer**: Retain 1 representative frame per decision across the current reflection interval.
- **High-delta keyframe selection**: During reflection, automatically include the 1–2 keyframes with the largest visual change alongside the newest frames so the thinking model can actually see transient events (spawns, hits, transitions) and connect them to the actions that caused them.

## 3. Memory Longevity & Sawtooth Compaction

Inspired by two-timescale compaction designs (such as Lumine 2's SASH), short-term scratchpads and long-term notes need clearer lifecycle management as discoveries accumulate across mechanics and levels:

- **Configurable / expanded note capacity**: Increase `MAX_NOTES` beyond 8 when exploring multi-mechanic or multi-level environments.
- **Recency refresh on `update` (LRU eviction)**: Currently, updating an existing note modifies it in place, leaving foundational early rules at index `0` where FIFO truncation (`notes[-MAX_NOTES:]`) evicts them first. Moving updated notes to the tail preserves frequently verified core rules.
- **Sawtooth compaction of `working` memory**: Treat `working` strictly as the active-segment scratchpad—distill verified facts into long-term memory at segment/attempt boundaries, then reset `working` to the next concrete exploration goal.

## 4. Generalizing to Long-Horizon & RPG Games (Structured Memory + Slow-Loop Tools)

Long-horizon games (such as classic RPGs) feature hour-scale causal gaps—an item found or NPC hint heard early on may only become actionable dozens of maps later—and far more world knowledge than can fit inside every fast decision prompt.

### Four-Layer Game-Agnostic Memory Model
1. **`working` + hierarchical `goals`**: Current location/situation plus an active goal stack (`main_goal -> sub_goal -> current_step`), kept small and always present in the fast loop.
2. **`knowledge`**: Structured world-fact store (`{id, type, title, tags, text, status, evidence_ids}`) covering map connections, NPC clues, item effects, entity behaviors, and unresolved leads (`tags: ["unresolved"]`).
3. **`skills`**: Verified reusable multi-step procedures (`{id, name, trigger, steps, status, evidence_ids}`).
4. **`episodes`**: Compressed timeline of notable past events and transitions.

### Mental-State-Driven Principles (Inspired by MindMem, arXiv:2611.16223)
- **Source-linked knowledge & skills (`evidence_ids`, `status`)**: Every `knowledge` and `skill` entry carries `status` (`"hypothesis" | "verified"`) and `evidence_ids` pointing back to the supporting `episodes`. Instead of relying solely on fuzzy keyword matching, the slow loop can follow source links via `memory_get` to inspect how a distant clue or route was originally observed, and falsify or revise superstitious rules when outcomes contradict their original evidence.
- **Bridging the knowing-vs.-using gap (state-to-intention translation)**: Organize persistent state across three game-agnostic dimensions—**self** (verified controls, abilities, current form/resources), **world** (entity behaviors, map links, interactive mechanics), and **progress/unresolved** (active goals and suspended clues). Rather than dumping raw facts into `decision`, the slow-loop reasoner translates relevant state and evidence into concrete active intentions (`goals`, `working`, and `active_context` via `pin_context`) so the fast loop acts on them directly.

### Dual-Speed Tool Architecture
- **Fast loop (`decision`, thinking disabled)**: Tool-free and KV-cache-friendly. Receives only `working`, `goals`, and a small pinned `active_context` slot so per-step latency stays low.
- **Slow loop (`reflection` / `planning`, thinking enabled)**: Triggered by scene changes, surprises, stalls, or periodic checkpoints, and equipped with a minimal orthogonal toolset:
  - `memory_search(query, category=None, tags=None, limit=5)` (lightweight keyword/BM25 + tag retrieval returning compact summaries)
  - `memory_get(ids)` (on-demand full entry fetch, including following `evidence_ids` back to source episodes)
  - `memory_upsert(category, title, content, tags, status="hypothesis", evidence_ids=None, id=None)` / `memory_delete(id)` (incremental long-term maintenance replacing whole-patch JSON outputs)
  - `goal_update(goals)` (maintaining active goals and suspended clues)
  - `pin_context(ids)` (promoting the 3–5 most relevant knowledge/skill entries into `active_context` for the fast decision loop)

### Storage Strategy (`MemoryStore` Abstraction)
- **Backend-agnostic interface**: Define a clean `MemoryStore` interface (`search`, `get`, `upsert`, `delete`, `update_goals`, `pin_context`) decoupled from the serialization backend.
- **JSON first (`JsonMemoryStore`)**: Start with an atomic, human-inspectable, git-diffable JSON store backed by fast in-memory BM25/keyword + tag search while the Phase 3 schema and tools stabilize.
- **Drop-in SQLite migration (`SqliteMemoryStore`)**: Once schemas stabilize or knowledge grows to thousands of entries, add a zero-dependency `sqlite3` + `FTS5` backend implementing the same `MemoryStore` interface without changing agent logic, tools, or prompts.

## 5. Exploration Incentives (Avoiding Pure Any% Tunnel Vision)

When an LLM already recognizes a famous game from pretraining, a tool-free fast decision loop can lock into a low-risk "speedrun" cadence—skipping interactive objects, optional upgrades, and untested inputs in favor of rushing to the end.

- **Explicit exploration quotas / active curiosity sub-goals**: Surface untested inputs (`button_counts == 0`) and unprobed interactive objects as explicit short-term sub-goals inside `working` / `goals` during early or exploratory runs.
- **Harder & less-memorized benchmarks**: Validate the architecture on multi-stage runs (e.g., `SuperMarioBros-1-2-v0`, where underground ceilings, pipes, and warp/hidden areas break pure surface-level speedrun muscle memory) and on a classic NES/GB RPG environment.

## 6. Phased Implementation Plan

1. **Phase 1 (Completed)**: Stabilize baseline control and JSON resilience (`MAX_HOLD_FRAMES = 24`, native screenshots, `held_buttons`, split prompts, tolerant JSON parsing/clipping, non-fatal reflection fallback).
2. **Phase 2 (Completed)**: Add pure-visual `surprise_reflection` triggers, keyframe sampling across the reflection interval, LRU refresh on memory `update`, adaptive slow-thinking on stalled/high-risk decisions, and explicit exploration sub-goals (`MAX_NOTES = 12`).
3. **Phase 3 (Completed)**: Upgraded `memory.py` into a `MemoryStore`-backed (`JsonMemoryStore`, SQLite-ready) searchable `knowledge` / `skills` / `episodes` + `goals` store with source-linked `evidence_ids`, `status` tracking, slow-loop tools (`memory_search`, `memory_get`, `memory_upsert`, `memory_delete`, `goal_update`, `pin_context`), and fast-loop pinned `active_context`.
4. **Phase 4 (Next)**: Add a zero-dependency `SqliteMemoryStore` (`sqlite3` + `FTS5`) backend behind `MemoryStore` if memory grows large, and validate the Phase 3 slow-loop retrieval and clue resolution workflow on a classic RPG environment.
