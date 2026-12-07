# Roadmap

For the implemented dual-speed harness, event-driven triggers, adaptive thinking, and four-part `MemoryStore` architecture, see [`DESIGN.md`](DESIGN.md). This document tracks remaining future extensions—all strictly game-agnostic (no RAM hints or game-specific spoilers).

## Future Work (Phase 4+)

1. **`SqliteMemoryStore` backend**:
   Add a zero-dependency `sqlite3` + `FTS5` implementation behind `MemoryStore` ([`game_harness/memory.py`](game_harness/memory.py)) as a drop-in replacement for `JsonMemoryStore` once long-horizon runs scale to thousands of entries across many maps or sessions.
2. **Multi-stage & cross-genre validation**:
   Evaluate slow-loop memory retrieval, skill reuse, and `evidence_ids` clue resolution on harder multi-stage platformers (such as `SuperMarioBros-1-2-v0`, where ceilings, pipes, and alternate routes challenge pure surface speedrun cadence) and on a classic NES/GB RPG environment with long causal gaps.
3. **Optional fast-loop triggers & exploration incentives**:
   Evaluate whether the fast decision loop needs a lightweight, cooldown-gated signal to request an early reflection on ambiguous scenes, or explicit exploration quotas / curiosity sub-goals in `working` / `goals` to surface untested inputs (`button_counts == 0`) and counteract pretrained speedrun tunnel vision on familiar games.
