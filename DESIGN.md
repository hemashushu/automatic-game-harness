# Automatic Game Harness Design

## Research question

The harness tests whether a general-purpose vision-language model can improve its play through experience. The model observes a game, acts, reflects on the outcome, and carries lessons into later attempts. Keep the weights fixed throughout the experiment. A clear is a gameplay result. Evidence of learning comes from comparable runs that show a repeatable improvement.

The model has sole authority over controller inputs. Give it room to misread a scene, abandon a plan, get stuck, or lose. Record these outcomes faithfully. The experimental boundary matters even when the model keeps failing.

## The boundary between the game and the model

The model receives screenshots, its own recent actions and their outcomes, factual attempt status, and its own memory. The harness handles presentation, transport, controller validation, execution, and storage. Evaluation can use the environment's reported horizontal position to measure progress. Keep that data in evaluation and the audit trail.

| Boundary | Rule |
| --- | --- |
| Perception | Supply pixels and frame indices. Resizing is permitted when it preserves image content. Keep object detection, emulator memory inspection, collision predictions, and privileged world state outside the model's observation. |
| Decisions | Apply the exact buttons and duration returned by the model. Keep route search, trial actions in a second emulator, save-state branching, scripted inputs, tactical hints, and controller fallbacks outside the experiment. |
| Prompt and schema | Load one system prompt at launch and use it for every request in the run. Let the schema describe the interface and legal ranges. Keep prompts and permitted actions independent of the level, model performance, or current game state. |
| Execution | Run the live environment one frame at a time for the accepted action. End the action early when the environment ends the attempt, and record the requested and executed durations. A format error can trigger a bounded retry. Stop when the server fails or retries run out. |
| Display | Render the active attempt and pause simulation during inference. If historical replay is added in the future, label it clearly and keep it separate from live play. |

## Observation and action protocol

The system prompt lives in [`system_prompt.txt`](system_prompt.txt). The user message contains a JSON observation followed by screenshots ordered from oldest to newest. The `image_frames` array pairs the pictures with game frame numbers. The rolling action history contains up to 12 records in the form `[start_frame, buttons, requested_frames, executed_frames, outcome]`, trimmed in chunks when full to preserve prompt prefix caching.

At game frame `t`, the default two-image decision request samples at `t-8` and `t` (resized to `192x192` by default). Three-image mode uses `t-8`, `t-4`, and `t`; single-image mode uses `t`. Reflection uses `t-24`, `t-12`, and `t`. At the start of an attempt, offsets fall back to the earliest available frame and each frame index appears once.

A decision specifies a set of simultaneous buttons and an integer hold duration from 1 to 60 game frames. An empty button list releases all buttons. Button names come from the adapter, with one entry per button and at most one direction on each axis. Decisions return only `buttons` and `frames` in compact JSON; `working`, `episodic`, and `semantic` memory are updated during reflection. The next observation shows what actually happened after execution.

## Attempts, reflection, and memory

A normal attempt starts with the environment's regular reset. Each valid action advances the decision count. Every 20 actions by default, the model gets a `periodic_reflection` event. Once at least two attempts have completed, exceeding the prior best survival frames by at least 50% (and at least 60 frames) triggers a one-time `milestone_reflection` event for that attempt. A terminal game result or exhausted decision budget triggers `attempt_end_reflection`. The event identifies the task for the same model and system prompt.

Reflection receives recent frames, action outcomes, compressed full-attempt action history (`attempt_actions`), non-privileged prior attempt baselines and cumulative button counts (`attempt_history`, which never exposes `x_pos`), and current memory. Ask the model to interpret the evidence, record verified working strategies before analyzing failures, question rules that keep stalling, test underused buttons, mark uncertain explanations as hypotheses, and decide what to retain or revise. The harness validates and stores what the model writes.

| Memory | Purpose | Lifetime |
| --- | --- | --- |
| Working | Current observations, hypotheses, and experiments | In memory for the run, including subsequent attempts |
| Episodic | Lessons tied to particular attempts (`{id, text}` notes) | Persistent JSON |
| Semantic | Findings the model believes may generalize (`{id, text}` notes) | Persistent JSON |

For `working` memory updates, `null` retains it, an empty string clears it, and text replaces it. `episodic` and `semantic` memory are structured `{id, text}` note lists updated incrementally via `add`, `update`, and `remove` operations so untouched notes are preserved automatically. A new process begins with empty working memory and loads episodic and semantic notes from the selected file. When an attempt fails, complete its terminal reflection before retrying from the normal start, subject to the experiment budget. A clear ends the run. Use separate memory files for independent runs and log deliberate resets.

## Audit and evaluation

Each run keeps its own prompt copy and SHA-256 hash, input JSON, screenshots, responses, validation results, memory updates, reflections, and timings. Use `call_id` to match a request and accepted response to `action_start` and `action_result`. The response record shows what the model chose. The action result shows what the environment actually executed. PNG paths in the request record, together with `image_frames`, recover the visual input in order.

`summary.json` reports the number of attempts, decisions per attempt, game frames, the greatest horizontal progress from the attempt's starting position, clears, inference calls, and mean inference latency. The clear rate divides clears by attempts that ended in a clear, failure, or environment truncation. It is `null` when no attempt reached one of those outcomes. Report budget-exhausted and interrupted attempts alongside these metrics.

To evaluate memory, repeat trials with fresh and carried-over memory using the same model, prompt version, environment, observation settings, and budgets. A longer action can advance more game frames per call. Use both decision counts and game frames when interpreting progress, and report latency separately.

## Code boundaries

| Code | Responsibility |
| --- | --- |
| [`mario_agent.py`](mario_agent.py) | CLI, run configuration, resource lifetime |
| [`environment.py`](game_harness/environment.py), [`action.py`](game_harness/action.py) | Simulator adapter, live display, and controller rules |
| [`agent.py`](game_harness/agent.py), [`observation.py`](game_harness/observation.py) | Decision loop, observation assembly, and execution records |
| [`model.py`](game_harness/model.py) | OpenAI-compatible transport |
| [`memory.py`](game_harness/memory.py), [`reflection.py`](game_harness/reflection.py) | Memory lifecycle and reflection scheduling |
| [`recorder.py`](game_harness/recorder.py), [`evaluation.py`](game_harness/evaluation.py) | Audit artifacts and outcome metrics |

When extending the harness to another game, keep the game's input mapping, frame rendering, and outcome interpretation in its environment adapter. Keep the decision protocol game-independent. Changes to the protocol should have tests covering traceability, invalid output, disconnection, retry behavior, and memory restoration. The current cases are in [`tests/test_experiment.py`](tests/test_experiment.py).
