import json
from time import perf_counter

import requests

from .action import Action, MAX_HOLD_FRAMES
from .evaluation import Evaluation
from .memory import MAX_NOTES, MAX_OPS, NOTE_LIMIT, WORKING_LIMIT, clip_text
from .observation import Observation
from .recorder import normalize_prompts
from .reflection import ReflectionSchedule

DEFAULT_DECISION_MAX_TOKENS = 768
DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS = 3072
DEFAULT_REFLECTION_MAX_TOKENS = 8192
ADAPTIVE_THINKING_COOLDOWN = 3
DIRECTIONAL_BUTTONS = frozenset({"up", "down", "left", "right"})
SUSTAINED_ACTION_HOLD_FRAMES = 48
REFLECTION_LIMIT = 800


def parse_json_object(text):
    if not isinstance(text, str):
        raise ValueError("expected a text response containing a JSON object")
    stripped = text.strip()
    if not stripped:
        raise ValueError("expected a text response containing a JSON object")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        if start == -1:
            raise ValueError("expected a JSON object") from None
        try:
            parsed, _ = json.JSONDecoder().raw_decode(stripped, start)
        except json.JSONDecodeError as exc:
            raise ValueError(str(exc)) from None
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def note_ops_schema():
    return object_schema({
        "add": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": NOTE_LIMIT},
            "maxItems": MAX_OPS,
        },
        "update": {
            "type": "array",
            "items": object_schema({
                "id": {"type": "string", "minLength": 1},
                "text": {"type": "string", "minLength": 1, "maxLength": NOTE_LIMIT},
            }),
            "maxItems": MAX_OPS,
        },
        "remove": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "maxItems": MAX_OPS,
        },
    })


def require_keys(data, keys):
    if not isinstance(data, dict) or data.keys() != set(keys):
        raise ValueError(f"expected exactly these fields: {', '.join(keys)}")


class Agent:
    def __init__(self, environment, model, memory, recorder, prompts, args):
        self.env = environment
        self.model = model
        self.memory = memory
        self.recorder = recorder
        self.prompts = normalize_prompts(prompts)
        self.args = args
        self.evaluation = Evaluation(environment.buttons)
        self.schedule = ReflectionSchedule(args.reflect_every)
        self.decisions = 0
        self._post_surprise_decision = False
        self._last_adaptive_decision = -ADAPTIVE_THINKING_COOLDOWN
        self.schemas = {
            "decision": object_schema({
                "buttons": {"type": "array", "items": {"type": "string", "enum": list(environment.buttons)},
                            "maxItems": len(environment.buttons)},
                "frames": {"type": "integer", "minimum": 1, "maximum": MAX_HOLD_FRAMES},
            }),
            "reflection": object_schema({
                "reflection": {"type": "string", "minLength": 1, "maxLength": REFLECTION_LIMIT},
                "memory": object_schema({
                    "working": {"anyOf": [{"type": "string", "maxLength": WORKING_LIMIT}, {"type": "null"}]},
                    "episodic": note_ops_schema(),
                    "semantic": note_ops_schema(),
                }),
            }),
        }

    def _adaptive_thinking_reason(self, observation):
        if not getattr(self.args, "adaptive_thinking", True):
            return None
        if not getattr(self.args, "reflection_extra_body", None):
            return None
        if self._post_surprise_decision:
            return "post_surprise"
        if observation.consecutive_stalls >= 2:
            return "visual_stall"
        if (
            (self.decisions - self._last_adaptive_decision) >= ADAPTIVE_THINKING_COOLDOWN
            and self.evaluation.near_recurring_failure_frame(self.evaluation.current["frames"])
        ):
            return "recurring_failure_zone"
        held = observation.held_frames()
        if (
            (self.decisions - self._last_adaptive_decision) >= ADAPTIVE_THINKING_COOLDOWN
            and any(
                frames >= SUSTAINED_ACTION_HOLD_FRAMES
                for button, frames in held.items()
                if button not in DIRECTIONAL_BUTTONS
            )
        ):
            return "sustained_action_hold"
        return None

    def consult(self, event, observation, outcome):
        reflection = event != "decision"
        schema_name = "reflection" if reflection else "decision"
        memory = self.memory.snapshot()
        # Order fields from least to most frequently changing to maximize KV prefix cache reuse.
        data = {
            "available_buttons": list(self.env.buttons),
            "max_hold_frames": MAX_HOLD_FRAMES,
            "memory": {layer: memory[layer] for layer in ("semantic", "episodic", "working")},
            "attempt": self.evaluation.current["attempt"],
            "recent_actions": observation.recent_actions(),
            "event": event,
            "outcome": outcome,
            "frame": self.evaluation.current["frames"],
        }
        if reflection:
            offsets = (24, 12, 0)
        elif self.args.observation_frames == 1:
            offsets = (0,)
        elif self.args.observation_frames == 2:
            offsets = (8, 0)
        else:
            offsets = (8, 4, 0)
        images = []
        frame_records = []
        sampled = (
            observation.sample_reflection_encoded(offsets)
            if reflection
            else observation.sample_encoded(offsets)
        )
        for index, png, data_url in sampled:
            frame_records.append({"frame": index, "png": self.recorder.image(png)})
            images.append({"type": "image_url", "image_url": {"url": data_url}})
        if reflection:
            data["max_notes"] = MAX_NOTES
            data["attempt_history"] = self.evaluation.attempt_history()
            data["attempt_actions"] = observation.attempt_actions()
        else:
            data["held_buttons"] = observation.held_buttons()
            data["held_frames"] = observation.held_frames()
        data["image_frames"] = [record["frame"] for record in frame_records]
        response_format_mode = getattr(self.args, "response_format", "json_schema")
        if response_format_mode == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": self.schemas[schema_name], "strict": True},
            }
        elif response_format_mode == "json_object":
            response_format = {"type": "json_object"}
        else:
            response_format = None
        base_extra_body = dict(getattr(self.args, "extra_body", None) or {})
        reflection_extra_body = dict(getattr(self.args, "reflection_extra_body", None) or {})
        adaptive_reason = None if reflection else self._adaptive_thinking_reason(observation)
        if reflection:
            extra_body = dict(base_extra_body)
            extra_body.update(reflection_extra_body)
            default_max_tokens = getattr(self.args, "reflection_max_tokens", DEFAULT_REFLECTION_MAX_TOKENS)
        elif adaptive_reason is not None:
            extra_body = dict(base_extra_body)
            extra_body.pop("max_tokens", None)
            adaptive_override = dict(reflection_extra_body)
            adaptive_override.pop("max_tokens", None)
            extra_body.update(adaptive_override)
            default_max_tokens = DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS
        else:
            extra_body = dict(base_extra_body)
            default_max_tokens = DEFAULT_DECISION_MAX_TOKENS
        system_prompt = self.prompts[schema_name]
        wait_callback = getattr(self.env, "pump_events", self.env.present) if self.env.visible else None
        last_error = None
        for attempt_idx in range(self.args.format_retries + 1):
            if adaptive_reason is not None and attempt_idx > 0:
                active_extra_body = dict(base_extra_body)
                active_max_tokens = DEFAULT_DECISION_MAX_TOKENS
                active_adaptive_reason = None
            else:
                active_extra_body = extra_body
                active_max_tokens = default_max_tokens
                active_adaptive_reason = adaptive_reason
            call_id = self.evaluation.calls + 1
            user_text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            body = {
                "model": self.model.name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "text", "text": user_text}, *images]},
                ],
                "stream": False,
                "temperature": self.args.temperature,
                "max_tokens": active_max_tokens,
            }
            if response_format is not None:
                body["response_format"] = response_format
            if active_extra_body:
                body.update(active_extra_body)
            self.recorder.event(
                "model_request", call_id=call_id, prompt_sha256=self.recorder.prompt_hashes[schema_name],
                endpoint=self.model.url, model=self.model.name, user_data=data, user_text=user_text,
                images=frame_records, response_format=response_format, extra_body=active_extra_body,
                adaptive_reason=active_adaptive_reason, temperature=body["temperature"],
                max_tokens=body["max_tokens"],
            )
            start = perf_counter()
            try:
                reply = self.model.request(body, wait_callback)
            except (requests.RequestException, KeyboardInterrupt) as exc:
                latency = (perf_counter() - start) * 1000
                self.evaluation.model_call(latency)
                self.recorder.event("model_response", call_id=call_id, latency_ms=latency,
                                    status="interrupted" if isinstance(exc, KeyboardInterrupt) else "transport_error",
                                    error=str(exc))
                raise
            latency = (perf_counter() - start) * 1000
            self.evaluation.model_call(latency)
            if reply.error:
                self.recorder.event("model_response", call_id=call_id, status="api_error", latency_ms=latency,
                                    error=reply.error, raw_http=reply.raw_http)
                raise RuntimeError(reply.error)

            try:
                result = parse_json_object(reply.content)
                require_keys(result, self.schemas[schema_name]["required"])
                if reflection:
                    text = result["reflection"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("reflection must be a nonblank string")
                    result["reflection"] = clip_text(text.strip(), REFLECTION_LIMIT)
                    patch = result["memory"]
                    self.memory.validate_patch(patch)
                    action = None
                else:
                    action = Action.parse(result, self.env.buttons)
                    patch = None
            except ValueError as exc:
                last_error = str(exc)
                self.recorder.event("model_response", call_id=call_id, status="invalid", latency_ms=latency,
                                    raw_response=reply.content, raw_http=reply.raw_http, error=last_error)
                data["format_error"] = last_error
                continue

            self.recorder.event("model_response", call_id=call_id, status="accepted", latency_ms=latency,
                                raw_response=reply.content, raw_http=reply.raw_http, parsed=result)
            if reflection:
                changes = self.memory.update(patch)
                self.recorder.event("memory_update", call_id=call_id, proposed=patch, changes=changes,
                                    memory=self.memory.snapshot())
                self.recorder.event("reflection", call_id=call_id, phase=event, outcome=outcome,
                                    text=result["reflection"])
                observation.clear_keyframes()
                if event == "surprise_reflection":
                    self._post_surprise_decision = True
            elif active_adaptive_reason is not None:
                self._last_adaptive_decision = self.decisions + 1
                self._post_surprise_decision = False
            else:
                self._post_surprise_decision = False
            return call_id, action
        if reflection:
            observation.clear_keyframes()
            self.recorder.event("reflection_skipped", phase=event, outcome=outcome, error=last_error)
            return None, None
        raise RuntimeError(f"Model returned invalid {schema_name} output after all format retries.")

    def run(self):
        while self.args.max_attempts is None or len(self.evaluation.attempts) < self.args.max_attempts:
            frame = self.env.reset()
            self.evaluation.start(self.env.position)
            self.schedule.reset_attempt()
            self._post_surprise_decision = False
            self._last_adaptive_decision = -ADAPTIVE_THINKING_COOLDOWN
            attempt = self.evaluation.current
            observation = Observation(image_size=getattr(self.args, "image_size", None))
            observation.add_frame(0, frame)
            self.recorder.event("attempt_start", attempt=attempt["attempt"], memory=self.memory.snapshot())
            self.env.present()
            print(f"Attempt {attempt['attempt']}", flush=True)
            while True:
                call_id, action = self.consult("decision", observation, "in_progress")
                self.decisions += 1
                attempt["decisions"] += 1
                self.evaluation.record_action(action.buttons)
                self.recorder.event("action_start", attempt=attempt["attempt"], call_id=call_id,
                                    start_frame=attempt["frames"], selected=action.as_dict())
                outcome = "in_progress"
                executed = 0
                self.env.resume_timing()
                try:
                    for _ in range(action.frames):
                        frame, outcome = self.env.step(action.buttons)
                        executed += 1
                        self.evaluation.step(self.env.position)
                        observation.add_frame(attempt["frames"], frame)
                        self.env.present()
                        if outcome != "in_progress":
                            break
                finally:
                    actual = {"buttons": list(action.buttons), "frames": executed}
                    entry = {"call_id": call_id, "start_frame": attempt["frames"] - executed,
                             "selected": action.as_dict(), "executed": actual, "outcome": outcome}
                    observation.add_action(entry)
                    if executed > 0:
                        observation.record_keyframe(attempt["frames"], frame, action.buttons)
                    index, png = observation.sample((0,))[0]
                    self.recorder.event("action_result", attempt=attempt["attempt"], **entry,
                                        end_frame=index, image=self.recorder.image(png))

                if outcome == "in_progress" and self.args.max_decisions == self.decisions:
                    outcome = "budget_exhausted"
                attempt["outcome"] = outcome
                if outcome != "in_progress":
                    self.recorder.event("attempt_end", **attempt)
                print(f"  #{self.decisions:04d} call={call_id} {'+'.join(action.buttons) or 'release'} "
                      f"{executed}/{action.frames} frames | total={attempt['frames']} | {outcome}", flush=True)
                event = self.schedule.after_action(
                    attempt["decisions"],
                    outcome,
                    frames=attempt["frames"],
                    best_prior_frames=self.evaluation.best_prior_frames(),
                    completed_attempts=len(self.evaluation.completed_prior()),
                    visual_surprise=observation.is_visual_surprise(),
                )
                if event:
                    reflection_id, _ = self.consult(event, observation, outcome)
                    if reflection_id is not None:
                        print(f"  {event} recorded (call {reflection_id})", flush=True)
                    else:
                        print(f"  {event} skipped after invalid outputs", flush=True)
                if outcome != "in_progress":
                    break

            if outcome in ("cleared", "budget_exhausted"):
                return outcome
        return "attempt_budget_exhausted"
