import json
from time import perf_counter

import requests

from .action import Action, MAX_HOLD_FRAMES
from .evaluation import Evaluation
from .memory import (
    MAX_TOOL_CALLS_PER_ROUND,
    MEMORY_TOOL_NAMES,
    READ_ONLY_TOOLS,
    WORKING_LIMIT,
    clip_text,
    working_value,
)
from .observation import MIN_STALL_FRAMES, Observation
from .recorder import normalize_prompts
from .reflection import ReflectionSchedule

DEFAULT_DECISION_MAX_TOKENS = 768
DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS = 3072
DEFAULT_REFLECTION_MAX_TOKENS = 8192
MAX_REFLECTION_RETRY_TOKENS = 16384
ADAPTIVE_THINKING_COOLDOWN = 3
VISUAL_STALL_COOLDOWN = 2
DIRECTIONAL_BUTTONS = frozenset({"up", "down", "left", "right"})
SUSTAINED_ACTION_HOLD_FRAMES = 48
MAX_REFLECTION_TOOL_ROUNDS = 3
REFLECTION_LIMIT = 800


def parse_json_object(text):
    if not isinstance(text, str):
        raise ValueError("expected a text response containing a JSON object")
    stripped = text.strip()
    if stripped.startswith("<think>") and "</think>" in stripped:
        stripped = stripped.split("</think>", 1)[1].strip()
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


def require_keys(data, keys):
    if not isinstance(data, dict) or data.keys() != set(keys):
        raise ValueError(f"expected exactly these fields: {', '.join(keys)}")


_OFF_EFFORT_VALUES = frozenset({"", "none", "off", "disabled"})


def detect_thinking_state(extra_body):
    """Infer whether thinking/reasoning is enabled, disabled, or left to server default."""
    if not isinstance(extra_body, dict) or not extra_body:
        return "default"
    thinking = extra_body.get("thinking")
    if isinstance(thinking, dict):
        kind = str(thinking.get("type", "")).strip().lower()
        if kind == "enabled":
            return "on"
        if kind == "disabled":
            return "off"
        if isinstance(thinking.get("enabled"), bool):
            return "on" if thinking["enabled"] else "off"
    elif isinstance(thinking, bool):
        return "on" if thinking else "off"
    enable_thinking = extra_body.get("enable_thinking")
    if isinstance(enable_thinking, bool):
        return "on" if enable_thinking else "off"
    kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and isinstance(kwargs.get("enable_thinking"), bool):
        return "on" if kwargs["enable_thinking"] else "off"
    effort = extra_body.get("reasoning_effort")
    if isinstance(effort, str):
        return "off" if effort.strip().lower() in _OFF_EFFORT_VALUES else "on"
    reasoning = extra_body.get("reasoning")
    if isinstance(reasoning, dict):
        if isinstance(reasoning.get("enabled"), bool):
            return "on" if reasoning["enabled"] else "off"
        if isinstance(reasoning.get("effort"), str):
            return "off" if reasoning["effort"].strip().lower() in _OFF_EFFORT_VALUES else "on"
    return "default"


def format_thinking_status(extra_body, adaptive_reason=None):
    """Format a compact status label describing active thinking mode and adaptive trigger."""
    state = detect_thinking_state(extra_body)
    if adaptive_reason:
        if state in ("on", "off"):
            return f"thinking={state} (adaptive:{adaptive_reason})"
        return f"thinking=adaptive({adaptive_reason})"
    return f"thinking={state}"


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
        self._last_recalled_ids = ()
        self._last_consult_meta = {}
        self._decision_token_floor = 0
        self.schemas = {
            "decision": object_schema({
                "buttons": {"type": "array", "items": {"type": "string", "enum": list(environment.buttons)},
                            "maxItems": len(environment.buttons)},
                "frames": {"type": "integer", "minimum": 1, "maximum": MAX_HOLD_FRAMES},
            }),
            "reflection": object_schema({
                "reflection": {"anyOf": [{"type": "string", "maxLength": REFLECTION_LIMIT}, {"type": "null"}]},
                "working": {"anyOf": [{"type": "string", "maxLength": WORKING_LIMIT}, {"type": "null"}]},
                "tool_calls": {
                    "type": "array",
                    "maxItems": MAX_TOOL_CALLS_PER_ROUND,
                    "items": object_schema({
                        "name": {"type": "string", "enum": list(MEMORY_TOOL_NAMES)},
                        "arguments": {"type": "object"},
                    }),
                },
            }),
        }

    def _adaptive_thinking_reason(self, observation):
        if not getattr(self.args, "adaptive_thinking", True):
            return None
        if not getattr(self.args, "reflection_extra_body", None):
            return None
        if self._post_surprise_decision:
            return "post_surprise"
        if (
            observation.consecutive_stalls >= 2
            and observation.consecutive_stall_frames >= MIN_STALL_FRAMES
            and (self.decisions - self._last_adaptive_decision) >= VISUAL_STALL_COOLDOWN
        ):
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
        current_sig = observation.current_scene_signature()
        # Order fields from least to most frequently changing to maximize KV prefix cache reuse.
        data = {
            "available_buttons": list(self.env.buttons),
            "max_hold_frames": MAX_HOLD_FRAMES,
            "memory": self.memory.slow_context(scene_sig=current_sig) if reflection else self.memory.fast_context(),
            "attempt": self.evaluation.current["attempt"],
            "recent_actions": observation.recent_actions(),
            "event": event,
            "outcome": outcome,
            "frame": self.evaluation.current["frames"],
        }
        offsets = (24, 12, 0) if reflection else observation.decision_offsets(self.args.observation_frames)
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
            data["attempt_history"] = self.evaluation.attempt_history()
            data["attempt_actions"] = observation.attempt_actions()
        else:
            data["held_buttons"] = observation.held_buttons()
            data["held_frames"] = observation.held_frames()
            recalled = self.memory.recall_by_scene(
                current_sig,
                exclude_ids=getattr(self.memory, "pinned_ids", ()),
            )
            data["scene_recall"] = recalled
            recalled_ids = tuple(item["id"] for item in recalled)
            if recalled_ids and recalled_ids != self._last_recalled_ids:
                summary = ", ".join(f"{item['id']}({item['similarity']:.2f})" for item in recalled)
                print(f"  [recall] scene matched: {summary}", flush=True)
            self._last_recalled_ids = recalled_ids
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
        base_decision_max_tokens = getattr(self.args, "decision_max_tokens", DEFAULT_DECISION_MAX_TOKENS)
        decision_floor = self._decision_token_floor
        if detect_thinking_state(base_extra_body) == "on":
            decision_floor = max(decision_floor, DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS)
        effective_decision_max_tokens = max(base_decision_max_tokens, decision_floor)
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
            default_max_tokens = max(effective_decision_max_tokens, DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS)
        else:
            extra_body = dict(base_extra_body)
            default_max_tokens = effective_decision_max_tokens
        system_prompt = self.prompts[schema_name]
        wait_callback = getattr(self.env, "pump_events", self.env.present) if self.env.visible else None
        total_rounds = MAX_REFLECTION_TOOL_ROUNDS if reflection else 1
        reflection_sigs = observation.reflection_scene_signatures() if reflection else ()
        total_latency_ms = 0.0
        all_tools = []
        if reflection:
            details = [
                f"frame={self.evaluation.current['frames']}",
                f"outcome={outcome}",
                format_thinking_status(extra_body),
            ]
            if event == "surprise_reflection":
                details.append(f"hist={observation.last_hist_delta:.2f}")
                details.append(f"pixel={observation.last_pixel_delta:.2f}")
            print(f"  [reflection] triggered: {event} ({', '.join(details)})", flush=True)
        for round_idx in range(total_rounds):
            is_final_round = reflection and (round_idx == total_rounds - 1)
            if is_final_round:
                data["final_reflection_round"] = True
            last_error = None
            escalated_max_tokens = None
            for attempt_idx in range(self.args.format_retries + 1):
                if adaptive_reason is not None and attempt_idx > 0:
                    active_extra_body = dict(base_extra_body)
                    active_max_tokens = effective_decision_max_tokens
                    active_adaptive_reason = None
                else:
                    active_extra_body = extra_body
                    active_max_tokens = default_max_tokens
                    active_adaptive_reason = adaptive_reason
                call_id = self.evaluation.calls + 1
                thinking_label = format_thinking_status(active_extra_body, active_adaptive_reason)
                if attempt_idx > 0:
                    print(
                        f"  [retry {attempt_idx}/{self.args.format_retries}] {event} call={call_id} "
                        f"{thinking_label} (error: {clip_text(last_error or '', 80)})",
                        flush=True,
                    )
                elif not reflection and active_adaptive_reason is not None:
                    print(f"  [decision] call={call_id} {thinking_label} | waiting...", flush=True)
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
                if escalated_max_tokens is not None:
                    body["max_tokens"] = max(body["max_tokens"], escalated_max_tokens)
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
                total_latency_ms += latency
                self.evaluation.model_call(latency)
                if reply.error:
                    self.recorder.event("model_response", call_id=call_id, status="api_error", latency_ms=latency,
                                        error=reply.error, raw_http=reply.raw_http)
                    raise RuntimeError(reply.error)

                if (
                    not reflection
                    and active_adaptive_reason is None
                    and reply.reasoning_content
                    and detect_thinking_state(active_extra_body) != "off"
                    and self._decision_token_floor < DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS
                ):
                    self._decision_token_floor = DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS
                    print(
                        f"  [decision] reasoning output detected; raising decision max_tokens to {self._decision_token_floor}",
                        flush=True,
                    )

                try:
                    result = parse_json_object(reply.content)
                    if reflection:
                        expected_keys = self.schemas["reflection"]["required"]
                        if response_format_mode == "json_schema":
                            require_keys(result, expected_keys)
                        else:
                            if not set(result).issubset(expected_keys):
                                raise ValueError(f"expected only these fields: {', '.join(expected_keys)}")
                            if "reflection" not in result and "tool_calls" not in result:
                                raise ValueError("expected reflection or tool_calls")
                            result = {
                                "reflection": result.get("reflection"),
                                "working": result.get("working"),
                                "tool_calls": result.get("tool_calls", []),
                            }
                        working = working_value(result["working"])
                        validated_calls = self.memory.validate_tool_calls(result["tool_calls"])
                        text = result["reflection"]
                        if text is None:
                            if is_final_round or not validated_calls:
                                raise ValueError("reflection must be a nonblank string")
                            norm_reflection = None
                        elif isinstance(text, str) and text.strip():
                            norm_reflection = clip_text(text.strip(), REFLECTION_LIMIT)
                        else:
                            raise ValueError("reflection must be a nonblank string")
                        parsed_result = {
                            "reflection": norm_reflection,
                            "working": working,
                            "tool_calls": validated_calls,
                        }
                        action = None
                    else:
                        require_keys(result, self.schemas["decision"]["required"])
                        action = Action.parse(result, self.env.buttons)
                        parsed_result = result
                except ValueError as exc:
                    sent_max_tokens = body["max_tokens"]
                    if reply.finish_reason == "length":
                        last_error = (
                            f"response truncated at max_tokens={sent_max_tokens} (finish_reason=length); "
                            "keep reasoning brief and return ONLY the JSON object"
                        )
                        if reflection:
                            escalated_max_tokens = min(
                                max(sent_max_tokens * 2, DEFAULT_REFLECTION_MAX_TOKENS),
                                MAX_REFLECTION_RETRY_TOKENS,
                            )
                        elif active_adaptive_reason is None:
                            escalated_max_tokens = min(
                                max(sent_max_tokens * 2, DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS),
                                DEFAULT_REFLECTION_MAX_TOKENS,
                            )
                            if self._decision_token_floor < DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS:
                                self._decision_token_floor = DEFAULT_ADAPTIVE_DECISION_MAX_TOKENS
                                print(
                                    f"  [decision] output truncated at max_tokens={sent_max_tokens}; "
                                    f"raising decision max_tokens to {self._decision_token_floor}",
                                    flush=True,
                                )
                    else:
                        last_error = str(exc)
                    self.recorder.event("model_response", call_id=call_id, status="invalid", latency_ms=latency,
                                        finish_reason=reply.finish_reason, raw_response=reply.content,
                                        raw_http=reply.raw_http, error=last_error)
                    data["format_error"] = last_error
                    continue

                data.pop("format_error", None)
                self.recorder.event("model_response", call_id=call_id, status="accepted", latency_ms=latency,
                                    finish_reason=reply.finish_reason, raw_response=reply.content,
                                    raw_http=reply.raw_http, parsed=parsed_result)
                if reflection:
                    tool_results = []
                    mutated = False
                    for tc in parsed_result["tool_calls"]:
                        out = self.memory.execute_tool(tc["name"], tc["arguments"], scene_sigs=reflection_sigs)
                        tool_results.append({"name": tc["name"], "arguments": tc["arguments"], "result": out})
                        if tc["name"] not in READ_ONLY_TOOLS:
                            mutated = True
                    if parsed_result["working"] is not None:
                        self.memory.set_working(parsed_result["working"])
                    if tool_results:
                        all_tools.extend(tc["name"] for tc in tool_results)
                        self.recorder.event("memory_tools", call_id=call_id, round=round_idx + 1, calls=tool_results)
                    if parsed_result["reflection"] is not None:
                        self.recorder.event("memory_update", call_id=call_id, memory=self.memory.snapshot())
                        self.recorder.event("reflection", call_id=call_id, phase=event, outcome=outcome,
                                            text=parsed_result["reflection"])
                        observation.clear_keyframes()
                        if event == "surprise_reflection":
                            self._post_surprise_decision = True
                        self._last_consult_meta = {
                            "thinking": thinking_label,
                            "latency_ms": total_latency_ms,
                            "rounds": round_idx + 1,
                            "tools": all_tools,
                        }
                        return call_id, None
                    tools_summary = ", ".join(tc["name"] for tc in tool_results)
                    print(
                        f"  [reflection] round {round_idx + 1}/{total_rounds} call={call_id} "
                        f"tools=[{tools_summary}] ({latency / 1000:.2f}s) -> next round",
                        flush=True,
                    )
                    data.setdefault("tool_results", []).append({"round": round_idx + 1, "results": tool_results})
                    if mutated or parsed_result["working"] is not None:
                        data["memory"] = self.memory.slow_context(scene_sig=current_sig)
                    break
                if adaptive_reason is not None:
                    self._last_adaptive_decision = self.decisions + 1
                self._post_surprise_decision = False
                self._last_consult_meta = {
                    "thinking": thinking_label,
                    "latency_ms": latency,
                    "adaptive_reason": active_adaptive_reason,
                }
                return call_id, action
            else:
                if reflection:
                    observation.clear_keyframes()
                    self.recorder.event("reflection_skipped", phase=event, outcome=outcome, error=last_error)
                    self._last_consult_meta = {
                        "thinking": format_thinking_status(extra_body),
                        "latency_ms": total_latency_ms,
                        "rounds": round_idx + 1,
                        "tools": all_tools,
                    }
                    return None, None
                raise RuntimeError(
                    f"Model returned invalid {schema_name} output after all format retries ({last_error})."
                )

    def run(self):
        while self.args.max_attempts is None or len(self.evaluation.attempts) < self.args.max_attempts:
            frame = self.env.reset()
            self.evaluation.start(self.env.position)
            self.schedule.reset_attempt()
            self._post_surprise_decision = False
            self._last_adaptive_decision = -ADAPTIVE_THINKING_COOLDOWN
            self._last_recalled_ids = ()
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
                        observation.record_keyframe(attempt["frames"], frame, action.buttons, executed)
                    index, png = observation.sample((0,))[0]
                    self.recorder.event("action_result", attempt=attempt["attempt"], **entry,
                                        end_frame=index, image=self.recorder.image(png))

                if outcome == "in_progress" and self.args.max_decisions == self.decisions:
                    outcome = "budget_exhausted"
                attempt["outcome"] = outcome
                if outcome != "in_progress":
                    self.recorder.event("attempt_end", **attempt)
                meta = self._last_consult_meta
                print(
                    f"  #{self.decisions:04d} call={call_id} {'+'.join(action.buttons) or 'release'} "
                    f"{executed}/{action.frames} frames | total={attempt['frames']} | {outcome} | "
                    f"{meta.get('thinking', 'thinking=default')} | {meta.get('latency_ms', 0.0) / 1000:.2f}s",
                    flush=True,
                )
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
                    rmeta = self._last_consult_meta
                    if reflection_id is not None:
                        tools_part = (
                            f", tools=[{', '.join(rmeta['tools'])}]"
                            if rmeta.get("tools")
                            else ""
                        )
                        print(
                            f"  [reflection] {event} recorded (call={reflection_id}, "
                            f"rounds={rmeta.get('rounds', 1)}{tools_part}, "
                            f"{rmeta.get('thinking', 'thinking=default')}, "
                            f"{rmeta.get('latency_ms', 0.0) / 1000:.2f}s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [reflection] {event} skipped after invalid outputs "
                            f"({rmeta.get('thinking', 'thinking=default')}, "
                            f"{rmeta.get('latency_ms', 0.0) / 1000:.2f}s)",
                            flush=True,
                        )
                if outcome != "in_progress":
                    break

            if outcome in ("cleared", "budget_exhausted"):
                return outcome
        return "attempt_budget_exhausted"
