import argparse
import base64
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import requests

from game_harness.action import Action
from game_harness.agent import Agent, detect_thinking_state, format_thinking_status
from game_harness.environment import MarioEnvironment
from game_harness.memory import MAX_TOOL_CALLS_PER_ROUND, Memory, MemoryStore
from game_harness.model import ModelClient, Reply
from game_harness.observation import Observation, encode_scene_signature, scene_signature_similarity
from game_harness.recorder import Recorder
from cli import is_local_base_url, json_object_arg, parse_args

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    "decision": (ROOT / "decision_prompt.txt").read_text(encoding="utf-8"),
    "reflection": (ROOT / "reflection_prompt.txt").read_text(encoding="utf-8"),
}


def decision(buttons, frames):
    return {"buttons": buttons, "frames": frames}


def tool_call(name, **arguments):
    return {"name": name, "arguments": arguments}


def reflection(text="Model reflection", working=None, tool_calls=()):
    return {"reflection": text, "working": working, "tool_calls": list(tool_calls)}


class FakeModel:
    name = "test"
    url = "http://localhost/test"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.bodies = []

    def request(self, body, on_wait=None):
        self.bodies.append(body)
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, Reply):
            return result
        if isinstance(result, str):
            return Reply(result)
        return Reply(json.dumps(result))


class FakeEnvironment:
    visible = False
    buttons = ("left", "right", "a")

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.resets = 0
        self.executed = []
        self.order = []

    def reset(self):
        self.resets += 1
        self.position = 800
        self.order.append("reset")
        return self.image()

    def image(self):
        return np.full((8, 8, 3), self.position % 256, dtype=np.uint8)

    def step(self, buttons):
        self.executed.append(buttons)
        self.position += 1
        return self.image(), next(self.outcomes)

    def present(self):
        self.order.append("present")

    def resume_timing(self):
        pass


class HarnessTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.memory_file = self.temp / "memory.json"

    def make_agent(self, model, env, **changes):
        args = {"reflect_every": 2, "format_retries": 2, "temperature": 0,
                "max_attempts": None, "max_decisions": None, "observation_frames": 3}
        args.update(changes)
        recorder = Recorder(self.temp / "runs", PROMPTS, {})
        agent = Agent(env, model, Memory(self.memory_file), recorder, PROMPTS, SimpleNamespace(**args))
        self.addCleanup(recorder.log.close)
        return agent

    @staticmethod
    def events(agent, kind):
        return [
            record for line in (agent.recorder.path / "events.jsonl").read_text().splitlines()
            if (record := json.loads(line))["event"] == kind
        ]

    def test_failed_attempt_reflects_and_reuses_memory_then_clears(self):
        env = FakeEnvironment(["in_progress", "failed", "cleared"])
        model = FakeModel([
            decision(["left", "right"], 2),
            decision(["a", "left"], 12),
            reflection(
                working="",
                tool_calls=[
                    tool_call("memory_upsert", category="episodes", title="Ep 1", text="Episode from the model"),
                    tool_call("memory_upsert", category="knowledge", title="Lesson 1", text="Lesson from the model"),
                    tool_call("pin_context", ids=["e1", "k1"]),
                ],
            ),
            decision([], 1),
            reflection(tool_calls=[tool_call("memory_delete", id="e1")]),
        ])
        agent = self.make_agent(model, env)
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual(env.resets, 2)
        self.assertEqual(env.executed, [("a", "left"), ("a", "left"), ()])
        for kind, text in PROMPTS.items():
            self.assertEqual((agent.recorder.path / f"{kind}_prompt.txt").read_text(encoding="utf-8"), text)
        expected_hashes = {kind: sha256(text.encode()).hexdigest() for kind, text in PROMPTS.items()}
        self.assertEqual(self.events(agent, "run_start")[0]["prompt_sha256"], expected_hashes)
        data = [json.loads(body["messages"][1]["content"][0]["text"]) for body in model.bodies]
        for body, payload in zip(model.bodies, data, strict=True):
            kind = "decision" if payload["event"] == "decision" else "reflection"
            self.assertEqual(body["messages"][0]["content"], PROMPTS[kind])
        self.assertIn("format_error", data[1])
        self.assertEqual(data[2]["event"], "attempt_end_reflection")
        self.assertEqual(data[2]["outcome"], "failed")
        self.assertEqual(data[2]["recent_actions"], [[0, ["a", "left"], 12, 2, "failed"]])
        self.assertEqual(data[3]["frame"], 0)
        self.assertEqual(
            data[3]["memory"]["active_context"],
            [
                {"id": "e1", "category": "episodes", "title": "Ep 1", "text": "Episode from the model"},
                {"id": "k1", "category": "knowledge", "title": "Lesson 1", "text": "Lesson from the model"},
            ],
        )
        self.assertEqual(data[3]["memory"]["working"], "")
        self.assertNotIn("position", data[3])
        self.assertNotIn("furthest_x", data[3])
        actions = self.events(agent, "action_result")
        self.assertEqual([(item["call_id"], item["executed"]["frames"]) for item in actions], [(2, 2), (4, 1)])
        self.assertEqual(actions[0]["selected"]["frames"], 12)
        responses = {item["call_id"]: item for item in self.events(agent, "model_response")}
        for action in actions:
            self.assertEqual(responses[action["call_id"]]["status"], "accepted")
            self.assertEqual(responses[action["call_id"]]["parsed"]["buttons"], action["executed"]["buttons"])
        for request, body in zip(self.events(agent, "model_request"), model.bodies, strict=True):
            kind = "decision" if request["user_data"]["event"] == "decision" else "reflection"
            self.assertEqual(request["prompt_sha256"], expected_hashes[kind])
            for image, part in zip(request["images"], body["messages"][1]["content"][1:], strict=True):
                png = (agent.recorder.path / image["png"]).read_bytes()
                self.assertEqual(Path(image["png"]).stem, sha256(png).hexdigest())
                prefix, encoded = part["image_url"]["url"].split(",", 1)
                self.assertEqual(prefix, "data:image/png;base64")
                self.assertEqual(base64.b64decode(encoded, validate=True), png)
        summary = agent.evaluation.summary()
        self.assertEqual((summary["attempts"], summary["game_frames"], summary["clear_rate"]), (2, 3, 0.5))
        self.assertEqual(summary["inference_calls"], 5)
        reloaded = Memory(self.memory_file)
        self.assertEqual(reloaded.snapshot()["episodes"], [])
        self.assertEqual(
            [(e["id"], e["text"]) for e in reloaded.snapshot()["knowledge"]],
            [("k1", "Lesson from the model")],
        )

        restarted = FakeModel([decision([], 1), reflection()])
        second = self.make_agent(restarted, FakeEnvironment(["failed"]), max_attempts=1)
        self.assertEqual(second.run(), "attempt_budget_exhausted")
        first_input = json.loads(restarted.bodies[0]["messages"][1]["content"][0]["text"])
        self.assertEqual(
            [(e["id"], e["text"]) for e in first_input["memory"]["active_context"]],
            [("k1", "Lesson from the model")],
        )

    def test_periodic_and_budget_reflections(self):
        model = FakeModel([decision([], 1), reflection(), decision(["right"], 2), reflection()])
        env = FakeEnvironment(["in_progress"] * 3)
        agent = self.make_agent(model, env, reflect_every=1, max_decisions=2)
        self.assertEqual(agent.run(), "budget_exhausted")
        self.assertEqual(env.executed, [(), ("right",), ("right",)])
        reflections = self.events(agent, "reflection")
        self.assertEqual([item["phase"] for item in reflections],
                         ["periodic_reflection", "attempt_end_reflection"])
        self.assertEqual(reflections[-1]["outcome"], "budget_exhausted")
        self.assertIsNone(agent.evaluation.summary()["clear_rate"])

    def test_two_images_for_decisions_keep_three_for_reflection(self):
        model = FakeModel([decision([], 24), decision(["right"], 1), reflection()])
        agent = self.make_agent(model, FakeEnvironment(["in_progress"] * 25),
                                max_decisions=2, observation_frames=2)
        self.assertEqual(agent.run(), "budget_exhausted")
        requests = self.events(agent, "model_request")
        self.assertEqual([r["user_data"]["image_frames"] for r in requests],
                         [[0], [0, 24], [1, 13, 25]])
        self.assertEqual(requests[1]["user_data"]["recent_actions"], [[0, [], 24, 24, "in_progress"]])
        self.assertEqual(requests[1]["user_text"], model.bodies[1]["messages"][1]["content"][0]["text"])

    def test_disconnect_stops_game_and_logs_error(self):
        model = FakeModel([decision(["a"], 2), requests.ConnectionError("offline")])
        env = FakeEnvironment(["in_progress"] * 2)
        agent = self.make_agent(model, env)
        with self.assertRaises(requests.ConnectionError):
            agent.run()
        self.assertEqual(env.executed, [("a",), ("a",)])
        self.assertEqual(self.events(agent, "model_response")[-1]["status"], "transport_error")
        self.assertEqual(len(self.events(agent, "action_start")), 1)

    def test_no_fallback_after_repeated_invalid_responses(self):
        env = FakeEnvironment([])
        agent = self.make_agent(FakeModel([decision(["a"], 0), decision(["a"], 25)]),
                                env, format_retries=1)
        with self.assertRaisesRegex(RuntimeError, "invalid decision"):
            agent.run()
        self.assertEqual(env.executed, [])
        self.assertEqual(self.events(agent, "action_result"), [])

    def test_real_game_failure_and_normal_reset(self):
        class HoldRightModel(FakeModel):
            def request(self, body, on_wait=None):
                self.bodies.append(body)
                data = json.loads(body["messages"][1]["content"][0]["text"])
                if data["event"] == "decision":
                    result = decision(["right"], 24)
                else:
                    result = reflection(
                        tool_calls=[
                            tool_call("memory_upsert", category="episodes", title="Ended", text="The attempt ended"),
                            tool_call("pin_context", ids=["e1"]),
                        ]
                    )
                return Reply(json.dumps(result))

        env = MarioEnvironment("SuperMarioBros-1-1-v0", False, 4, 60)
        self.addCleanup(env.close)
        model = HoldRightModel([])
        agent = self.make_agent(model, env, reflect_every=100, max_attempts=2)
        self.assertEqual(agent.run(), "attempt_budget_exhausted")
        outcomes = self.events(agent, "attempt_end")
        self.assertEqual([item["outcome"] for item in outcomes], ["failed", "failed"])
        starts = [item for item in self.events(agent, "model_request")
                  if item["user_data"]["event"] == "decision" and item["user_data"]["frame"] == 0]
        self.assertEqual(starts[0]["images"], starts[1]["images"])
        self.assertEqual(
            [(e["id"], e["text"]) for e in starts[1]["user_data"]["memory"]["active_context"]],
            [("e1", "The attempt ended")],
        )

    def test_model_wait_pumps_the_live_display(self):
        model = ModelClient("http://localhost:8080", "test", 1)
        self.addCleanup(model.close)
        presented = []

        def post(_):
            sleep(0.12)
            return Reply("response")

        with patch.object(model, "_post", side_effect=post):
            reply = model.request({}, lambda: presented.append(True))
        self.assertEqual(reply.content, "response")
        self.assertTrue(presented)

    def test_decision_rejects_extra_keys_and_preserves_reflection_working_memory(self):
        env = FakeEnvironment(["in_progress", "cleared"])
        model = FakeModel([
            decision(["right"], 1),
            reflection(working="Keep note"),
            {"buttons": ["right"], "frames": 1, "working_memory": "Should fail"},
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(model, env, reflect_every=1, format_retries=1)
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual(agent.memory.snapshot()["working"], "Keep note")
        responses = self.events(agent, "model_response")
        self.assertEqual([r["status"] for r in responses[:4]], ["accepted", "accepted", "invalid", "accepted"])

    def test_prefix_cache_field_ordering(self):
        env = FakeEnvironment(["cleared"])
        model = FakeModel([{"buttons": [], "frames": 1}, reflection()])
        agent = self.make_agent(model, env)
        self.assertEqual(agent.run(), "cleared")
        first_user = json.loads(model.bodies[0]["messages"][1]["content"][0]["text"])
        self.assertEqual(
            list(first_user.keys()),
            ["available_buttons", "max_hold_frames", "memory", "attempt",
             "recent_actions", "event", "outcome", "frame", "held_buttons", "held_frames",
             "scene_recall", "image_frames"],
        )
        self.assertEqual(list(first_user["memory"].keys()), ["goals", "active_context", "working"])

    def test_chunked_action_history_eviction(self):
        obs = Observation()
        for i in range(12):
            obs.add_action({
                "start_frame": i,
                "selected": {"buttons": ["right"], "frames": 1},
                "executed": {"frames": 1},
                "outcome": "in_progress",
            })
        self.assertEqual(len(obs.actions), 12)
        obs.add_action({
            "start_frame": 12,
            "selected": {"buttons": ["a"], "frames": 1},
            "executed": {"frames": 1},
            "outcome": "in_progress",
        })
        self.assertEqual(len(obs.actions), 6)
        self.assertEqual([row[0] for row in obs.recent_actions()], [7, 8, 9, 10, 11, 12])

    def test_image_resizing_and_encoding_cache(self):
        obs = Observation(image_size=(192, 192))
        large = np.zeros((240, 256, 3), dtype=np.uint8)
        small = np.zeros((8, 8, 3), dtype=np.uint8)
        obs.add_frame(0, large)
        obs.add_frame(1, small)
        with patch("game_harness.observation.Image.fromarray", wraps=Image.fromarray) as encode_mock:
            first = obs.sample_encoded((1,))
            second = obs.sample((1,))
            self.assertEqual(encode_mock.call_count, 1)
        self.assertEqual(first[0][1], second[0][1])
        with Image.open(BytesIO(first[0][1])) as img:
            self.assertEqual(img.size, (192, 192))
        small_encoded = obs.sample_encoded((0,))
        with Image.open(BytesIO(small_encoded[0][1])) as img:
            self.assertEqual(img.size, (8, 8))

    def test_model_client_reuses_session_and_closes(self):
        model = ModelClient("http://localhost:8080", "test", 1)
        mock_response = MagicMock(ok=True, text="{}")
        mock_response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        with patch.object(model.session, "post", return_value=mock_response) as post_mock, \
             patch.object(model.session, "close", wraps=model.session.close) as close_mock:
            self.assertEqual(model.request({"a": 1}).content, "ok")
            self.assertEqual(model.request({"a": 2}).content, "ok")
            self.assertEqual(post_mock.call_count, 2)
            model.close()
            close_mock.assert_called_once()

    def test_environment_pump_events_avoids_render(self):
        env = MarioEnvironment("SuperMarioBros-1-1-v0", False, 4, 60)
        self.addCleanup(env.close)
        viewer = MagicMock(is_open=True)
        env.visible = True
        env.env.unwrapped.viewer = viewer
        with patch.object(env, "present") as present_mock:
            env.pump_events()
        viewer._window.dispatch_events.assert_called_once()
        present_mock.assert_not_called()

    def test_manual_memory_reset(self):
        memory = Memory(self.memory_file)
        self.assertIsInstance(memory, MemoryStore)
        memory.upsert("knowledge", "Rule", "Persist this", tags=["core"], status="verified")
        memory.set_working("Only in this process")
        self.assertEqual(Memory(self.memory_file).snapshot()["working"], "")
        self.assertEqual(len(Memory(self.memory_file).snapshot()["knowledge"]), 1)
        self.assertEqual(Memory(self.memory_file, reset=True).snapshot()["knowledge"], [])
        self.assertEqual(Memory(self.memory_file).snapshot()["knowledge"], [])

    def test_incremental_memory_ops_upsert_cap_and_retry(self):
        memory = Memory(self.memory_file)
        # Upsert deduplicates identical text, updates in LRU order, links evidence, searches, and deletes.
        r1 = memory.upsert("episodes", "Pit fall", "Fell in pit at bridge", tags=["pit"])
        r2 = memory.upsert("knowledge", "First", "First rule", tags=["rule"], status="hypothesis")
        memory.upsert("knowledge", "First", "First rule", tags=["rule", "verified"], status="verified")
        r3 = memory.upsert("knowledge", "Second", "Second rule", evidence_ids=[r1["id"]])
        r4 = memory.upsert("knowledge", "Third", "Third rule", tags=["unresolved"])
        self.assertEqual([n["id"] for n in memory.snapshot()["knowledge"]], ["k1", "k2", "k3"])

        # Updating k2 moves it to the tail; deleting k1 removes it from knowledge and pinned_ids.
        memory.upsert("knowledge", "Second", "Second revised", entry_id=r3["id"], status="verified")
        memory.delete(r2["id"])
        self.assertEqual([n["id"] for n in memory.snapshot()["knowledge"]], ["k3", "k2"])
        self.assertEqual(memory.snapshot()["knowledge"][-1]["text"], "Second revised")
        self.assertEqual(memory.snapshot()["knowledge"][-1]["evidence_ids"], ["e1"])

        # Tag and query search + direct get
        unresolved = memory.search(tags=["unresolved"])
        self.assertEqual([item["id"] for item in unresolved], [r4["id"]])
        by_query = memory.search(query="revised", category="knowledge")
        self.assertEqual([item["id"] for item in by_query], ["k2"])
        fetched = memory.get(["k2", "e1", "missing_id"])
        self.assertEqual([e["id"] for e in fetched["entries"]], ["k2", "e1"])
        self.assertEqual(fetched["missing"], ["missing_id"])

        # Goals & pin_context
        memory.update_goals([{"title": "Cross bridge", "status": "active"}, {"title": "Find key"}])
        self.assertEqual([g["id"] for g in memory.snapshot()["goals"]], ["g1", "g2"])
        pin_res = memory.pin_context(["k2", "e1", "nope"])
        self.assertEqual(pin_res, {"pinned_ids": ["k2", "e1"], "ignored": ["nope"]})

        # Overlong notes are clipped to 500 chars and accepted; blank notes still trigger format_error retry.
        long_note = "x" * 260
        clipped_source = "y" * 510
        env = FakeEnvironment(["in_progress", "cleared"])
        model = FakeModel([
            decision(["right"], 1),
            reflection(tool_calls=[tool_call("memory_upsert", category="skills", title="Clip", text=clipped_source)]),
            decision(["right"], 1),
            reflection(tool_calls=[tool_call("memory_upsert", category="skills", title="Blank", text="   ")]),
            reflection(tool_calls=[tool_call("memory_upsert", category="skills", title="Long", text=long_note)]),
        ])
        agent = self.make_agent(model, env, reflect_every=1, format_retries=1)
        self.assertEqual(agent.run(), "cleared")
        responses = self.events(agent, "model_response")
        self.assertEqual([r["status"] for r in responses], ["accepted", "accepted", "accepted", "invalid", "accepted"])
        self.assertEqual(
            [n["text"] for n in Memory(self.memory_file).snapshot()["skills"]],
            ["y" * 500, long_note],
        )

    def test_attempt_actions_merges_and_bounds_long_traces(self):
        obs = Observation()
        for i in range(45):
            obs.add_action({
                "start_frame": i * 10,
                "selected": {"buttons": ["right"] if i % 2 == 0 else ["a"], "frames": 10},
                "executed": {"frames": 10},
                "outcome": "in_progress",
            })
        compressed = obs.attempt_actions(max_entries=10)
        self.assertEqual(len(compressed), 11)
        self.assertEqual(compressed[5], ["...", 35])
        self.assertEqual(compressed[0][0], 0)
        self.assertEqual(compressed[-1][0], 440)

        obs2 = Observation()
        for i, (btns, dur, out) in enumerate([
            (["right"], 10, "in_progress"),
            (["right"], 20, "in_progress"),
            (["right", "a"], 15, "in_progress"),
            (["right", "a"], 5, "failed"),
        ]):
            obs2.add_action({
                "start_frame": i * 10,
                "selected": {"buttons": btns, "frames": dur},
                "executed": {"frames": dur},
                "outcome": out,
            })
        self.assertEqual(obs2.attempt_actions(), [
            [0, ["right"], 30, 2, "in_progress"],
            [20, ["right", "a"], 15, 1, "in_progress"],
            [30, ["right", "a"], 5, 1, "failed"],
        ])

    def test_milestone_reflection_and_non_privileged_history(self):
        # 2 short completed attempts (5 frames each -> best_prior_frames=5, threshold=65),
        # then attempt 3 crosses threshold at frame 70 and triggers milestone_reflection once.
        outcomes = (["in_progress"] * 4 + ["failed"]) * 2 + ["in_progress"] * 75 + ["cleared"]
        env = FakeEnvironment(outcomes)
        model = FakeModel([
            decision(["right"], 5), reflection(),
            decision(["right"], 5), reflection(),
            decision(["right"], 20),
            decision(["right"], 20),
            decision(["right"], 20),
            decision(["right", "a"], 10),
            reflection(tool_calls=[tool_call("memory_upsert", category="episodes", title="Gap", text="right+a cleared gap")]),
            decision(["right"], 6),
            reflection(),
        ])
        agent = self.make_agent(model, env, reflect_every=100)
        self.assertEqual(agent.run(), "cleared")
        reflections = self.events(agent, "reflection")
        self.assertEqual([r["phase"] for r in reflections], [
            "attempt_end_reflection",
            "attempt_end_reflection",
            "milestone_reflection",
            "attempt_end_reflection",
        ])
        reqs = self.events(agent, "model_request")
        decision_reqs = [r["user_data"] for r in reqs if r["user_data"]["event"] == "decision"]
        milestone_req = [r["user_data"] for r in reqs if r["user_data"]["event"] == "milestone_reflection"][0]
        for dr in decision_reqs:
            self.assertNotIn("attempt_history", dr)
            self.assertNotIn("attempt_actions", dr)
            self.assertNotIn("counts", dr["memory"])
        self.assertIn("counts", milestone_req["memory"])
        self.assertIn("recent_index", milestone_req["memory"])
        self.assertEqual(milestone_req["attempt_history"], {
            "completed_attempts": 2,
            "best_prior_frames": 5,
            "recent": [[1, 5, 1, "failed"], [2, 5, 1, "failed"]],
            "button_counts": {"left": 0, "right": 6, "a": 1},
        })
        self.assertEqual(milestone_req["attempt_actions"], [
            [0, ["right"], 60, 3, "in_progress"],
            [60, ["right", "a"], 10, 1, "in_progress"],
        ])
        for banned in ("start_x", "furthest_x", "forward_distance"):
            self.assertNotIn(banned, json.dumps(milestone_req))

    def test_action_interface_bounds(self):
        self.assertEqual(Action.parse(decision([], 24), ("a", "b")).frames, 24)
        for buttons, frames in [(["a", "a"], 1), (["unknown"], 1), (["a"], True), (["a"], 25)]:
            with self.subTest(buttons=buttons, frames=frames), self.assertRaises(ValueError):
                Action.parse(decision(buttons, frames), ("a", "b"))

    def test_non_streaming_response_format_and_extra_body(self):
        # Verify json_object mode, non-streaming, extra_body, and reflection_extra_body override.
        model = FakeModel([decision(["right"], 1), reflection()])
        agent = self.make_agent(
            model,
            FakeEnvironment(["cleared"]),
            response_format="json_object",
            extra_body={"thinking": {"type": "disabled"}, "seed": 42},
            reflection_extra_body={"thinking": {"type": "enabled"}},
        )
        self.assertEqual(agent.run(), "cleared")
        self.assertFalse(model.bodies[0]["stream"])
        self.assertFalse(model.bodies[1]["stream"])
        self.assertEqual(model.bodies[0]["response_format"], {"type": "json_object"})
        self.assertEqual(model.bodies[1]["response_format"], {"type": "json_object"})
        self.assertEqual(model.bodies[0]["thinking"], {"type": "disabled"})
        self.assertEqual(model.bodies[0]["seed"], 42)
        self.assertEqual(model.bodies[1]["thinking"], {"type": "enabled"})
        self.assertEqual(model.bodies[1]["seed"], 42)
        reqs = self.events(agent, "model_request")
        self.assertEqual(reqs[0]["extra_body"], {"thinking": {"type": "disabled"}, "seed": 42})
        self.assertEqual(reqs[1]["extra_body"], {"thinking": {"type": "enabled"}, "seed": 42})

        # Verify response_format="none" omits response_format from body.
        none_model = FakeModel([decision(["right"], 1), reflection()])
        none_agent = self.make_agent(none_model, FakeEnvironment(["cleared"]), response_format="none")
        self.assertEqual(none_agent.run(), "cleared")
        self.assertNotIn("response_format", none_model.bodies[0])
        self.assertNotIn("response_format", none_model.bodies[1])

    def test_json_object_arg_validation(self):
        self.assertEqual(json_object_arg('{"thinking":{"type":"disabled"}}'), {"thinking": {"type": "disabled"}})
        for bad in ("not-json", "[1, 2]", '{"model":"x"}', '{"stream":true}', '{"response_format":{}}'):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                json_object_arg(bad)

    def test_json_object_tolerant_memory_patch(self):
        env = FakeEnvironment(["failed", "cleared"])
        model = FakeModel([
            decision(["right"], 1),
            {
                "reflection": "Omitted tool_calls/working defaults and content alias work.",
                "tool_calls": [
                    {
                        "name": "memory_upsert",
                        "arguments": {
                            "category": "episodes",
                            "title": "Alias episode",
                            "content": "Stored via content alias",
                        },
                    },
                    {
                        "name": "memory_upsert",
                        "arguments": {
                            "category": "skills",
                            "title": "Jump skill",
                            "text": "Tap right then a",
                            "status": "verified",
                        },
                    },
                ],
            },
            # Unknown tool name still fails and triggers retry.
            decision(["right"], 1),
            {
                "reflection": "Bad tool call",
                "working": None,
                "tool_calls": [{"name": "unknown_tool", "arguments": {}}],
            },
            reflection(),
        ])
        agent = self.make_agent(model, env, response_format="json_object", format_retries=1)
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual([r["status"] for r in self.events(agent, "model_response")], [
            "accepted", "accepted", "accepted", "invalid", "accepted",
        ])
        self.assertEqual(model.bodies[1]["max_tokens"], 8192)
        snap = Memory(self.memory_file).snapshot()
        self.assertEqual(snap["episodes"][0]["text"], "Stored via content alias")
        self.assertEqual(snap["skills"][0]["text"], "Tap right then a")

    def test_split_prompts_isolate_schemas_and_validate_mapping(self):
        self.assertNotIn('"reflection"', PROMPTS["decision"])
        self.assertNotIn('"tool_calls"', PROMPTS["decision"])
        self.assertNotIn("memory_search", PROMPTS["decision"])
        self.assertNotIn('{"buttons":', PROMPTS["reflection"])
        self.assertNotIn('"max_hold_frames"', PROMPTS["reflection"])
        self.assertIn("memory_search", PROMPTS["reflection"])
        self.assertIn("pin_context", PROMPTS["reflection"])
        self.assertIn("evidence_ids", PROMPTS["reflection"])
        with self.assertRaises(ValueError):
            Recorder(self.temp / "bad_runs", {"decision": "only"}, {})

    def test_reflection_max_tokens_default_and_cli_override(self):
        self.assertEqual(parse_args([]).reflection_max_tokens, 8192)
        self.assertEqual(parse_args(["--reflection-max-tokens", "16384"]).reflection_max_tokens, 16384)
        with self.assertRaises(SystemExit):
            parse_args(["--reflection-max-tokens", "0"])

        model = FakeModel([decision(["right"], 1), reflection()])
        agent = self.make_agent(
            model,
            FakeEnvironment(["cleared"]),
            reflection_max_tokens=16384,
        )
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual(model.bodies[0]["max_tokens"], 768)
        self.assertEqual(model.bodies[1]["max_tokens"], 16384)

        override_model = FakeModel([decision(["right"], 1), reflection()])
        override_agent = self.make_agent(
            override_model,
            FakeEnvironment(["cleared"]),
            reflection_max_tokens=16384,
            reflection_extra_body={"max_tokens": 12000},
        )
        self.assertEqual(override_agent.run(), "cleared")
        self.assertEqual(override_model.bodies[1]["max_tokens"], 12000)

    def test_tolerant_json_extraction_and_length_clipping(self):
        fenced_decision = '```json\n{"buttons":["right"],"frames":1}\n```'
        extra_brace_reflection = json.dumps({
            "reflection": "R" * 850,
            "working": "W" * 500,
            "tool_calls": [
                tool_call("memory_upsert", category="episodes", title="T" * 150, text="E" * 550),
                *[
                    tool_call("memory_upsert", category="knowledge", title=f"K{i}", text=f"S{i}")
                    for i in range(MAX_TOOL_CALLS_PER_ROUND + 1)
                ],
            ],
        }) + "}"
        agent = self.make_agent(
            FakeModel([fenced_decision, extra_brace_reflection]),
            FakeEnvironment(["cleared"]),
        )
        self.assertEqual(agent.run(), "cleared")
        ref = self.events(agent, "reflection")[0]
        self.assertEqual(len(ref["text"]), 800)
        snap = agent.memory.snapshot()
        self.assertEqual(len(snap["working"]), 480)
        self.assertEqual(len(snap["episodes"][0]["title"]), 120)
        self.assertEqual(len(snap["episodes"][0]["text"]), 500)
        # MAX_TOOL_CALLS_PER_ROUND is 6: 1 episode + 5 knowledge calls kept.
        self.assertEqual([n["text"] for n in snap["knowledge"]], [f"S{i}" for i in range(5)])

    def test_reflection_failure_skips_without_crashing(self):
        Memory(self.memory_file).upsert("knowledge", "Keep rule", "Keep rule", status="verified")
        model = FakeModel([
            decision(["right"], 1),
            "not json",
            reflection(text="   "),
            decision(["right"], 1),
            reflection(tool_calls=[tool_call("memory_upsert", category="episodes", title="Done", text="Finished cleanly")]),
        ])
        agent = self.make_agent(
            model,
            FakeEnvironment(["in_progress", "cleared"]),
            reflect_every=1,
            format_retries=1,
        )
        self.assertEqual(agent.run(), "cleared")
        skipped = self.events(agent, "reflection_skipped")
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["phase"], "periodic_reflection")
        snap = Memory(self.memory_file).snapshot()
        self.assertEqual([n["text"] for n in snap["knowledge"]], ["Keep rule"])
        self.assertEqual([n["text"] for n in snap["episodes"]], ["Finished cleanly"])

    def test_default_image_size_is_native_and_held_buttons_tracks_previous_action(self):
        self.assertIsNone(parse_args([]).image_size)
        self.assertEqual(parse_args(["--image-size", "192x192"]).image_size, (192, 192))

        model = FakeModel([
            decision(["right", "a"], 2),
            decision([], 1),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(
            model,
            FakeEnvironment(["in_progress", "in_progress", "in_progress", "cleared"]),
            reflect_every=10,
        )
        self.assertEqual(agent.run(), "cleared")
        reqs = [r["user_data"] for r in self.events(agent, "model_request")]
        self.assertEqual(reqs[0]["held_buttons"], [])
        self.assertEqual(reqs[0]["held_frames"], {})
        self.assertEqual(reqs[1]["held_buttons"], ["right", "a"])
        self.assertEqual(reqs[1]["held_frames"], {"right": 2, "a": 2})
        self.assertEqual(reqs[2]["held_buttons"], [])
        self.assertEqual(reqs[2]["held_frames"], {})
        self.assertNotIn("held_buttons", reqs[3])
        self.assertNotIn("held_frames", reqs[3])

    def test_visual_surprise_trigger_and_cooldown(self):
        class SurpriseEnv(FakeEnvironment):
            def __init__(self, frame_values, outcomes):
                super().__init__(outcomes)
                self.frame_values = list(frame_values)
                self.step_idx = 0

            def reset(self):
                self.resets += 1
                self.position = 40
                self.step_idx = 0
                return np.full((8, 8, 3), self.frame_values[0], dtype=np.uint8)

            def step(self, buttons):
                self.executed.append(buttons)
                self.step_idx += 1
                val = self.frame_values[self.step_idx]
                return np.full((8, 8, 3), val, dtype=np.uint8), next(self.outcomes)

        # Frame transitions: 0 -> 240 (surprise!) -> 0 (within cooldown, no surprise) -> 0 (clear)
        env = SurpriseEnv([0, 240, 0, 0], ["in_progress", "in_progress", "cleared"])
        model = FakeModel([
            decision(["right"], 1),
            reflection(working="Surprise seen"),
            decision(["right"], 1),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(
            model,
            env,
            reflect_every=10,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
        )
        self.assertEqual(agent.run(), "cleared")
        reflections = self.events(agent, "reflection")
        self.assertEqual([r["phase"] for r in reflections], ["surprise_reflection", "attempt_end_reflection"])
        reqs = self.events(agent, "model_request")
        # Post-surprise decision (#2) uses adaptive thinking with 3072 max_tokens, #3 returns to fast mode.
        self.assertEqual(reqs[2]["adaptive_reason"], "post_surprise")
        self.assertEqual(reqs[2]["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertEqual(reqs[2]["max_tokens"], 3072)
        self.assertIsNone(reqs[3]["adaptive_reason"])
        self.assertEqual(reqs[3]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(reqs[3]["max_tokens"], 768)

    def test_reflection_includes_high_delta_keyframes_and_clears_after(self):
        class SpikeEnv(FakeEnvironment):
            def __init__(self, outcomes):
                super().__init__(outcomes)
                self.step_idx = 0

            def reset(self):
                self.resets += 1
                self.position = 40
                self.step_idx = 0
                return np.zeros((8, 8, 3), dtype=np.uint8)

            def step(self, buttons):
                self.executed.append(buttons)
                self.step_idx += 1
                # Shift 0 -> 30 on action 1 (pixel_delta ~0.118 < 0.15 so no surprise_reflection,
                # but hist_delta=1.0 gives a high keyframe score at frame 10), then stay near 30.
                val = 30 if self.step_idx <= 30 else 31
                return np.full((8, 8, 3), val, dtype=np.uint8), next(self.outcomes)

        # 4 actions * 10 frames = 40 frames total; periodic_reflection at decision 4 (frame 40).
        # Trailing frames at frame 40 are [16, 28, 40]; keyframe 10 (< 16 - 4) is included too!
        env = SpikeEnv(["in_progress"] * 40 + ["cleared"])
        model = FakeModel([
            decision(["right"], 10),
            decision(["right"], 10),
            decision(["right"], 10),
            decision(["right"], 10),
            reflection(),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(model, env, reflect_every=4)
        self.assertEqual(agent.run(), "cleared")
        reqs = self.events(agent, "model_request")
        periodic_req = [r["user_data"] for r in reqs if r["user_data"]["event"] == "periodic_reflection"][0]
        self.assertEqual(periodic_req["image_frames"], [10, 16, 28, 40])

        # Verify clear_keyframes empties retained keyframes after reflection.
        obs = Observation()
        obs.add_frame(0, np.zeros((8, 8, 3), dtype=np.uint8))
        obs.record_keyframe(10, np.full((8, 8, 3), 30, dtype=np.uint8), ("right",))
        self.assertEqual(len(obs.keyframes), 1)
        obs.clear_keyframes()
        self.assertEqual(obs.keyframes, [])

    def test_adaptive_thinking_triggers_on_stall_recurring_failure_and_falls_back(self):
        class StaticEnv(FakeEnvironment):
            def reset(self):
                self.resets += 1
                self.position = 40
                return np.full((8, 8, 3), 100, dtype=np.uint8)

            def step(self, buttons):
                self.executed.append(buttons)
                return np.full((8, 8, 3), 100, dtype=np.uint8), next(self.outcomes)

        # Two stalled non-release actions (>= 8 frames total) trigger visual_stall on decision 3; empty content triggers fallback.
        env = StaticEnv(["in_progress"] * 8 + ["cleared"])
        model = FakeModel([
            decision(["right"], 4),
            decision(["right"], 4),
            "",  # Adaptive call runs out of tokens / returns empty -> fallback to fast base extra_body
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(
            model,
            env,
            reflect_every=10,
            format_retries=1,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}, "max_tokens": 8192},
        )
        self.assertEqual(agent.run(), "cleared")
        reqs = self.events(agent, "model_request")
        self.assertIsNone(reqs[0]["adaptive_reason"])
        self.assertEqual(reqs[2]["adaptive_reason"], "visual_stall")
        self.assertEqual(reqs[2]["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertEqual(reqs[2]["max_tokens"], 3072)
        self.assertIsNone(reqs[3]["adaptive_reason"])
        self.assertEqual(reqs[3]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(reqs[3]["max_tokens"], 768)

        # Recurring failure zone check + --no-adaptive-thinking flag check.
        self.assertTrue(parse_args([]).adaptive_thinking)
        self.assertFalse(parse_args(["--no-adaptive-thinking"]).adaptive_thinking)

        env2 = StaticEnv(["in_progress"] * 3 + ["failed"] + ["in_progress"] * 3 + ["failed"] + ["in_progress"] * 2 + ["cleared"])
        model2 = FakeModel([
            decision(["right"], 4), reflection(),
            decision(["right"], 4), reflection(),
            decision(["right"], 1),
            decision(["right"], 1),
            decision(["right"], 1),
            reflection(),
        ])
        agent2 = self.make_agent(
            model2,
            env2,
            reflect_every=10,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
            adaptive_thinking=True,
        )
        self.assertEqual(agent2.run(), "cleared")
        att3_reqs = [r for r in self.events(agent2, "model_request") if r["user_data"]["attempt"] == 3 and r["user_data"]["event"] == "decision"]
        self.assertEqual(att3_reqs[0]["adaptive_reason"], "recurring_failure_zone")
        self.assertEqual(att3_reqs[0]["max_tokens"], 3072)

        # Disabled via adaptive_thinking=False
        env3 = StaticEnv(["in_progress"] * 8 + ["cleared"])
        model3 = FakeModel([decision(["right"], 4), decision(["right"], 4), decision(["right"], 1), reflection()])
        agent3 = self.make_agent(
            model3,
            env3,
            reflect_every=10,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
            adaptive_thinking=False,
        )
        self.assertEqual(agent3.run(), "cleared")
        self.assertTrue(all(r["adaptive_reason"] is None for r in self.events(agent3, "model_request")))

    def test_sustained_action_hold_triggers_adaptive_thinking_and_tracks_held_frames(self):
        # FakeEnvironment advances pixel value by 1/frame -> 24f step has pixel_delta ~0.094 (no stall, no surprise).
        env = FakeEnvironment(["in_progress"] * 51 + ["cleared"])
        model = FakeModel([
            decision(["right", "a"], 24),
            decision(["right", "a"], 24),
            decision(["right"], 3),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(
            model,
            env,
            reflect_every=10,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
        )
        self.assertEqual(agent.run(), "cleared")
        reqs = self.events(agent, "model_request")
        self.assertIsNone(reqs[0]["adaptive_reason"])
        self.assertEqual(reqs[0]["user_data"]["held_frames"], {})
        self.assertIsNone(reqs[1]["adaptive_reason"])
        self.assertEqual(reqs[1]["user_data"]["held_frames"], {"right": 24, "a": 24})
        # After 48 consecutive frames holding 'a', decision 3 triggers sustained_action_hold.
        self.assertEqual(reqs[2]["user_data"]["held_frames"], {"right": 48, "a": 48})
        self.assertEqual(reqs[2]["adaptive_reason"], "sustained_action_hold")
        self.assertEqual(reqs[2]["max_tokens"], 3072)
        # Releasing 'a' leaves only directional 'right' held (51f), which does NOT trigger sustained_action_hold.
        self.assertEqual(reqs[3]["user_data"]["held_frames"], {"right": 51})
        self.assertIsNone(reqs[3]["adaptive_reason"])
        self.assertEqual(reqs[3]["max_tokens"], 768)

    def test_legacy_v2_memory_file_migrates_cleanly(self):
        self.memory_file.write_text(json.dumps({
            "episodic": [{"id": "e7", "text": "Died at first pit"}],
            "semantic": [{"id": "s3", "text": "Release jump key before next jump"}],
        }), encoding="utf-8")
        migrated = Memory(self.memory_file)
        snap = migrated.snapshot()
        self.assertEqual(snap["version"], 3)
        self.assertEqual(snap["episodes"][0]["id"], "e7")
        self.assertEqual(snap["episodes"][0]["text"], "Died at first pit")
        self.assertEqual(snap["knowledge"][0]["id"], "k1")
        self.assertEqual(snap["knowledge"][0]["status"], "verified")
        self.assertEqual(migrated.fast_context()["active_context"][0]["id"], "k1")

    def test_slow_loop_multi_round_rpg_clue_retrieval_and_pin_context(self):
        # Populate 25 entries so an early unresolved clue ("Silver key") is outside recent_index.
        store = Memory(self.memory_file)
        ep1 = store.upsert(
            "episodes",
            "Well inspection",
            "Found silver key inside old village well",
            tags=["village", "well"],
        )
        clue = store.upsert(
            "knowledge",
            "Silver key clue",
            "Blacksmith said silver key opens north cavern gate",
            tags=["cavern", "unresolved"],
            status="hypothesis",
            evidence_ids=[ep1["id"]],
        )
        store.pin_context([])
        for idx in range(12):
            store.upsert("knowledge", f"Filler fact {idx}", f"Filler world fact number {idx}")
            store.upsert("episodes", f"Filler event {idx}", f"Walked across field {idx}")

        # Reflection executes 3 rounds: search unresolved clues -> follow evidence_ids -> goal + pin + final reflection.
        model = FakeModel([
            decision(["right"], 1),
            reflection(
                text=None,
                tool_calls=[tool_call("memory_search", tags=["unresolved"], limit=5)],
            ),
            reflection(
                text=None,
                tool_calls=[tool_call("memory_get", ids=[ep1["id"]])],
            ),
            reflection(
                text="Matched silver key clue with north gate and pinned both for execution.",
                working="Walk up to north cavern gate and use silver key",
                tool_calls=[
                    tool_call("goal_update", goals=[
                        {"id": "g1", "title": "Unlock north cavern gate", "status": "active", "notes": "Use silver key"},
                    ]),
                    tool_call("pin_context", ids=[clue["id"], ep1["id"]]),
                ],
            ),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(model, FakeEnvironment(["in_progress", "cleared"]), reflect_every=1)
        self.assertEqual(agent.run(), "cleared")

        tool_events = self.events(agent, "memory_tools")
        self.assertEqual(len(tool_events), 3)
        self.assertEqual(tool_events[0]["calls"][0]["result"][0]["id"], clue["id"])
        self.assertEqual(tool_events[1]["calls"][0]["result"]["entries"][0]["id"], ep1["id"])

        reqs = self.events(agent, "model_request")
        # Round 2 and Round 3 reflection requests carry tool_results; Round 3 also sets final_reflection_round.
        self.assertEqual(len(reqs[2]["user_data"]["tool_results"]), 1)
        self.assertTrue(reqs[3]["user_data"]["final_reflection_round"])
        # Fast decision after reflection receives pinned clue + episode + active goal without the 24 filler items.
        post_dec = reqs[4]["user_data"]["memory"]
        self.assertEqual([c["id"] for c in post_dec["active_context"]], [clue["id"], ep1["id"]])
        self.assertEqual(post_dec["goals"][0]["title"], "Unlock north cavern gate")
        self.assertEqual(post_dec["working"], "Walk up to north cavern gate and use silver key")

    def test_reflection_tool_round_limit_enforces_final_round(self):
        model = FakeModel([
            decision(["right"], 1),
            reflection(text=None, tool_calls=[tool_call("memory_search", query="anything")]),
            reflection(text=None, tool_calls=[tool_call("memory_search", query="anything")]),
            # Round 3 with reflection=None must fail validation and trigger retry with format_error.
            reflection(text=None, tool_calls=[tool_call("memory_search", query="anything")]),
            reflection(text="Final reflection after retry"),
        ])
        agent = self.make_agent(model, FakeEnvironment(["cleared"]), format_retries=1)
        self.assertEqual(agent.run(), "cleared")
        resps = self.events(agent, "model_response")
        self.assertEqual([r["status"] for r in resps], ["accepted", "accepted", "accepted", "invalid", "accepted"])
        reqs = self.events(agent, "model_request")
        self.assertTrue(reqs[3]["user_data"]["final_reflection_round"])
        self.assertIn("format_error", reqs[4]["user_data"])

    def test_stdout_reports_thinking_state_and_reflection_triggers(self):
        self.assertEqual(detect_thinking_state({"thinking": {"type": "disabled"}}), "off")
        self.assertEqual(detect_thinking_state({"thinking": {"type": "enabled"}}), "on")
        self.assertEqual(detect_thinking_state({"enable_thinking": True}), "on")
        self.assertEqual(detect_thinking_state({"chat_template_kwargs": {"enable_thinking": False}}), "off")
        self.assertEqual(detect_thinking_state({"reasoning_effort": "medium"}), "on")
        self.assertEqual(detect_thinking_state({"reasoning_effort": "none"}), "off")
        self.assertEqual(detect_thinking_state({}), "default")
        self.assertEqual(
            format_thinking_status({"thinking": {"type": "enabled"}}, adaptive_reason="post_surprise"),
            "thinking=on (adaptive:post_surprise)",
        )
        self.assertEqual(
            format_thinking_status({}, adaptive_reason="visual_stall"),
            "thinking=adaptive(visual_stall)",
        )

        class SurpriseEnv(FakeEnvironment):
            def __init__(self, frame_values, outcomes):
                super().__init__(outcomes)
                self.frame_values = list(frame_values)
                self.step_idx = 0

            def reset(self):
                self.resets += 1
                self.position = 40
                self.step_idx = 0
                return np.full((8, 8, 3), self.frame_values[0], dtype=np.uint8)

            def step(self, buttons):
                self.executed.append(buttons)
                self.step_idx += 1
                val = self.frame_values[self.step_idx]
                return np.full((8, 8, 3), val, dtype=np.uint8), next(self.outcomes)

        env = SurpriseEnv([0, 240, 240], ["in_progress", "cleared"])
        model = FakeModel([
            decision(["right"], 1),
            reflection(text=None, tool_calls=[tool_call("memory_search", query="room")]),
            reflection(
                text="Entered a new room",
                working="Explore new room",
                tool_calls=[tool_call("memory_upsert", category="episodes", title="Room shift", text="Saw surprise")],
            ),
            decision(["right"], 1),
            reflection(text="Cleared after surprise"),
        ])
        agent = self.make_agent(
            model,
            env,
            reflect_every=10,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
            adaptive_thinking=True,
        )
        buf = StringIO()
        with redirect_stdout(buf):
            self.assertEqual(agent.run(), "cleared")
        out = buf.getvalue()
        self.assertIn("#0001 call=1 right 1/1 frames | total=1 | in_progress | thinking=off |", out)
        self.assertIn("[reflection] triggered: surprise_reflection (frame=1, outcome=in_progress, thinking=on", out)
        self.assertIn("[reflection] round 1/3 call=2 tools=[memory_search]", out)
        self.assertIn("[reflection] surprise_reflection recorded (call=3, rounds=2, tools=[memory_search, memory_upsert], thinking=on,", out)
        self.assertIn("[decision] call=4 thinking=on (adaptive:post_surprise) | waiting...", out)
        self.assertIn("#0002 call=4 right 1/1 frames | total=2 | cleared | thinking=on (adaptive:post_surprise) |", out)
        self.assertIn("[reflection] triggered: attempt_end_reflection (frame=2, outcome=cleared, thinking=on)", out)
        self.assertIn("[reflection] attempt_end_reflection recorded (call=5, rounds=1, thinking=on,", out)

    def test_flat_and_stringified_tool_call_arguments_and_stall_cooldown(self):
        mem = Memory(self.memory_file)
        with self.assertRaises(ValueError):
            mem.validate_tool_call({"name": "memory_upsert", "arguments": [1, 2]})
        with self.assertRaises(ValueError):
            mem.validate_tool_call({"name": "memory_upsert"})

        class StaticEnv(FakeEnvironment):
            def reset(self):
                self.resets += 1
                self.position = 100
                return np.full((8, 8, 3), 100, dtype=np.uint8)

            def step(self, buttons):
                self.executed.append(buttons)
                return np.full((8, 8, 3), 100, dtype=np.uint8), next(self.outcomes)

        # Consecutive stalled actions:
        # d1 (dec=0, 4f, fast), d2 (dec=1, 4f, fast, consecutive_stalls=2, stall_frames=8),
        # d3 (dec=2, visual_stall -> adaptive fallback sets _last_adaptive_decision = 3),
        # d4 (dec=3, 3-3=0 < 2 -> fast),
        # d5 (dec=4, 4-3=1 < 2 -> fast),
        # d6 (dec=5, 5-3=2 >= VISUAL_STALL_COOLDOWN -> adaptive visual_stall again!).
        env = StaticEnv(["in_progress"] * 11 + ["cleared"])
        flat_upsert = {
            "name": "memory_upsert",
            "category": "episodes",
            "title": "Flat tool episode",
            "text": "Model emitted arguments directly on tool call object",
        }
        flat_goal = {
            "name": "goal_update",
            "goals": [{"id": "g1", "title": "Goal", "status": "active", "notes": "N" * 300}],
        }
        string_pin = {
            "name": "pin_context",
            "arguments": json.dumps({"ids": ["e1"]}),
        }
        model = FakeModel([
            decision(["right"], 4),
            decision(["right"], 4),
            "",  # d3 adaptive fails empty -> fallback to fast decision
            decision(["right"], 1),
            decision(["right"], 1),  # d4 within stall cooldown -> fast
            decision(["right"], 1),  # d5 within stall cooldown -> fast
            decision(["right"], 1),  # d6 cooldown elapsed -> visual_stall
            reflection(text="Saved flat and stringified tool calls", tool_calls=[flat_upsert, flat_goal, string_pin]),
        ])
        agent = self.make_agent(
            model,
            env,
            reflect_every=10,
            format_retries=1,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
            adaptive_thinking=True,
        )
        self.assertEqual(agent.run(), "cleared")

        resps = self.events(agent, "model_response")
        # Only d3 empty fallback is invalid; the reflection with flat & stringified tool calls succeeded in 1 shot.
        self.assertEqual(
            [r["status"] for r in resps],
            ["accepted", "accepted", "invalid", "accepted", "accepted", "accepted", "accepted", "accepted"],
        )

        reqs = self.events(agent, "model_request")
        decision_adaptive = [r["adaptive_reason"] for r in reqs if r["user_data"]["event"] == "decision"]
        self.assertEqual(decision_adaptive, [None, None, "visual_stall", None, None, None, "visual_stall"])

        snap = agent.memory.snapshot()
        self.assertEqual(snap["episodes"][0]["title"], "Flat tool episode")
        self.assertEqual(len(snap["goals"][0]["notes"]), 240)
        self.assertEqual(snap["pinned_ids"], ["e1"])

    def test_multiscale_decision_offsets_adapt_to_action_duration(self):
        obs = Observation()
        self.assertEqual(obs.decision_offsets(1), (0,))
        self.assertEqual(obs.decision_offsets(2), (12, 0))
        self.assertEqual(obs.decision_offsets(3), (16, 6, 0))

        for frames, exp2, exp3 in ((4, (12, 0), (16, 6, 0)), (12, (12, 0), (16, 6, 0)),
                                   (20, (20, 0), (20, 6, 0)), (24, (24, 0), (24, 8, 0))):
            obs.add_action({
                "start_frame": 0,
                "selected": {"buttons": ["right"], "frames": frames},
                "executed": {"frames": frames},
                "outcome": "in_progress",
            })
            self.assertEqual(obs.decision_offsets(1), (0,))
            self.assertEqual(obs.decision_offsets(2), exp2)
            self.assertEqual(obs.decision_offsets(3), exp3)

    def test_visual_scene_signature_and_dynamic_scene_recall(self):
        # Structured gradient + landmark patterns at native-like spatial layout.
        scene_a = np.zeros((24, 32, 3), dtype=np.uint8)
        scene_a[:, :16, 0] = 220
        scene_a[4:12, 18:26, 1] = 240
        scene_a[16:, :, 2] = 180
        # Shifted horizontally by 2 pixels (still matches same landmark).
        scene_a_shifted = np.roll(scene_a, 2, axis=1)
        scene_b = np.zeros((24, 32, 3), dtype=np.uint8)
        scene_b[2:18, 2:10, 2] = 230
        scene_b[:, 20:, 1] = 210
        solid_dark = np.full((24, 32, 3), 20, dtype=np.uint8)
        solid_bright = np.full((24, 32, 3), 230, dtype=np.uint8)

        sig_a = encode_scene_signature(scene_a)
        sig_a_shift = encode_scene_signature(scene_a_shifted)
        sig_b = encode_scene_signature(scene_b)
        self.assertGreater(scene_signature_similarity(sig_a, sig_a_shift), 0.90)
        self.assertLess(scene_signature_similarity(sig_a, sig_b), 0.60)
        self.assertLess(
            scene_signature_similarity(encode_scene_signature(solid_dark), encode_scene_signature(solid_bright)),
            0.30,
        )

        # Remote update preserves original location sig; raw scene_sigs never leak into public views.
        mem = Memory(self.memory_file)
        saved_a = mem.upsert(
            "skills",
            "Scene A trick",
            "Jump early before Goomba at landmark A",
            status="verified",
            scene_sigs=[sig_a],
        )
        mem.upsert(
            "skills",
            "Scene A trick",
            "Jump 2 blocks early before Goomba at landmark A",
            status="verified",
            entry_id=saved_a["id"],
            scene_sigs=[sig_b],
        )
        self.assertNotIn("scene_sigs", saved_a["entry"])
        self.assertNotIn("scene_sigs", mem.get([saved_a["id"]])["entries"][0])
        self.assertNotIn("scene_sigs", mem.fast_context()["active_context"][0])
        self.assertNotIn("scene_sigs", mem.slow_context()["active_context"][0])
        self.assertNotIn("scene_sigs", mem.snapshot()["skills"][0])
        # Reload from disk and verify Scene A recalls s1 while Scene B does not.
        reloaded = Memory(self.memory_file)
        self.assertEqual([r["id"] for r in reloaded.recall_by_scene(sig_a_shift)], [saved_a["id"]])
        self.assertEqual(reloaded.recall_by_scene(sig_b), [])

        # End-to-end Agent run:
        # Attempt 1 visits Scene A (failed -> saves k1 for Scene A, plus contradicted k2) then
        # Attempt 2 visits Scene B (cleared -> pins s1 ONLY for Scene B, evicting Scene A from pinned_ids) ->
        # Attempt 3 resets to Scene A: scene_recall must dynamically recall k1 (not contradicted k2)!
        class SceneEnv(FakeEnvironment):
            def __init__(self, script):
                self.script = list(script)
                self.idx = 0
                self.resets = 0
                self.executed = []
                self.order = []

            def reset(self):
                self.resets += 1
                self.position = 100
                img, _ = self.script[self.idx]
                self.idx += 1
                return img

            def step(self, buttons):
                self.executed.append(buttons)
                self.position += 1
                img, outcome = self.script[self.idx]
                self.idx += 1
                return img, outcome

        env = SceneEnv([
            (scene_a, "in_progress"),  # Att 1 reset: Scene A
            (scene_a, "failed"),       # Att 1 step 1: failed at Scene A
            (scene_b, "in_progress"),  # Att 2 reset: Scene B
            (scene_b, "failed"),       # Att 2 step 1: failed at Scene B (does not exit run)
            (scene_a_shifted, "in_progress"),  # Att 3 reset: returns to shifted Scene A!
            (scene_a_shifted, "cleared"),      # Att 3 step 1: cleared at Scene A
        ])
        model = FakeModel([
            decision(["right"], 1),
            reflection(
                text="Learned Scene A rule; contradicted old myth",
                tool_calls=[
                    tool_call("memory_upsert", category="knowledge", title="Landmark A hazard",
                              text="Hop early at red wall", status="verified"),
                    tool_call("memory_upsert", category="knowledge", title="Bad myth at A",
                              text="Run blindly", status="contradicted"),
                ],
            ),
            decision(["right"], 1),
            reflection(
                text="Pinned Scene B only, replacing pinned Scene A",
                tool_calls=[
                    tool_call("memory_upsert", category="skills", title="Landmark B skill",
                              text="Walk slowly past blue pillar", status="verified"),
                    tool_call("pin_context", ids=["s1"]),
                ],
            ),
            decision(["right", "a"], 1),
            reflection(text="Recalled Scene A rule dynamically and cleared"),
        ])
        agent = self.make_agent(model, env, reflect_every=10, memory_reset=True)
        # Ensure fresh memory without the pre-seed test entries above.
        agent.memory = Memory(self.temp / "scene_agent_mem.json", reset=True)
        buf = StringIO()
        with redirect_stdout(buf):
            self.assertEqual(agent.run(), "cleared")
        out = buf.getvalue()
        self.assertIn("[recall] scene matched: k1(", out)

        reqs = self.events(agent, "model_request")
        # Attempt 3 decision (reqs[4]) only has s1 in active_context, yet dynamically gets k1 in scene_recall!
        att3_dec = reqs[4]["user_data"]
        self.assertEqual([c["id"] for c in att3_dec["memory"]["active_context"]], ["s1"])
        self.assertEqual([c["id"] for c in att3_dec["scene_recall"]], ["k1"])
        # Attempt 3 reflection (reqs[5]) receives scene_matches containing k1 (and NOT contradicted k2).
        att3_ref_mem = reqs[5]["user_data"]["memory"]
        self.assertEqual([m["id"] for m in att3_ref_mem["scene_matches"]], ["k1"])

    def test_model_client_extracts_finish_reason_and_reasoning_content(self):
        client = ModelClient("http://localhost:8080", "test", 1)
        self.addCleanup(client.close)

        cases = [
            (
                {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "still thinking"}}]},
                Reply("", raw_http="{}", finish_reason="length", reasoning_content="still thinking"),
            ),
            (
                {"choices": [{"finish_reason": "length", "message": {"content": None, "reasoning_content": "null content"}}]},
                Reply(None, raw_http="{}", finish_reason="length", reasoning_content="null content"),
            ),
            (
                {"choices": [{"finish_reason": "stop", "message": {"content": "ok", "reasoning": "fallback field"}}]},
                Reply("ok", raw_http="{}", finish_reason="stop", reasoning_content="fallback field"),
            ),
        ]
        for payload, expected in cases:
            mock_response = MagicMock(ok=True, text="{}")
            mock_response.json.return_value = payload
            with patch.object(client.session, "post", return_value=mock_response):
                self.assertEqual(client.request({"a": 1}), expected)

    def test_decision_max_tokens_cli_and_explicit_thinking_baseline(self):
        self.assertEqual(parse_args([]).decision_max_tokens, 768)
        self.assertEqual(parse_args(["--decision-max-tokens", "2048"]).decision_max_tokens, 2048)
        with self.assertRaises(SystemExit):
            parse_args(["--decision-max-tokens", "0"])

        custom_model = FakeModel([decision(["right"], 1), reflection()])
        custom_agent = self.make_agent(
            custom_model,
            FakeEnvironment(["cleared"]),
            decision_max_tokens=2048,
        )
        self.assertEqual(custom_agent.run(), "cleared")
        self.assertEqual(custom_model.bodies[0]["max_tokens"], 2048)

        thinking_model = FakeModel([decision(["right"], 1), reflection()])
        thinking_agent = self.make_agent(
            thinking_model,
            FakeEnvironment(["cleared"]),
            extra_body={"thinking": {"type": "enabled"}},
        )
        self.assertEqual(thinking_agent.run(), "cleared")
        self.assertEqual(thinking_model.bodies[0]["max_tokens"], 3072)

    def test_reasoning_detection_raises_decision_token_floor_across_attempts(self):
        env = FakeEnvironment(["failed", "cleared"])
        model = FakeModel([
            Reply(json.dumps(decision(["right"], 1)), finish_reason="stop", reasoning_content="short thought"),
            reflection(),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(model, env, reflect_every=10)
        buf = StringIO()
        with redirect_stdout(buf):
            self.assertEqual(agent.run(), "cleared")
        self.assertIn("reasoning output detected; raising decision max_tokens to 3072", buf.getvalue())
        self.assertEqual(model.bodies[0]["max_tokens"], 768)
        self.assertEqual(model.bodies[2]["max_tokens"], 3072)

    def test_length_truncation_escalation_for_decision_and_reflection(self):
        env = FakeEnvironment(["in_progress", "cleared"])
        model = FakeModel([
            Reply("", finish_reason="length", reasoning_content="cut at 768"),
            Reply("", finish_reason="length", reasoning_content="cut at 3072"),
            Reply(json.dumps(decision(["right"], 1)), finish_reason="stop", reasoning_content="ok at 6144"),
            decision(["right"], 1),
            Reply("", finish_reason="length", reasoning_content="reflection cut at 8192"),
            Reply(json.dumps(reflection("Recovered after escalation")), finish_reason="stop"),
        ])
        agent = self.make_agent(model, env, reflect_every=10, format_retries=2)
        self.assertEqual(agent.run(), "cleared")

        reqs = self.events(agent, "model_request")
        self.assertEqual([r["max_tokens"] for r in reqs], [768, 3072, 6144, 3072, 8192, 16384])
        self.assertIn("finish_reason=length", reqs[1]["user_data"]["format_error"])
        self.assertIn("finish_reason=length", reqs[2]["user_data"]["format_error"])
        self.assertIn("finish_reason=length", reqs[5]["user_data"]["format_error"])

        resps = self.events(agent, "model_response")
        self.assertEqual([r["finish_reason"] for r in resps], ["length", "length", "stop", None, "length", "stop"])

    def test_adaptive_thinking_truncation_falls_back_without_raising_floor(self):
        class StaticEnv(FakeEnvironment):
            def reset(self):
                self.resets += 1
                self.position = 40
                return np.full((8, 8, 3), 100, dtype=np.uint8)

            def step(self, buttons):
                self.executed.append(buttons)
                return np.full((8, 8, 3), 100, dtype=np.uint8), next(self.outcomes)

        env = StaticEnv(["in_progress"] * 9 + ["cleared"])
        model = FakeModel([
            decision(["right"], 4),
            decision(["right"], 4),
            Reply("", finish_reason="length", reasoning_content="adaptive truncated"),
            decision(["right"], 1),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(
            model,
            env,
            reflect_every=10,
            format_retries=1,
            extra_body={"thinking": {"type": "disabled"}},
            reflection_extra_body={"thinking": {"type": "enabled"}},
        )
        self.assertEqual(agent.run(), "cleared")
        reqs = [r for r in self.events(agent, "model_request") if r["user_data"]["event"] == "decision"]
        self.assertEqual(reqs[2]["adaptive_reason"], "visual_stall")
        self.assertEqual(reqs[2]["max_tokens"], 3072)
        self.assertIsNone(reqs[3]["adaptive_reason"])
        self.assertEqual(reqs[3]["max_tokens"], 768)
        self.assertEqual(reqs[4]["max_tokens"], 768)
        self.assertEqual(agent._decision_token_floor, 0)

    def test_parse_json_object_strips_think_block_with_embedded_braces(self):
        env = FakeEnvironment(["in_progress", "cleared"])
        raw = '<think>Consider {"buttons":["left"],"frames":99} as bad.</think>\n{"buttons":["right"],"frames":2}'
        agent = self.make_agent(FakeModel([raw, reflection()]), env)
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual(env.executed, [("right",), ("right",)])

    def test_local_endpoint_defaults_disable_decision_and_enable_reflection_thinking(self):
        for local_url in (
            "http://localhost:8888/",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:8888/",
            "http://192.168.1.10:8888/",
            "http://gpu-box.local:8888",
        ):
            with self.subTest(local_url=local_url):
                self.assertTrue(is_local_base_url(local_url))

        for remote_url in (
            "https://api.deepseek.com",
            "https://api.openai.com/v1",
            "http://8.8.8.8:8080",
        ):
            with self.subTest(remote_url=remote_url):
                self.assertFalse(is_local_base_url(remote_url))

        local_args = parse_args(["--base-url", "http://localhost:8888/"])
        self.assertEqual(local_args.extra_body, {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(local_args.reflection_extra_body, {"chat_template_kwargs": {"enable_thinking": True}})
        self.assertTrue(local_args.adaptive_thinking)

        local_opt_out = parse_args(["--base-url", "http://localhost:8888/", "--no-adaptive-thinking"])
        self.assertFalse(local_opt_out.adaptive_thinking)

        remote_args = parse_args(["--base-url", "https://api.deepseek.com"])
        self.assertIsNone(remote_args.extra_body)
        self.assertIsNone(remote_args.reflection_extra_body)
        self.assertTrue(remote_args.adaptive_thinking)

        opt_out_args = parse_args(["--base-url", "http://localhost:8888/", "--extra-body", "{}"])
        self.assertEqual(opt_out_args.extra_body, {})
        self.assertIsNone(opt_out_args.reflection_extra_body)
        self.assertTrue(opt_out_args.adaptive_thinking)

        custom_args = parse_args([
            "--base-url", "http://localhost:8888/",
            "--extra-body", '{"seed": 7}',
            "--reflection-extra-body", '{"thinking": {"type": "enabled"}}',
        ])
        self.assertEqual(custom_args.extra_body, {"seed": 7})
        self.assertEqual(custom_args.reflection_extra_body, {"thinking": {"type": "enabled"}})
        self.assertTrue(custom_args.adaptive_thinking)

        model = FakeModel([decision(["right"], 1), reflection()])
        recorder = Recorder(self.temp / "local_runs", PROMPTS, {})
        self.addCleanup(recorder.log.close)
        agent = Agent(
            FakeEnvironment(["cleared"]),
            model,
            Memory(self.memory_file),
            recorder,
            PROMPTS,
            local_args,
        )
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual(model.bodies[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(model.bodies[0]["max_tokens"], 768)
        self.assertEqual(model.bodies[1]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(model.bodies[1]["max_tokens"], 8192)

    def test_visual_stall_ignores_short_taps_and_normal_sprite_motion(self):
        class MotionThenStallEnv(FakeEnvironment):
            def __init__(self, frames, outcomes):
                super().__init__(outcomes)
                self.frames = list(frames)
                self.idx = 0

            def reset(self):
                self.resets += 1
                self.position = 40
                self.idx = 0
                return self.frames[0]

            def step(self, buttons):
                self.executed.append(buttons)
                self.idx += 1
                return self.frames[self.idx], next(self.outcomes)

        base = np.full((24, 32, 3), 100, dtype=np.uint8)
        # Small sprite patch change (~0.0025 pixel_delta, like pre-scroll Mario walking).
        moved1 = base.copy()
        moved1[0:4, 0:6, 0] = 160
        moved2 = base.copy()
        moved2[0:4, 6:12, 0] = 160
        # Script:
        # d1 (1f static) -> d2 (1f static: 2 stalls but only 2f < 8) ->
        # d3 (24f sprite motion: pixel_delta ~0.002 -> resets stall) ->
        # d4 (24f sprite motion: pixel_delta ~0.004 -> no stall) ->
        # d5 (4f static) -> d6 (4f static: 2 stalls and 8f >= 8 -> triggers visual_stall on d7).
        frames = [
            base,
            base,
            base,
            *([moved1] * 24),
            *([moved2] * 24),
            *([moved2] * 4),
            *([moved2] * 4),
            moved2,
        ]
        outcomes = ["in_progress"] * (len(frames) - 2) + ["cleared"]
        model = FakeModel([
            decision(["right"], 1),
            decision(["right"], 1),
            decision(["right"], 24),
            decision(["right"], 24),
            decision(["right"], 4),
            decision(["right"], 4),
            decision(["right"], 1),
            reflection(),
        ])
        agent = self.make_agent(
            model,
            MotionThenStallEnv(frames, outcomes),
            reflect_every=20,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            reflection_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            adaptive_thinking=True,
        )
        self.assertEqual(agent.run(), "cleared")
        dec_reqs = [r for r in self.events(agent, "model_request") if r["user_data"]["event"] == "decision"]
        self.assertEqual(
            [r["adaptive_reason"] for r in dec_reqs],
            [None, None, None, None, None, None, "visual_stall"],
        )

    def test_title_deduplication_contradicted_unpin_and_lru_pin_rotation(self):
        mem = Memory(self.memory_file, reset=True)
        scene = np.zeros((24, 32, 3), dtype=np.uint8)
        scene[:, :16, 0] = 200
        scene[4:16, 16:, 1] = 180
        sig = encode_scene_signature(scene)

        # 1. Normalized title deduplication updates knowledge/skills in place without ID, while episodes stay distinct.
        e1 = mem.upsert("episodes", "Landing Obs 1", "Observed pipe landing.")
        e2 = mem.upsert("episodes", "Landing Obs 2", "Verified release-then-tap.")
        k1 = mem.upsert(
            "knowledge",
            "Short Platform Landing",
            "Stop on pipe edge.",
            status="hypothesis",
            evidence_ids=[e1["id"]],
            scene_sigs=[sig],
        )
        k1_dup = mem.upsert(
            "knowledge",
            "  short   platform landing ",
            "Release 'a' and tap again immediately upon landing.",
            status="verified",
            evidence_ids=[e2["id"]],
        )
        self.assertEqual(k1_dup["action"], "updated")
        self.assertEqual(k1_dup["id"], k1["id"])
        self.assertEqual(len(mem.snapshot()["knowledge"]), 1)
        self.assertEqual(mem.snapshot()["knowledge"][0]["status"], "verified")
        self.assertEqual(mem.snapshot()["knowledge"][0]["evidence_ids"], [e1["id"], e2["id"]])

        s1 = mem.upsert("skills", "Gap Jump", "Hold right before jumping.", status="hypothesis")
        s1_dup = mem.upsert("skills", "gap  jump", "Hold right to build speed, then tap 'a'.", status="verified")
        self.assertEqual(s1_dup["action"], "updated")
        self.assertEqual(s1_dup["id"], s1["id"])
        self.assertEqual(len(mem.snapshot()["skills"]), 1)

        ep_a = mem.upsert("episodes", "Same Attempt Title", "First failure note.")
        ep_b = mem.upsert("episodes", "Same Attempt Title", "Second failure note.")
        self.assertEqual(ep_b["action"], "added")
        self.assertNotEqual(ep_a["id"], ep_b["id"])
        self.assertEqual(len(mem.snapshot()["episodes"]), 4)

        # 2. Contradicted entries are never auto-pinned and unpin when invalidated (even across reload).
        c_new = mem.upsert("knowledge", "Bad Myth", "Standing still beats enemies.", status="contradicted")
        self.assertNotIn(c_new["id"], mem.snapshot()["pinned_ids"])
        # Manually persist a contradicted pinned ID on disk to test _load_v3 filtering too.
        raw_saved = json.loads(self.memory_file.read_text(encoding="utf-8"))
        raw_saved["pinned_ids"].append(c_new["id"])
        self.memory_file.write_text(json.dumps(raw_saved), encoding="utf-8")
        reloaded = Memory(self.memory_file)
        self.assertNotIn(c_new["id"], reloaded.snapshot()["pinned_ids"])

        # Marking an existing pinned entry contradicted unpins it.
        reloaded.upsert("skills", "gap jump", "Hold right to build speed, then tap 'a'.", status="contradicted")
        self.assertNotIn(s1["id"], reloaded.snapshot()["pinned_ids"])

        # 3. Full MAX_PINNED=5 LRU rotation:
        # Currently pinned: [k1 (verified)]. Add 2 hypotheses + 2 verified -> 5 pinned slots filled:
        # [k1 (verified), h1 (hyp), h2 (hyp), k3 (verified), k4 (verified)].
        h1 = reloaded.upsert("knowledge", "Hyp 1", "Hypothesis 1", status="hypothesis")
        h2 = reloaded.upsert("knowledge", "Hyp 2", "Hypothesis 2", status="hypothesis")
        k3 = reloaded.upsert("knowledge", "Verified 3", "Verified rule 3", status="verified")
        k4 = reloaded.upsert("knowledge", "Verified 4", "Verified rule 4", status="verified")
        self.assertEqual(reloaded.snapshot()["pinned_ids"], [k1["id"], h1["id"], h2["id"], k3["id"], k4["id"]])

        # Adding a 6th hypothesis does NOT evict anything.
        h3 = reloaded.upsert("knowledge", "Hyp 3", "Hypothesis 3", status="hypothesis")
        self.assertEqual(reloaded.snapshot()["pinned_ids"], [k1["id"], h1["id"], h2["id"], k3["id"], k4["id"]])
        self.assertNotIn(h3["id"], reloaded.snapshot()["pinned_ids"])

        # Adding a new verified entry evicts oldest hypothesis (h1) first!
        k5 = reloaded.upsert("knowledge", "Verified 5", "Verified rule 5", status="verified")
        self.assertEqual(reloaded.snapshot()["pinned_ids"], [k1["id"], h2["id"], k3["id"], k4["id"], k5["id"]])

        # Adding another verified entry evicts remaining hypothesis (h2).
        s2 = reloaded.upsert("skills", "Skill 2", "Verified skill 2", status="verified")
        self.assertEqual(reloaded.snapshot()["pinned_ids"], [k1["id"], k3["id"], k4["id"], k5["id"], s2["id"]])

        # Refreshing k1 promotes it to MRU so k3 (oldest unrefreshed verified) is evicted next,
        # while k3 remains stored and recallable if scene-matched (and k1 stays recallable when unpinned later).
        reloaded.upsert(
            "knowledge",
            "Short Platform Landing",
            "Release 'a' and tap again immediately upon landing.",
            status="verified",
        )
        self.assertEqual(reloaded.snapshot()["pinned_ids"], [k3["id"], k4["id"], k5["id"], s2["id"], k1["id"]])
        k6 = reloaded.upsert("knowledge", "Verified 6", "Verified rule 6", status="verified")
        self.assertEqual(reloaded.snapshot()["pinned_ids"], [k4["id"], k5["id"], s2["id"], k1["id"], k6["id"]])
        self.assertIn(k3["id"], [e["id"] for e in reloaded.snapshot()["knowledge"]])

        # Evict k1 too by rotating 4 more verified entries, then verify k1 is still recalled by scene!
        for idx in range(7, 11):
            reloaded.upsert("knowledge", f"Verified {idx}", f"Verified rule {idx}", status="verified")
        self.assertNotIn(k1["id"], reloaded.snapshot()["pinned_ids"])
        recalled_ids = [item["id"] for item in reloaded.recall_by_scene(sig, exclude_ids=reloaded.pinned_ids)]
        self.assertIn(k1["id"], recalled_ids)

    def test_evidence_ids_validation_and_pruning(self):
        mem = Memory(self.memory_file, reset=True)
        e1 = mem.upsert("episodes", "Episode One", "Observed coin block.")
        e2 = mem.upsert("episodes", "Episode Two", "Observed mushroom pop.")

        # Nonexistent IDs (such as raw frame numbers) are dropped while existing IDs are kept.
        k1 = mem.upsert(
            "knowledge",
            "Block Rule",
            "Hit question block from below.",
            evidence_ids=["439", e1["id"], "284", e2["id"]],
        )
        self.assertEqual(k1["entry"]["evidence_ids"], [e1["id"], e2["id"]])

        # Updating an entry strips self-references and unknown IDs while preserving valid ones.
        k1_upd = mem.upsert(
            "knowledge",
            "Block Rule",
            "Hit question block from below to spawn reward.",
            entry_id=k1["id"],
            evidence_ids=[k1["id"], "999", e2["id"]],
        )
        self.assertEqual(k1_upd["entry"]["evidence_ids"], [e1["id"], e2["id"]])

        # Deleting a referenced episode prunes it from referencing entries' evidence_ids.
        mem.delete(e1["id"])
        self.assertEqual(mem.snapshot()["knowledge"][0]["evidence_ids"], [e2["id"]])

        # Category eviction prunes evicted episode IDs from referencing entries.
        with patch("game_harness.memory.MAX_ENTRIES_PER_CATEGORY", 2):
            e3 = mem.upsert("episodes", "Episode Three", "Entered pipe.")
            e4 = mem.upsert("episodes", "Episode Four", "Cleared pit.")
        remaining_ep_ids = [item["id"] for item in mem.snapshot()["episodes"]]
        self.assertEqual(remaining_ep_ids, [e3["id"], e4["id"]])
        self.assertEqual(mem.snapshot()["knowledge"][0]["evidence_ids"], [])

        # Loading v3 JSON with legacy frame numbers and self-references cleans them up on load.
        raw_saved = json.loads(self.memory_file.read_text(encoding="utf-8"))
        raw_saved["knowledge"][0]["evidence_ids"] = ["439", k1["id"], e3["id"], "116"]
        raw_saved["episodes"][0]["evidence_ids"] = [e3["id"], "79"]
        self.memory_file.write_text(json.dumps(raw_saved), encoding="utf-8")

        reloaded = Memory(self.memory_file)
        snap = reloaded.snapshot()
        self.assertEqual(snap["knowledge"][0]["evidence_ids"], [e3["id"]])
        self.assertEqual(snap["episodes"][0]["evidence_ids"], [])

    def test_memory_strips_absolute_frame_references_and_keeps_hold_durations(self):
        self.assertIn("Never include absolute frame numbers", PROMPTS["reflection"])

        mem = Memory(self.memory_file, reset=True)
        k1 = mem.upsert(
            "knowledge",
            "Failed Stomp Execution at Frame 160",
            "In Attempt 3 (Attempt 3, Frame 160), Mario vanished (Frame 656). "
            "Around Frame 883-929, hitting a block spawned a mushroom (Frames 649-661). "
            "Lower platform (Frame 1071+) had a Goomba that vanished after Frame 284 while Mario approached.",
            tags=["combat", "frame_160", "frame284", "frames-86-152"],
            status="verified",
        )
        self.assertEqual(k1["entry"]["title"], "Failed Stomp Execution")
        self.assertEqual(
            k1["entry"]["text"],
            "In Attempt 3 (Attempt 3), Mario vanished. "
            "hitting a block spawned a mushroom. "
            "Lower platform had a Goomba that vanished while Mario approached.",
        )
        self.assertEqual(k1["entry"]["tags"], ["combat"])

        # Relative hold durations must remain intact.
        s1 = mem.upsert(
            "skills",
            "Hill Stomp Timing",
            "Release 'a' 1-2 frames before reaching a hill, then hold 'a' for 12 frames at Frame 482.",
            status="verified",
        )
        self.assertEqual(
            s1["entry"]["text"],
            "Release 'a' 1-2 frames before reaching a hill, then hold 'a' for 12 frames.",
        )

        # Goals and working scratchpad also strip absolute frame numbers while keeping hold durations.
        goals_out = mem.update_goals([
            {
                "id": "g1",
                "title": "Jump past pipe at Frame 405",
                "status": "active",
                "parent_id": None,
                "notes": "Hold 'a' for 16 frames after Frame 390.",
            }
        ])
        self.assertEqual(goals_out["goals"][0]["title"], "Jump past pipe")
        self.assertEqual(goals_out["goals"][0]["notes"], "Hold 'a' for 16 frames.")

        working_out = mem.set_working("Release 'a' for 2 frames before pipe (Frame 439).")
        self.assertEqual(working_out, "Release 'a' for 2 frames before pipe.")

        # Legacy v3 memory files on disk with Frame numbers are scrubbed on load.
        raw_saved = json.loads(self.memory_file.read_text(encoding="utf-8"))
        raw_saved["episodes"].append({
            "id": "e9",
            "title": "Pipe Landing at Frame 439",
            "text": "Attempt 12 (Frame 439): Landed on second green pipe safely.",
            "tags": ["pipe", "frame_439"],
            "status": "verified",
            "evidence_ids": [],
        })
        self.memory_file.write_text(json.dumps(raw_saved), encoding="utf-8")

        reloaded = Memory(self.memory_file)
        ep = reloaded.snapshot()["episodes"][-1]
        self.assertEqual(ep["title"], "Pipe Landing")
        self.assertEqual(ep["text"], "Attempt 12: Landed on second green pipe safely.")
        self.assertEqual(ep["tags"], ["pipe"])


if __name__ == "__main__":
    unittest.main()
