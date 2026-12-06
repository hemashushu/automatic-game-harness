import base64
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import requests

from game_harness.action import Action
from game_harness.agent import Agent
from game_harness.environment import MarioEnvironment
from game_harness.memory import Memory
from game_harness.model import ModelClient, Reply
from game_harness.recorder import Recorder

PROMPT = Path(__file__).resolve().parents[1].joinpath("system_prompt.txt").read_text()


def decision(buttons, frames, working=None):
    return {"buttons": buttons, "frames": frames, "working_memory": working}


def reflection(working=None, episodic=None, semantic=None):
    return {"reflection": "Model reflection", "memory": {
        "working": working, "episodic": episodic, "semantic": semantic,
    }}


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
        self.position = 700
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
        recorder = Recorder(self.temp / "runs", PROMPT, {})
        agent = Agent(env, model, Memory(self.memory_file), recorder, PROMPT, SimpleNamespace(**args))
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
            decision(["a", "left"], 12, "Working observation"),
            reflection("", "Episode from the model", "Lesson from the model"),
            decision([], 1),
            reflection(episodic=""),
        ])
        agent = self.make_agent(model, env)
        self.assertEqual(agent.run(), "cleared")
        self.assertEqual(env.resets, 2)
        self.assertEqual(env.executed, [("a", "left"), ("a", "left"), ()])
        self.assertTrue(all(body["messages"][0]["content"] == PROMPT for body in model.bodies))
        data = [json.loads(body["messages"][1]["content"][0]["text"]) for body in model.bodies]
        self.assertIn("format_error", data[1])
        self.assertEqual(data[2]["event"], "attempt_end_reflection")
        self.assertEqual(data[2]["outcome"], "failed")
        self.assertEqual(data[2]["recent_actions"], [[0, ["a", "left"], 12, 2, "failed"]])
        self.assertEqual(data[3]["frame"], 0)
        self.assertEqual(data[3]["memory"]["episodic"], "Episode from the model")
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
            self.assertEqual(request["prompt_sha256"], sha256(PROMPT.encode()).hexdigest())
            for image, part in zip(request["images"], body["messages"][1]["content"][1:], strict=True):
                png = (agent.recorder.path / image["png"]).read_bytes()
                self.assertEqual(Path(image["png"]).stem, sha256(png).hexdigest())
                prefix, encoded = part["image_url"]["url"].split(",", 1)
                self.assertEqual(prefix, "data:image/png;base64")
                self.assertEqual(base64.b64decode(encoded, validate=True), png)
        summary = agent.evaluation.summary()
        self.assertEqual((summary["attempts"], summary["game_frames"], summary["clear_rate"]), (2, 3, 0.5))
        self.assertEqual(summary["inference_calls"], 5)
        self.assertEqual(Memory(self.memory_file).snapshot(), {
            "working": "", "episodic": "", "semantic": "Lesson from the model",
        })

        restarted = FakeModel([decision([], 1), reflection()])
        second = self.make_agent(restarted, FakeEnvironment(["failed"]), max_attempts=1)
        self.assertEqual(second.run(), "attempt_budget_exhausted")
        first_input = json.loads(restarted.bodies[0]["messages"][1]["content"][0]["text"])
        self.assertEqual(first_input["memory"]["semantic"], "Lesson from the model")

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
        model = FakeModel([decision([], 30), decision(["right"], 1), reflection()])
        agent = self.make_agent(model, FakeEnvironment(["in_progress"] * 31),
                                max_decisions=2, observation_frames=2)
        self.assertEqual(agent.run(), "budget_exhausted")
        requests = self.events(agent, "model_request")
        self.assertEqual([r["user_data"]["image_frames"] for r in requests],
                         [[0], [22, 30], [7, 19, 31]])
        self.assertEqual(requests[1]["user_data"]["recent_actions"], [[0, [], 30, 30, "in_progress"]])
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
        agent = self.make_agent(FakeModel([decision(["a"], 0), decision(["a"], 61)]),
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
                    result = decision(["right"], 60)
                else:
                    result = reflection(episodic="The attempt ended")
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
        self.assertEqual(starts[1]["user_data"]["memory"]["episodic"], "The attempt ended")

    def test_model_wait_pumps_the_live_display(self):
        model = ModelClient("http://localhost:8080", "test", 1)
        presented = []

        def post(_):
            sleep(0.12)
            return Reply("response")

        with patch.object(model, "_post", side_effect=post):
            reply = model.request({}, lambda: presented.append(True))
        self.assertEqual(reply.content, "response")
        self.assertTrue(presented)

    def test_manual_memory_reset(self):
        memory = Memory(self.memory_file)
        memory.update({"semantic": "Persist this", "working": "Only in this process"})
        self.assertEqual(Memory(self.memory_file).snapshot()["working"], "")
        self.assertEqual(Memory(self.memory_file, reset=True).snapshot()["semantic"], "")
        self.assertEqual(Memory(self.memory_file).snapshot()["semantic"], "")

    def test_action_interface_bounds(self):
        self.assertEqual(Action.parse(decision([], 60), ("a", "b")).frames, 60)
        for buttons, frames in [(["a", "a"], 1), (["unknown"], 1), (["a"], True), (["a"], 61)]:
            with self.subTest(buttons=buttons, frames=frames), self.assertRaises(ValueError):
                Action.parse(decision(buttons, frames), ("a", "b"))


if __name__ == "__main__":
    unittest.main()
