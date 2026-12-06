class Evaluation:
    def __init__(self):
        self.attempts = []
        self.calls = 0
        self.latency_ms = 0.0

    def start(self, position):
        self.attempts.append({
            "attempt": len(self.attempts) + 1, "frames": 0, "decisions": 0, "outcome": "in_progress",
            "start_x": position, "furthest_x": position, "forward_distance": 0,
        })

    @property
    def current(self):
        return self.attempts[-1]

    def step(self, position):
        self.current["frames"] += 1
        start = self.current["start_x"]
        if position is not None and start is not None:
            best = max(self.current["furthest_x"], position)
            self.current["furthest_x"] = best
            self.current["forward_distance"] = best - start

    def model_call(self, latency):
        self.calls += 1
        self.latency_ms += latency

    def summary(self):
        clears = sum(attempt["outcome"] == "cleared" for attempt in self.attempts)
        completed = sum(attempt["outcome"] in ("cleared", "failed", "truncated") for attempt in self.attempts)
        return {
            "attempts": len(self.attempts),
            "completed_attempts": completed,
            "clears": clears,
            "clear_rate": clears / completed if completed else None,
            "game_frames": sum(attempt["frames"] for attempt in self.attempts),
            "best_forward_distance": max((attempt["forward_distance"] for attempt in self.attempts), default=0),
            "inference_calls": self.calls,
            "average_inference_ms": self.latency_ms / self.calls if self.calls else None,
            "by_attempt": self.attempts,
        }
