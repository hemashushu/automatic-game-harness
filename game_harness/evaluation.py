class Evaluation:
    def __init__(self, buttons=()):
        self.attempts = []
        self.calls = 0
        self.latency_ms = 0.0
        self.button_counts = {button: 0 for button in buttons}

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

    def record_action(self, buttons):
        for button in buttons:
            self.button_counts[button] = self.button_counts.get(button, 0) + 1

    def completed_prior(self):
        return [
            attempt for attempt in self.attempts[:-1]
            if attempt["outcome"] in ("cleared", "failed", "truncated")
        ]

    def best_prior_frames(self):
        return max((attempt["frames"] for attempt in self.completed_prior()), default=0)

    def near_recurring_failure_frame(self, current_frame, lookahead=36, trail=12, min_failures=2):
        failed_frames = [
            attempt["frames"]
            for attempt in self.attempts[:-1]
            if attempt["outcome"] == "failed" and attempt["frames"] > 0
        ]
        hits = sum(
            1
            for death_frame in failed_frames
            if (death_frame - lookahead) <= current_frame <= (death_frame + trail)
        )
        return hits >= min_failures

    def attempt_history(self, limit=5):
        prior = self.completed_prior()
        recent = prior[-limit:]
        best = max(prior, key=lambda attempt: attempt["frames"], default=None)
        selected = []
        if best is not None and best not in recent:
            selected.append(best)
        selected.extend(recent)
        return {
            "completed_attempts": len(prior),
            "best_prior_frames": best["frames"] if best is not None else 0,
            "recent": [
                [item["attempt"], item["frames"], item["decisions"], item["outcome"]]
                for item in selected
            ],
            "button_counts": dict(self.button_counts),
        }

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
