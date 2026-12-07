class ReflectionSchedule:
    def __init__(self, every, surprise_cooldown=4):
        self.every = every
        self.surprise_cooldown = surprise_cooldown
        self._milestone_triggered = False
        self._last_surprise_decision = -surprise_cooldown

    def reset_attempt(self):
        self._milestone_triggered = False
        self._last_surprise_decision = -self.surprise_cooldown

    def after_action(
        self,
        decisions,
        outcome,
        frames=0,
        best_prior_frames=0,
        completed_attempts=0,
        visual_surprise=False,
    ):
        if outcome != "in_progress":
            return "attempt_end_reflection"
        if visual_surprise and (decisions - self._last_surprise_decision) >= self.surprise_cooldown:
            self._last_surprise_decision = decisions
            return "surprise_reflection"
        if (
            not self._milestone_triggered
            and completed_attempts >= 2
            and best_prior_frames > 0
            and frames >= max(best_prior_frames + 60, int(best_prior_frames * 1.5))
        ):
            self._milestone_triggered = True
            return "milestone_reflection"
        if decisions % self.every == 0:
            return "periodic_reflection"
        return None
