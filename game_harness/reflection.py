class ReflectionSchedule:
    def __init__(self, every):
        self.every = every

    def after_action(self, decisions, outcome):
        if outcome != "in_progress":
            return "attempt_end_reflection"
        if decisions % self.every == 0:
            return "periodic_reflection"
        return None
