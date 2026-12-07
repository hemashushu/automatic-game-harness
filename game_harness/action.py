from dataclasses import dataclass

MAX_HOLD_FRAMES = 24


@dataclass(frozen=True)
class Action:
    buttons: tuple[str, ...]
    frames: int

    @classmethod
    def parse(cls, data, allowed_buttons):
        buttons = data.get("buttons")
        frames = data.get("frames")
        if not isinstance(buttons, list) or any(
            not isinstance(button, str) or button not in allowed_buttons for button in buttons
        ):
            raise ValueError("buttons must be an array of listed controller buttons")
        if len(set(buttons)) != len(buttons):
            raise ValueError("buttons must not contain duplicates")
        if any(first in buttons and second in buttons for first, second in (
            ("left", "right"), ("up", "down")
        )):
            raise ValueError("buttons must not contain opposing directions")
        if type(frames) is not int or not 1 <= frames <= MAX_HOLD_FRAMES:
            raise ValueError(f"frames must be an integer from 1 to {MAX_HOLD_FRAMES}")
        return cls(tuple(buttons), frames)

    def as_dict(self):
        return {"buttons": list(self.buttons), "frames": self.frames}
