from collections import deque
from io import BytesIO

from PIL import Image


class Observation:
    # Frame offsets are fixed for every game and do not depend on the image contents.
    def __init__(self):
        self.frames = deque(maxlen=25)
        self.actions = deque(maxlen=12)

    def add_frame(self, index, frame):
        self.frames.append((index, frame.copy()))

    def recent_actions(self):
        return [
            [entry["start_frame"], entry["selected"]["buttons"], entry["selected"]["frames"],
             entry["executed"]["frames"], entry["outcome"]]
            for entry in self.actions
        ]

    def sample(self, offsets):
        samples = {}
        for offset in offsets:
            index, frame = self.frames[max(0, len(self.frames) - 1 - offset)]
            if index not in samples:
                with BytesIO() as png:
                    Image.fromarray(frame).save(png, format="PNG")
                    samples[index] = png.getvalue()
        return list(samples.items())
