import base64
from collections import deque
from io import BytesIO

from PIL import Image


class Observation:
    # Frame offsets are fixed for every game and do not depend on the image contents.
    def __init__(self, image_size=None, max_actions=12, keep_actions=6):
        self.image_size = image_size
        self.max_actions = max_actions
        self.keep_actions = keep_actions
        self.frames = deque(maxlen=25)
        self.actions = []
        self.all_actions = []
        self._png_cache = {}

    def add_frame(self, index, frame):
        if len(self.frames) == self.frames.maxlen:
            evicted_index, _ = self.frames[0]
            self._png_cache.pop(evicted_index, None)
        self._png_cache.pop(index, None)
        self.frames.append((index, frame.copy()))

    def add_action(self, entry):
        self.all_actions.append(entry)
        self.actions.append(entry)
        # Drop old records in chunks so the prefix remains stable across steps for KV caching.
        if len(self.actions) > self.max_actions:
            del self.actions[:len(self.actions) - self.keep_actions]

    def recent_actions(self):
        return [
            [entry["start_frame"], entry["selected"]["buttons"], entry["selected"]["frames"],
             entry["executed"]["frames"], entry["outcome"]]
            for entry in self.actions
        ]

    def held_buttons(self):
        if not self.all_actions:
            return []
        return list(self.all_actions[-1]["executed"]["buttons"])

    def attempt_actions(self, max_entries=40):
        merged = []
        for entry in self.all_actions:
            buttons = entry["selected"]["buttons"]
            executed = entry["executed"]["frames"]
            outcome = entry["outcome"]
            if (
                merged
                and merged[-1][3] == "in_progress"
                and outcome == "in_progress"
                and merged[-1][1] == buttons
            ):
                merged[-1][2] += executed
            else:
                merged.append([entry["start_frame"], list(buttons), executed, outcome])
        if len(merged) > max_entries:
            head = max_entries // 2
            tail = max_entries - head
            return [*merged[:head], ["...", len(merged) - max_entries], *merged[-tail:]]
        return merged

    def _encode_frame(self, index, frame):
        cached = self._png_cache.get(index)
        if cached is not None:
            return cached
        img = Image.fromarray(frame)
        if self.image_size is not None:
            width, height = self.image_size
            if img.width > width or img.height > height:
                img = img.resize((width, height), Image.Resampling.NEAREST)
        with BytesIO() as png:
            img.save(png, format="PNG", compress_level=1)
            png_bytes = png.getvalue()
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        encoded = (png_bytes, data_url)
        self._png_cache[index] = encoded
        return encoded

    def sample_encoded(self, offsets):
        samples = {}
        for offset in offsets:
            index, frame = self.frames[max(0, len(self.frames) - 1 - offset)]
            if index not in samples:
                png_bytes, data_url = self._encode_frame(index, frame)
                samples[index] = (index, png_bytes, data_url)
        return list(samples.values())

    def sample(self, offsets):
        return [(index, png_bytes) for index, png_bytes, _ in self.sample_encoded(offsets)]
