import base64
from collections import deque
from io import BytesIO

import numpy as np
from PIL import Image

SURPRISE_HIST_THRESHOLD = 0.25
SURPRISE_PIXEL_THRESHOLD = 0.15
STALL_PIXEL_THRESHOLD = 0.015


def frame_hist_delta(first, second):
    if first.shape != second.shape:
        return 1.0
    total = float(first.shape[0] * first.shape[1])
    if total == 0:
        return 0.0
    diff = 0.0
    channels = first.shape[2] if first.ndim == 3 else 1
    for channel in range(channels):
        a = first[:, :, channel] if first.ndim == 3 else first
        b = second[:, :, channel] if second.ndim == 3 else second
        ha = np.bincount(a.ravel() >> 4, minlength=16) / total
        hb = np.bincount(b.ravel() >> 4, minlength=16) / total
        diff += float(np.abs(ha - hb).sum())
    return diff / (2.0 * channels)


def frame_pixel_delta(first, second):
    if first.shape != second.shape:
        return 1.0
    return float(np.abs(first.astype(np.int16) - second.astype(np.int16)).mean()) / 255.0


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
        self.keyframes = []
        self._last_action_frame = None
        self.last_hist_delta = 0.0
        self.last_pixel_delta = 0.0
        self.consecutive_stalls = 0

    def add_frame(self, index, frame):
        if len(self.frames) == self.frames.maxlen:
            evicted_index, _ = self.frames[0]
            self._png_cache.pop(evicted_index, None)
        self._png_cache.pop(index, None)
        copied = frame.copy()
        if self._last_action_frame is None:
            self._last_action_frame = copied
        self.frames.append((index, copied))

    def record_keyframe(self, index, frame, buttons):
        copied = frame.copy()
        if self._last_action_frame is not None:
            hist_delta = frame_hist_delta(self._last_action_frame, copied)
            pixel_delta = frame_pixel_delta(self._last_action_frame, copied)
        else:
            hist_delta = 0.0
            pixel_delta = 0.0
        self.last_hist_delta = hist_delta
        self.last_pixel_delta = pixel_delta
        self._last_action_frame = copied
        if buttons and pixel_delta < STALL_PIXEL_THRESHOLD:
            self.consecutive_stalls += 1
        else:
            self.consecutive_stalls = 0
        self.keyframes.append({
            "frame": index,
            "image": copied,
            "hist_delta": hist_delta,
            "pixel_delta": pixel_delta,
            "score": hist_delta * 2.0 + pixel_delta,
        })
        if len(self.keyframes) > 40:
            del self.keyframes[:len(self.keyframes) - 40]

    def is_visual_surprise(
        self,
        hist_threshold=SURPRISE_HIST_THRESHOLD,
        pixel_threshold=SURPRISE_PIXEL_THRESHOLD,
    ):
        return self.last_hist_delta >= hist_threshold and self.last_pixel_delta >= pixel_threshold

    def clear_keyframes(self):
        self.keyframes.clear()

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

    def held_frames(self):
        if not self.all_actions:
            return {}
        current = list(self.all_actions[-1]["executed"]["buttons"])
        if not current:
            return {}
        totals = {}
        for button in current:
            frames = 0
            for entry in reversed(self.all_actions):
                if button in entry["executed"]["buttons"]:
                    frames += entry["executed"]["frames"]
                else:
                    break
            totals[button] = frames
        return totals

    def attempt_actions(self, max_entries=40):
        merged = []
        for entry in self.all_actions:
            buttons = entry["selected"]["buttons"]
            executed = entry["executed"]["frames"]
            outcome = entry["outcome"]
            if (
                merged
                and merged[-1][4] == "in_progress"
                and outcome == "in_progress"
                and merged[-1][1] == buttons
            ):
                merged[-1][2] += executed
                merged[-1][3] += 1
            else:
                merged.append([entry["start_frame"], list(buttons), executed, 1, outcome])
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

    def sample_reflection_encoded(self, trailing_offsets=(24, 12, 0), max_keyframes=2):
        trailing = self.sample_encoded(trailing_offsets)
        if not trailing or max_keyframes <= 0:
            return trailing
        oldest_trailing = trailing[0][0]
        candidates = [
            kf for kf in self.keyframes
            if kf["frame"] < oldest_trailing - 4 and kf["score"] > 0
        ]
        if not candidates:
            return trailing
        candidates.sort(key=lambda kf: (kf["score"], kf["frame"]), reverse=True)
        merged = {index: (index, png_bytes, data_url) for index, png_bytes, data_url in trailing}
        added = 0
        for kf in candidates:
            frame_idx = kf["frame"]
            if frame_idx in merged:
                continue
            png_bytes, data_url = self._encode_frame(frame_idx, kf["image"])
            merged[frame_idx] = (frame_idx, png_bytes, data_url)
            added += 1
            if added >= max_keyframes:
                break
        return sorted(merged.values(), key=lambda item: item[0])

    def sample(self, offsets):
        return [(index, png_bytes) for index, png_bytes, _ in self.sample_encoded(offsets)]
