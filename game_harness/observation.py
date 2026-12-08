import base64
from collections import deque
from io import BytesIO
import zlib

import numpy as np
from PIL import Image

SURPRISE_HIST_THRESHOLD = 0.25
SURPRISE_PIXEL_THRESHOLD = 0.15
STALL_PIXEL_THRESHOLD = 0.001
MIN_STALL_FRAMES = 8
SCENE_SIG_WIDTH = 16
SCENE_SIG_HEIGHT = 12
SCENE_SIG_MAX_DX = 3


def encode_scene_signature(frame, width=SCENE_SIG_WIDTH, height=SCENE_SIG_HEIGHT):
    """Compress a low-resolution spatial grid signature for pure-visual scene matching."""
    img = Image.fromarray(frame).convert("RGB").resize((width, height), Image.Resampling.BOX)
    raw = np.asarray(img, dtype=np.uint8).tobytes()
    return base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")


def decode_scene_signature(sig, width=SCENE_SIG_WIDTH, height=SCENE_SIG_HEIGHT):
    """Decode a base64+zlib scene signature into a float32 (H, W, 3) array."""
    raw = zlib.decompress(base64.b64decode(sig.encode("ascii")))
    expected = height * width * 3
    if len(raw) != expected:
        raise ValueError(f"expected {expected} scene signature bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).astype(np.float32)


def scene_signature_similarity(sig_a, sig_b, max_dx=SCENE_SIG_MAX_DX):
    """Compute horizontal-shift-tolerant Pearson similarity in [-1, 1] between two signatures."""
    arr_a = decode_scene_signature(sig_a) if isinstance(sig_a, str) else sig_a
    arr_b = decode_scene_signature(sig_b) if isinstance(sig_b, str) else sig_b
    width = arr_a.shape[1]
    shift_limit = max(0, min(int(max_dx), width - 1))
    best = -1.0
    for dx in range(-shift_limit, shift_limit + 1):
        if dx >= 0:
            slice_a = arr_a[:, dx:width, :]
            slice_b = arr_b[:, :width - dx, :]
        else:
            slice_a = arr_a[:, :width + dx, :]
            slice_b = arr_b[:, -dx:width, :]
        vec_a = slice_a.ravel() - slice_a.mean()
        vec_b = slice_b.ravel() - slice_b.mean()
        norm_a = float(np.linalg.norm(vec_a))
        norm_b = float(np.linalg.norm(vec_b))
        if norm_a < 1e-6 and norm_b < 1e-6:
            score = 1.0 - float(np.abs(slice_a - slice_b).mean()) / 255.0
        elif norm_a < 1e-6 or norm_b < 1e-6:
            score = 0.0
        else:
            score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        if score > best:
            best = score
    return best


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
        self._scene_sig_cache = {}
        self.keyframes = []
        self._last_action_frame = None
        self.last_hist_delta = 0.0
        self.last_pixel_delta = 0.0
        self.consecutive_stalls = 0
        self.consecutive_stall_frames = 0

    def add_frame(self, index, frame):
        if len(self.frames) == self.frames.maxlen:
            evicted_index, _ = self.frames[0]
            self._png_cache.pop(evicted_index, None)
            self._scene_sig_cache.pop(evicted_index, None)
        self._png_cache.pop(index, None)
        self._scene_sig_cache.pop(index, None)
        copied = frame.copy()
        if self._last_action_frame is None:
            self._last_action_frame = copied
        self.frames.append((index, copied))

    def record_keyframe(self, index, frame, buttons, executed_frames=1):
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
            self.consecutive_stall_frames += max(1, int(executed_frames))
        else:
            self.consecutive_stalls = 0
            self.consecutive_stall_frames = 0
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

    def decision_offsets(self, observation_frames):
        """Return multi-scale frame offsets scaled to the previous action duration."""
        last_exec = self.all_actions[-1]["executed"]["frames"] if self.all_actions else 0
        if observation_frames == 1:
            return (0,)
        if observation_frames == 2:
            far = max(12, min(24, last_exec))
            return (far, 0)
        far = max(16, min(24, last_exec))
        mid = max(6, far // 3)
        return (far, mid, 0)

    def scene_signature_at(self, offset=0):
        if not self.frames:
            return None
        index, frame = self.frames[max(0, len(self.frames) - 1 - offset)]
        cached = self._scene_sig_cache.get(index)
        if cached is not None:
            return cached
        sig = encode_scene_signature(frame)
        self._scene_sig_cache[index] = sig
        return sig

    def current_scene_signature(self):
        return self.scene_signature_at(0)

    def reflection_scene_signatures(self, approach_offset=24, dedup_similarity=0.97):
        """Return up to two deduplicated visual signatures covering segment entry and end."""
        current_sig = self.scene_signature_at(0)
        if current_sig is None:
            return []
        approach_sig = self.scene_signature_at(approach_offset)
        if approach_sig is None or approach_sig == current_sig:
            return [current_sig]
        if scene_signature_similarity(approach_sig, current_sig, max_dx=1) >= dedup_similarity:
            return [current_sig]
        return [approach_sig, current_sig]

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
