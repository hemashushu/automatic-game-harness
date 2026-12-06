from time import perf_counter, sleep

import gym_super_mario_bros as mario
from nes_py._image_viewer import ImageViewer


class MarioEnvironment:
    # NES controller bit layout. The order in which buttons are listed does not affect the mask.
    BUTTON_BITS = {
        "up": 0x10, "down": 0x20, "left": 0x40, "right": 0x80,
        "a": 0x01, "b": 0x02, "select": 0x04, "start": 0x08,
    }

    def __init__(self, env_id, visible, window_scale, fps):
        self.env_id = env_id
        self.visible = visible
        self.window_scale = window_scale
        self.interval = 1 / fps
        self.env = mario.make(env_id, render_mode="human" if visible else None)
        self.buttons = tuple(self.BUTTON_BITS)

    def reset(self):
        frame, info = self.env.reset()
        self.position = info.get("x_pos")
        if self.visible and self.env.unwrapped.viewer is None:
            height, width = frame.shape[:2]
            viewer = ImageViewer(
                caption=self.env_id, height=height * self.window_scale, width=width * self.window_scale
            )
            self.env.unwrapped.viewer = viewer
            self.present()
            viewer._window.push_handlers(on_close=self.stop)
        self.next_frame = perf_counter()
        return frame

    @staticmethod
    def stop():
        raise KeyboardInterrupt

    def present(self):
        if self.visible:
            self.env.render()

    def pump_events(self):
        if not self.visible:
            return
        viewer = self.env.unwrapped.viewer
        if viewer is not None and viewer.is_open:
            viewer._window.dispatch_events()
        else:
            self.present()

    def resume_timing(self):
        self.next_frame = perf_counter()

    def step(self, buttons):
        if self.visible:
            self.next_frame += self.interval
            delay = self.next_frame - perf_counter()
            if delay > 0:
                sleep(delay)
            else:
                self.next_frame = perf_counter()
        mask = 0
        for button in buttons:
            mask |= self.BUTTON_BITS[button]
        frame, _, terminated, truncated, info = self.env.step(mask)
        self.position = info.get("x_pos")
        if terminated:
            outcome = "cleared" if info.get("clear") or info.get("flag_get") else "failed"
        elif truncated:
            outcome = "truncated"
        else:
            outcome = "in_progress"
        return frame, outcome

    def close(self):
        self.env.close()
