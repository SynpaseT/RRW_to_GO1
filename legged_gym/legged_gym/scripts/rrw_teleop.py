"""Terminal controls for the Isaac Gym RRW policy preview."""

import curses
import math
import time


class TerminalTeleop:
    keys = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1),
            "q": (2, 1), "e": (2, -1)}
    limits = (0.6, 0.3, 0.5)
    stand_seconds = 2.0

    def __init__(self, screen, velocity_mode=False, still_threshold=0.08):
        self.screen = screen
        self.velocity_mode = bool(velocity_mode)
        self.still_threshold = float(still_threshold)
        if self.velocity_mode:
            self.limits = (0.8, 0.4, 0.8)
        self.mode = "ready"
        self.command = [0, 0, 0]  # Integer tenths avoid floating point drift at zero.
        self.stand_elapsed = 0.0
        self.last_draw = 0.0
        self.message = "Press Space to stand."
        if screen is not None:
            screen.nodelay(True)
            screen.keypad(True)
            try:
                curses.curs_set(0)
            except curses.error:
                pass

    def handle_key(self, key):
        if key in self.keys and self.mode == "policy":
            axis, delta = self.keys[key]
            bound = round(10 * self.limits[axis])
            self.command[axis] = max(-bound, min(bound, self.command[axis] + delta))
            self.message = f"Updated {('vx', 'vy', 'wz')[axis]} command."
        elif key == "0":
            self.command[:] = (0, 0, 0)
            self.message = "Command cleared."
        elif key in (" ", "r", "b"):
            self.command[:] = (0, 0, 0)
            self.mode = "stand"
            self.stand_elapsed = 0.0
            self.message = "Standing. Press P when ready."
            return "reset_policy" if key == " " else "respawn"
        elif key == "p":
            if self.mode == "stand" and self.stand_elapsed >= self.stand_seconds:
                self.mode = "policy"
                self.message = "Policy active. Press 0 to clear the command."
                return "reset_policy"
            if self.mode != "policy":
                self.message = "Press Space and wait for standing to reach 100%."
        elif key == "x":
            self.command[:] = (0, 0, 0)
            self.mode = "damping"
            self.message = "Damping. Press R to respawn, or Space to stand."
        elif key == "m":
            self.message = "Policy memory cleared."
            return "reset_policy"
        elif key in ("z", "\x1b"):
            return "quit"

    def poll(self):
        for _ in range(16):
            key = self.screen.getch()
            if key == -1:
                break
            if 0 <= key < 128:
                event = self.handle_key(chr(key).lower())
                if event:
                    yield event

    @property
    def gain_fraction(self):
        if self.mode == "damping":
            return 0.0
        if self.mode == "stand":
            return 0.35 + 0.65 * min(1.0, self.stand_elapsed / self.stand_seconds)
        return 1.0

    @property
    def velocity(self):
        return tuple(value / 10 for value in self.command)

    def planar_goal(self):
        vx, vy, wz = self.velocity
        if not (vx or vy):
            if not wz:
                return 0.0, 0.0
            # RRW can turn towards a point, so yaw-only input uses a short arc.
            angle = math.copysign(0.45 + abs(wz), wz)
            return 0.4 * math.cos(angle), 0.4 * math.sin(angle)
        c, s = math.cos(wz), math.sin(wz)
        return 2.0 * (vx * c - vy * s), 2.0 * (vx * s + vy * c)

    def apply(self, obs, scale, env=None):
        if self.velocity_mode:
            if env is not None and hasattr(env, "apply_velocity_command"):
                return env.apply_velocity_command(obs, self.velocity)
            obs = obs.clone()
            vx, vy, wz = self.velocity
            moving = (math.hypot(vx, vy) + abs(wz)) > self.still_threshold
            obs[:, 9:12] = obs.new_tensor((vx, vy, wz)) * scale[:3]
            obs[:, 48] = 1.0 if moving else 0.0
            return obs
        obs = obs.clone()
        goal = self.planar_goal()
        obs[:, 9:11] = obs.new_tensor(goal) * scale[:2]
        obs[:, 11] = 0.0
        obs[:, 48] = 3.0 if any(goal) else 0.0
        return obs

    def draw(self, task, checkpoint, elapsed, yaw, measured):
        self.last_draw = time.monotonic()
        vx, vy, wz = self.velocity
        mx, my, mz = measured
        mode = self.mode
        if mode == "stand":
            mode += f" {min(1.0, self.stand_elapsed / self.stand_seconds):.0%}"
        rows = [
            f"RRW TELEOP  {task}  {checkpoint}",
            f"Mode: {mode}    Yaw: {yaw:6.1f} deg    Sim time: {elapsed:.1f} s",
            f"Command    vx {vx:+.2f}   vy {vy:+.2f}   wz {wz:+.2f}",
            f"Measured   vx {mx:+.2f}   vy {my:+.2f}   wz {mz:+.2f}",
            "",
            "W/S forward/back   A/D left/right   Q/E yaw   0 clear",
            "Space stand   P policy   X damping   R/B respawn   M clear RNN   Esc/Z quit",
            self.message,
        ]
        self.screen.erase()
        h, w = self.screen.getmaxyx()
        for i, row in enumerate(rows[:max(0, h - 1)]):
            self.screen.addnstr(i, 0, row, max(0, w - 1))
        self.screen.refresh()
