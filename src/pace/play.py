"""Drive the stock Leaper live in MuJoCo's interactive viewer.

Run it with ``uv run pace play`` (on macOS it re-launches itself under ``mjpython``, which
MuJoCo's passive viewer needs). Nothing about the robot or ARC-RL's trot is changed: the
CPG controller is ARC-RL's, plus the steering trick from the Oct 7 prototype
(``prototypes/arc_stress_lab/poc_steering.py``): shorter hip strides on one side turn the
robot. Steering holds a target heading, s = clip(1.2 x heading error, -0.7, 0.7), the
proportional follower that completed the square, zigzag and U-turn courses.

All game logic lives in ``PlaySession`` so it can be tested without a window.
"""

from __future__ import annotations

import math
import queue
import time

import numpy as np

PRESET_ORDER = ("slow", "medium", "fast")
PAYLOADS = (0.0, 0.2, 0.4)
TURN_STEP_DEG = 30.0
STEER_GAIN = 1.2
STEER_LIMIT = 0.7
SHOVE_MPS = 2.0
LOST_LEG = "fl"
FALL_PAUSE_S = 1.0

# GLFW key codes (the viewer passes these to the key callback)
KEY_SPACE, KEY_ENTER, KEY_BACKSPACE = 32, 257, 259
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEYS = {
    KEY_SPACE: "pause",
    KEY_BACKSPACE: "reset",
    KEY_UP: "faster",
    KEY_DOWN: "slower",
    KEY_LEFT: "turn_left",
    KEY_RIGHT: "turn_right",
    KEY_ENTER: "straight",
    ord("6"): "payload",
    ord("7"): "shove",
    ord("8"): "leg_loss",
    ord("9"): "reset",
}
HELP = """\
pace play: drive the stock Leaper (ARC-RL trot, simulation only)
  Up / Down      faster / slower trot (slow, medium, fast)
  Left / Right   turn the target heading 30 deg left / right
  Enter          go straight (target = current heading)
  6              payload 0 -> 20% -> 40% of body mass
  7              shove the torso sideways (2 m/s)
  8              front-left leg loss on / off
  9 or Backspace reset the robot
  Space          pause / resume
Viewer keys still work: Tab hides the side panels, mouse drag moves the camera,
double-click a body then Ctrl + right-drag to push it.
Close the window to quit."""


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def steer_command(target_yaw: float, yaw: float) -> float:
    """Steering knob s for a heading error; s > 0 turns left (counter-clockwise)."""
    return float(np.clip(STEER_GAIN * wrap_angle(target_yaw - yaw), -STEER_LIMIT, STEER_LIMIT))


def torso_yaw(data) -> float:
    w, x, y, z = (float(v) for v in data.qpos[3:7])
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def steerable_controller_class():
    """ARC-RL's Leaper CPG plus a steering knob ``s`` (same trick as the Oct 7 prototype)."""
    from pace.gait.cpg_check import _controller_class

    base = _controller_class()

    class SteerableLeaper(base):
        s = 0.0

        def _leg_targets(self, leg, phi):
            h, k, a = super()._leg_targets(leg, phi)
            scale = (1 - self.s) if leg in ("fl", "rl") else (1 + self.s)
            return h * scale, k, a

        def set_preset(self, preset: str) -> None:
            """Switch speed preset live, keeping the current phase."""
            p = self.PRESETS[preset]
            d = math.pi / 180.0
            self.freq, self.duty = p["freq"], p["duty"]
            self.hip_amp = p["hip_amp_deg"] * d
            self.knee_flex = p["knee_flex_deg"] * d
            self.ankle_mag = p["ankle_lift_deg"] * d
            self.front_push = p["front_push_deg"] * d
            self.phase_dt = 2.0 * math.pi * self.freq * self.dt

    return SteerableLeaper


class PlaySession:
    """The robot, the controller and every live control, with no window attached."""

    def __init__(self, preset: str = "medium", payload_frac: float = 0.0, seed: int = 0):
        from pace.sim.leaper import TORSO_BODY, make_env

        self.env, info = make_env(0.0, max_episode_steps=10**9)
        self.u = self.env.unwrapped
        self.model, self.data = self.u.model, self.u.data
        self.dt = float(self.u.dt)
        self.torso = TORSO_BODY
        self.body_mass = info.total_mass_kg
        self.torso_mass = info.torso_mass_kg
        self.ctrl = steerable_controller_class()(self.env, preset=preset)
        self.preset = preset
        self.payload_frac = 0.0
        self.set_payload(payload_frac)
        self.seed = seed
        self.leg_loss = False
        self.paused = False
        self.falls = 0
        self.fall_timer = 0.0
        self.message = ""
        self.reset()

    # --- controls ---------------------------------------------------------------
    def reset(self) -> None:
        self.env.reset(seed=self.seed)
        self.seed += 1
        self.ctrl.reset()
        self.ctrl.s = 0.0
        self.target_yaw = torso_yaw(self.data)
        self.start_xy = self.data.qpos[:2].copy()
        self.fall_timer = 0.0
        self.speed = 0.0

    def set_payload(self, frac: float) -> None:
        self.payload_frac = frac
        self.model.body_mass[self.torso] = self.torso_mass + frac * self.body_mass

    def handle(self, action: str) -> None:
        i = PRESET_ORDER.index(self.preset)
        if action in ("faster", "slower"):
            i = min(i + 1, 2) if action == "faster" else max(i - 1, 0)
            self.preset = PRESET_ORDER[i]
            self.ctrl.set_preset(self.preset)
        elif action in ("turn_left", "turn_right"):
            sign = 1.0 if action == "turn_left" else -1.0
            self.target_yaw = wrap_angle(self.target_yaw + sign * math.radians(TURN_STEP_DEG))
        elif action == "straight":
            self.target_yaw = torso_yaw(self.data)
        elif action == "payload":
            nxt = PAYLOADS[(PAYLOADS.index(self.payload_frac) + 1) % len(PAYLOADS)]
            self.set_payload(nxt)
        elif action == "shove":
            self.data.qvel[1] += SHOVE_MPS
        elif action == "leg_loss":
            self.leg_loss = not self.leg_loss
        elif action == "reset":
            self.reset()
        elif action == "pause":
            self.paused = not self.paused
        self.message = action.replace("_", " ")

    # --- one control step (0.05 s) ---------------------------------------------
    def step(self) -> bool:
        """Advance one control step. Returns True if the robot fell on this step."""
        if self.paused:
            return False
        if self.fall_timer > 0:  # lying on the ground after a fall, then auto-reset
            self.fall_timer -= self.dt
            if self.fall_timer <= 0:
                self.reset()
            return False
        self.ctrl.s = steer_command(self.target_yaw, torso_yaw(self.data))
        action = self.ctrl.act()
        if self.leg_loss:
            action[0:3] = 0.0  # fl hip, knee, ankle (actuator order fl, fr, rl, rr)
        _, _, terminated, _, info = self.env.step(action)
        self.ctrl.step_phase()
        v = math.hypot(float(info["x_velocity"]), float(info["y_velocity"]))
        self.speed = 0.9 * self.speed + 0.1 * v
        if terminated:
            self.falls += 1
            self.fall_timer = FALL_PAUSE_S
            self.message = "FELL - resetting"
            return True
        return False

    def status(self) -> tuple[str, str]:
        dist = float(np.linalg.norm(self.data.qpos[:2] - self.start_xy))
        left = "\n".join(
            ["trot", "payload", "speed", "heading", "target", "distance", "falls", "leg loss", ""]
        )
        right = "\n".join(
            [
                self.preset,
                f"{self.payload_frac:.0%}",
                f"{self.speed:.2f} m/s",
                f"{math.degrees(torso_yaw(self.data)):+.0f} deg",
                f"{math.degrees(self.target_yaw):+.0f} deg",
                f"{dist:.1f} m",
                str(self.falls),
                "front-left OFF" if self.leg_loss else "off",
                "PAUSED" if self.paused else self.message,
            ]
        )
        return left, right

    def close(self) -> None:
        self.env.close()


def play(preset: str = "medium", payload_frac: float = 0.0, seed: int = 0) -> None:
    """Open the viewer and run the session in real time until the window is closed."""
    import mujoco
    import mujoco.viewer

    session = PlaySession(preset, payload_frac, seed)
    keys: queue.Queue[str] = queue.Queue()

    def on_key(code: int) -> None:
        if code in KEYS:
            keys.put(KEYS[code])

    print(HELP, flush=True)
    viewer = mujoco.viewer.launch_passive(session.model, session.data, key_callback=on_key)
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = session.torso
        viewer.cam.distance = 2.0
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 120.0
    last_print = 0.0
    try:
        while viewer.is_running():
            t0 = time.perf_counter()
            with viewer.lock():
                while not keys.empty():
                    session.handle(keys.get())
                session.step()
                left, right = session.status()
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
            viewer.sync()
            if t0 - last_print > 1.0:
                print(
                    " | ".join(
                        f"{a}: {b}"
                        for a, b in zip(left.split("\n"), right.split("\n"), strict=True)
                        if a
                    ),
                    flush=True,
                )
                last_print = t0
            time.sleep(max(0.0, session.dt - (time.perf_counter() - t0)))
    finally:
        viewer.close()
        session.close()
