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
from pathlib import Path

import numpy as np

from pace.core.geometry import RouteFollower, wrap_angle, yaw_of

PRESET_ORDER = ("slow", "medium", "fast")
PAYLOADS = (0.0, 0.2, 0.4)
TURN_STEP_DEG = 30.0
STEER_GAIN = 1.2
STEER_LIMIT = 0.7
SHOVE_MPS = 2.0
LOST_LEG = "fl"
FALL_PAUSE_S = 1.0
STALL_S = 20.0  # route mode: no progress along the route for this long counts as a stall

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
    ord("5"): "balance",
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
  5              balance reflex on / off (front legs shorten when the nose rises)
  6              payload 0 -> 20% -> 40% of body mass
  7              shove the torso sideways (2 m/s)
  8              front-left leg loss on / off
  9 or Backspace reset the robot
  Space          pause / resume
Viewer keys still work: Tab hides the side panels, mouse drag moves the camera,
double-click a body then Ctrl + right-drag to push it.
Close the window to quit."""


def steer_command(target_yaw: float, yaw: float) -> float:
    """Steering knob s for a heading error; s > 0 turns left (counter-clockwise)."""
    return float(np.clip(STEER_GAIN * wrap_angle(target_yaw - yaw), -STEER_LIMIT, STEER_LIMIT))


def torso_yaw(data) -> float:
    return yaw_of(data.qpos[3:7])


def steerable_controller_class():
    """ARC-RL's Leaper CPG plus a steering knob ``s`` (same trick as the Oct 7 prototype)."""
    from pace.sim.arcrl import cpg_controller_class

    base = cpg_controller_class("leaper")

    class SteerableLeaper(base):
        s = 0.0
        balance = False  # off: the trot is exactly ARC-RL's (plus steering)
        lean = 0.0  # terrain gait: > 0 shortens the front legs, < 0 lengthens the rear (rad)

        def desired_qpos(self, phase=None):
            q = super().desired_qpos(phase)
            if self.balance:
                q = q + balance_offsets(self.env.data.qpos[3:7])
            if self.lean > 0:
                q[list(FRONT_KNEES)] -= self.lean
            elif self.lean < 0:
                q[list(REAR_KNEES)] += self.lean
            return q

        def set_gait(self, g: dict) -> None:
            """Apply a terrain-band gait (``GAIT_BANDS`` entry), keeping the current phase."""
            d = math.pi / 180.0
            self.freq, self.duty = g["freq"], g["duty"]
            self.hip_amp, self.knee_flex = g["hip"] * d, g["knee"] * d
            self.ankle_mag, self.front_push = g["ankle"] * d, g["push"] * d
            self.kp, self.kd, self.lean = g["kp"], g["kd"], g["lean"]
            self.balance = g["bal"] > 0.5
            self.phase_dt = 2.0 * math.pi * self.freq * self.dt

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


# --- balance reflex ("gyroscope"): stop the robot tipping over backwards ---------------------
# Every fall measured on the Quincy job A routes was a backflip: the nose rises and the robot
# rolls onto its back within about a second. The reflex reads the torso's tilt (what an IMU
# gives) and, as the nose rises above its normal trotting attitude, shortens both front legs
# (front knees), which drops the nose back down. Lengthening the rear legs instead made falls
# worse, and levelling roll did not help, so neither is used. Gains tuned on job A, 2 seeds.
# Concept: a reflex is feedback control (sense tilt, correct it) added on top of the open-loop
# CPG. Trade-off seen on job A (least cost, PRELIMINARY): falls 5.8 -> 0.3, stalls 8 -> 17.
# docs/project/CONCEPTS.md#adapt.
BALANCE_KP = 8.0  # reflex strength per unit of nose-up tilt (sine of the angle)
BALANCE_NEUTRAL = -0.09  # nose-up tilt of the normal trot (it runs about 5 deg nose down)
BALANCE_KNEE_RAD = 1.3  # front-knee retraction at full reflex (about 0.38 m of leg length)
FRONT_KNEES = (1, 4)  # actuator indices of fl_knee, fr_knee
REAR_KNEES = (7, 10)  # rl_knee, rr_knee


def nose_up(quat) -> float:
    """Sine of the torso's nose-up angle from its quaternion (w, x, y, z); < 0 is nose down."""
    w, x, y, z = (float(v) for v in quat)
    return 2 * (x * z - w * y)


def balance_offsets(quat) -> np.ndarray:
    """Joint-target offsets (12, actuator order) of the reflex: 0 at the normal trotting
    attitude, growing to ``BALANCE_KNEE_RAD`` of front-knee retraction as the nose rises."""
    level = float(np.clip(BALANCE_KP * (nose_up(quat) - BALANCE_NEUTRAL), 0.0, 1.0))
    q = np.zeros(12)
    q[list(FRONT_KNEES)] = -BALANCE_KNEE_RAD * level
    return q


# --- terrain-aware gait: pick trot settings from the slope just ahead ------------------------
# The stock trot is one fixed setting. On the Quincy routes it stalls on climbs of about 6-8 deg
# and flips over backwards going down. ``GAIT_BANDS`` holds one setting per band of ground
# slope along the robot's heading (uphill > 0), found by a CMA-ES search on made-up slopes
# with 0 and 40 % payload (data/interim/quincy/10_terrain_gait/). ``slope_ahead`` reads the
# slope from the height map, as a robot would from its map or a forward depth camera.
# Concept: this is gain scheduling, a classic control idea: pick the controller's settings
# from the operating condition (here, the slope band). It is the biggest single win so far on
# job A: least-cost time 30.2 -> 12.3 min, falls 5.8 -> 1.0 (PRELIMINARY, 9 runs per row).
# docs/project/CONCEPTS.md#adapt.
GAIT_BAND_EDGES_DEG = (-7.0, -2.0, 2.0, 7.0)  # down_steep | down_mild | flat | up_mild | up_steep
GAIT_BAND_NAMES = ("down_steep", "down_mild", "flat", "up_mild", "up_steep")
STOCK_GAIT = dict(freq=1.2, duty=0.6, hip=30.0, knee=-55.0, ankle=75.0, push=25.0,
                  kp=0.8, kd=0.15, lean=0.0, bal=0.0)  # fmt: skip
# CMA-ES per band (25 generations, fall penalty 2 m; then 15 more, penalty 10 m per fall).
GAIT_BANDS: dict[str, dict] = {
    "down_steep": dict(
        freq=1.318,
        duty=0.5,
        hip=10.724,
        knee=-72.162,
        ankle=96.664,
        push=22.244,
        kp=2.782,
        kd=0.139,
        lean=0.6,
        bal=0.124,
    ),
    "down_mild": dict(
        freq=0.993,
        duty=0.544,
        hip=10.009,
        knee=-74.945,
        ankle=94.438,
        push=16.62,
        kp=2.995,
        kd=0.347,
        lean=0.24,
        bal=0.584,
    ),
    "flat": dict(
        freq=1.171,
        duty=0.501,
        hip=11.074,
        knee=-79.895,
        ankle=99.623,
        push=35.273,
        kp=2.147,
        kd=0.324,
        lean=0.459,
        bal=0.997,
    ),
    "up_mild": dict(
        freq=1.274,
        duty=0.511,
        hip=11.369,
        knee=-68.671,
        ankle=78.35,
        push=10.953,
        kp=2.996,
        kd=0.469,
        lean=0.144,
        bal=0.81,
    ),
    "up_steep": dict(
        freq=1.421,
        duty=0.548,
        hip=10.845,
        knee=-71.612,
        ankle=78.31,
        push=44.083,
        kp=2.037,
        kd=0.385,
        lean=0.259,
        bal=0.775,
    ),
}
SLOPE_AHEAD_M = (0.5, 1.5)  # look from this far behind to this far ahead of the torso
BAND_HOLD_S = 0.5  # a new band must hold this long before the gait switches


def gait_band(slope_deg: float) -> str:
    """Band name for a slope along the heading (uphill > 0)."""
    return GAIT_BAND_NAMES[int(np.searchsorted(GAIT_BAND_EDGES_DEG, slope_deg))]


class TerrainGait:
    """Switches the controller between ``GAIT_BANDS`` from the ground slope ahead."""

    def __init__(self, ground_z):
        self.ground_z = ground_z
        self.band, self._pending, self._held = "flat", "flat", 0.0

    def slope_ahead(self, xy, yaw: float) -> float:
        back, ahead = SLOPE_AHEAD_M
        c, s = math.cos(yaw), math.sin(yaw)
        z0 = self.ground_z(xy[0] - back * c, xy[1] - back * s)
        z1 = self.ground_z(xy[0] + ahead * c, xy[1] + ahead * s)
        return math.degrees(math.atan2(z1 - z0, back + ahead))

    def update(self, ctrl, xy, yaw: float, dt: float) -> str:
        b = gait_band(self.slope_ahead(xy, yaw))
        if b != self._pending:
            self._pending, self._held = b, 0.0
        self._held += dt
        if b != self.band and self._held >= BAND_HOLD_S:
            self.band = b
            ctrl.set_gait(GAIT_BANDS[b])
        return self.band


class PlaySession:
    """The robot, the controller and every live control, with no window attached."""

    def __init__(
        self,
        preset: str = "medium",
        payload_frac: float = 0.0,
        seed: int = 0,
        robot: str = "leaper",
        terrain=None,
        route=None,
        balance: bool = False,
        terrain_gait: bool = False,
    ):
        from pace.registry import ROBOTS
        from pace.sim.leaper import TORSO_BODY

        if robot not in ("leaper", "leaper_phys"):
            raise ValueError("play supports robots leaper and leaper_phys")
        kwargs = {"max_episode_steps": 10**9}
        if terrain is not None:
            kwargs["terrain"] = terrain
        self.env, info = ROBOTS.get(robot)(0.0, **kwargs)
        self.robot = robot
        self.terrain = terrain
        self.u = self.env.unwrapped
        self.model, self.data = self.u.model, self.u.data
        self.dt = float(self.u.dt)
        if terrain is not None:  # near clip plane scales with the scene: keep it at 5 cm
            self.model.vis.map.znear = 0.05 / float(self.model.stat.extent)
        self.torso = TORSO_BODY
        self.body_mass = info.total_mass_kg
        self.torso_mass = info.torso_mass_kg
        self.ctrl = steerable_controller_class()(self.env, preset=preset)
        self.ctrl.balance = bool(balance)
        self.gait = TerrainGait(self.u.ground_z) if terrain_gait and terrain is not None else None
        self.preset = preset
        self.payload_frac = 0.0
        self.set_payload(payload_frac)
        self.seed = seed
        self.leg_loss = False
        self.paused = False
        self.falls = 0
        self.fall_timer = 0.0
        self.message = ""
        self.route = None if route is None else RouteFollower(route)
        self.walked_m = 0.0
        self.stalls = 0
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
        self.walked_m = 0.0
        self.assisted_m = 0.0  # route meters skipped by stand-ups after falls and stalls
        if self.route is not None:
            self.route.reset()
        self._stall_i, self._stall_t = 0, 0.0

    def recover(self) -> None:
        """Route mode, after a fall: stand the robot back up on the route, just past the
        nearest route point it had reached, facing along the route (as an operator would)."""
        from pace.sim.model import SPAWN_HEIGHT_M

        before = float(self.route.s[self.route.i])
        xy = self.route.restart_point()
        self.assisted_m += float(self.route.s[self.route.i]) - before
        self.env.reset(seed=self.seed)
        self.seed += 1
        qpos, qvel = self.data.qpos.copy(), np.zeros_like(self.data.qvel)
        yaw = self.route.target_yaw(xy)
        qpos[:2] = xy
        qpos[2] = SPAWN_HEIGHT_M + 0.05 + self.u.ground_z(*xy)
        qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        self.u.set_state(qpos, qvel)
        self.ctrl.reset()
        self.ctrl.s = 0.0
        self.fall_timer = 0.0
        self._stall_i, self._stall_t = self.route.i, 0.0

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
        elif action == "balance":
            self.ctrl.balance = not self.ctrl.balance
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
                self.recover() if self.route is not None else self.reset()
            return False
        if self.route is not None:
            if self.route.done:
                return False
            self.target_yaw = self.route.target_yaw(self.data.qpos[:2])
            if self.route.done:
                self.message = "GOAL reached"
                return False
            if self.route.i != self._stall_i:
                self._stall_i, self._stall_t = self.route.i, 0.0
            self._stall_t += self.dt
            if self._stall_t >= STALL_S:  # walking in place (e.g. uphill): lift it on 1 m
                self.stalls += 1
                self.message = "STALLED - moved on 1 m"
                self.recover()
                return False
        if self.gait is not None:
            self.gait.update(self.ctrl, self.data.qpos[:2], torso_yaw(self.data), self.dt)
        self.ctrl.s = steer_command(self.target_yaw, torso_yaw(self.data))
        action = self.ctrl.act()
        if self.leg_loss:
            action[0:3] = 0.0  # fl hip, knee, ankle (actuator order fl, fr, rl, rr)
        _, _, terminated, _, info = self.env.step(action)
        self.ctrl.step_phase()
        v = math.hypot(float(info["x_velocity"]), float(info["y_velocity"]))
        self.speed = 0.9 * self.speed + 0.1 * v
        self.walked_m += v * self.dt
        if terminated:
            self.falls += 1
            self.fall_timer = FALL_PAUSE_S
            self.message = "FELL - standing up" if self.route is not None else "FELL - resetting"
            return True
        return False

    def status(self) -> tuple[str, str]:
        dist = float(np.linalg.norm(self.data.qpos[:2] - self.start_xy))
        left = "\n".join(
            [
                "trot",
                "balance",
                "payload",
                "speed",
                "heading",
                "target",
                "distance",
                "falls",
                "leg loss",
                "",
            ]
        )
        if self.route is not None:
            left = left.replace("distance", "walked\nroute").replace("falls", "falls\nstalls")
        right = "\n".join(
            [
                self.preset,
                ("ON" if self.ctrl.balance else "off")
                + (f" · gait {self.gait.band}" if self.gait is not None else ""),
                f"{self.payload_frac:.0%}",
                f"{self.speed:.2f} m/s",
                f"{math.degrees(torso_yaw(self.data)):+.0f} deg",
                f"{math.degrees(self.target_yaw):+.0f} deg",
                f"{dist:.1f} m" if self.route is None else self._route_text(),
                self._falls_text(),
                "front-left OFF" if self.leg_loss else "off",
                "PAUSED" if self.paused else self.message,
            ]
        )
        return left, right

    def _route_text(self) -> str:
        r = self.route
        return f"{self.walked_m:.0f} m\n{r.progress:.0%} of {r.length_m:.0f} m"

    def _falls_text(self) -> str:
        return str(self.falls) if self.route is None else f"{self.falls}\n{self.stalls}"

    def close(self) -> None:
        self.env.close()


def play(
    preset: str = "medium",
    payload_frac: float = 0.0,
    seed: int = 0,
    robot: str = "leaper",
    terrain=None,
    route=None,
    balance: bool = False,
    terrain_gait: bool = False,
) -> None:
    """Open the viewer and run the session in real time until the window is closed.
    ``terrain`` is a ``HeightTile`` to walk on (None = the stock flat floor); ``route``
    (world x, y points) makes the robot steer itself along it, drawn as a blue line."""
    import mujoco
    import mujoco.viewer

    session = PlaySession(preset, payload_frac, seed, robot, terrain, route, balance, terrain_gait)
    if terrain is not None and terrain.site == "quincy":
        print(f"Patch map: {quincy_play_map(terrain)}", flush=True)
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
        if route is not None:
            draw_route(viewer.user_scn, route_points_3d(session, route))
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


# --- real ground: a Quincy Quarries lidar window ------------------------------------------
# hack: a direct read of the site's USGS 3DEP tile until pace.terrain.lidar.read_window
# (Henry) lands; same reads as prototypes/quincy_preview/probe.py.
QUINCY_URL = (
    "/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/"
    "MA_CentralEastern_2021_B21/TIFF/{tile}.tif"
)
QUINCY_CENTER_EN = (332200.0, 4678500.0)  # UTM 19N, the Oct 19 preview's window centre
QUINCY_HALF_M = 300


def quincy_window_path():
    from pace.paths import RAW

    return RAW / "quincy" / f"quincy_{2 * QUINCY_HALF_M}m.npz"


def fetch_quincy_window(path=None):
    """Download the 600 m x 600 m Quincy lidar window (1 m cells) once; returns the path."""
    import os

    from pace.config import load_yaml

    path = path or quincy_window_path()
    if path.exists():
        return path
    import rasterio
    import rasterio.windows

    os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
    tile = load_yaml("sites")["sites"]["quincy"]["lidar_tile"]
    e, n, h = *QUINCY_CENTER_EN, QUINCY_HALF_M
    with rasterio.open(QUINCY_URL.format(tile=tile)) as src:
        win = rasterio.windows.from_bounds(e - h, n - h, e + h, n + h, src.transform)
        z = src.read(1, window=win).astype("float32")
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, z=z, cell_m=1.0, west_m=e - h, north_m=n + h, tile=tile, crs="EPSG:26919")
    return path


def quincy_patch(row: int = 300, col: int = 200, size_m: float = 30.0, scale: float = 1.0):
    """A ``HeightTile`` cut from the Quincy window: north-west corner at (row, col) meters
    from the window's north-west corner. The default patch (mean slope about 9 deg) is one
    the scaled robot can trot across; see ``grid_patch`` for ``scale``."""
    from pace.sim.heightfield import grid_patch

    d = np.load(fetch_quincy_window())
    return grid_patch(d["z"], float(d["cell_m"]), row, col, size_m, scale, site="quincy")


def quincy_map(path, patch=None, results=None, title=None, routes=(), points=()):
    """Top-down map of the Quincy window (shaded relief, UTM 19N) for reference.

    ``patch`` = (row, col, size_m) is outlined in blue with an arrow for play's walking
    direction (east). ``results`` is a list of dicts with ``row``, ``col``, ``falls`` (30 m
    patches walked headless); each is drawn as a square coloured by its falls. ``routes`` are
    (label, colour, eastings, northings) lines and ``points`` (label, easting, northing).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.patches import Rectangle

    d = np.load(fetch_quincy_window())
    z, cell = d["z"], float(d["cell_m"])
    w0, n0 = float(d["west_m"]), float(d["north_m"])
    ext = (w0, w0 + z.shape[1] * cell, n0 - z.shape[0] * cell, n0)
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=150)
    shade = LightSource(azdeg=315, altdeg=45).shade(z, plt.cm.gist_earth, vert_exag=2,
                                                    blend_mode="soft")  # fmt: skip
    ax.imshow(shade, extent=ext, origin="upper")
    sm = plt.cm.ScalarMappable(plt.Normalize(np.nanmin(z), np.nanmax(z)), plt.cm.gist_earth)
    fig.colorbar(sm, ax=ax, shrink=0.7, label="elevation (m)")
    colours = {0: "#2e9e44", 1: "#e8a33d", 3: "#d64541"}
    for r in results or []:
        c = colours[0 if r["falls"] == 0 else 1 if r["falls"] < 3 else 3]
        ax.add_patch(Rectangle((w0 + r["col"] * cell, n0 - (r["row"] + 30) * cell), 30, 30,
                               fc=c, ec="white", lw=0.5, alpha=0.75))  # fmt: skip
    if results:
        for lab, c in (("0 falls", 0), ("1-2 falls", 1), ("3+ falls", 3)):
            ax.add_patch(Rectangle((0, 0), 0, 0, fc=colours[c], label=lab))
    if patch is not None:
        row, col, size = patch
        x, y = w0 + col * cell, n0 - (row + size) * cell
        ax.add_patch(Rectangle((x, y), size, size, fill=False, ec="#1f6feb", lw=2.5,
                               label=f"play patch {row},{col} ({size:g} m)"))  # fmt: skip
        ax.annotate("", (x + size * 0.9, y + size / 2), (x + size * 0.1, y + size / 2),
                    arrowprops=dict(arrowstyle="->", color="#1f6feb", lw=2))  # fmt: skip
    for label, colour, e, n in routes:
        ax.plot(e, n, color=colour, lw=2.2, label=label)
    for label, e, n in points:
        ax.plot(e, n, "o", ms=9, mfc="white", mec="black", mew=1.5)
        ax.annotate(label, (e, n), (6, 6), textcoords="offset points", fontsize=9,
                    fontweight="bold")  # fmt: skip
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    ax.set_xlabel("easting (m, UTM 19N)")
    ax.set_ylabel("northing (m, UTM 19N)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_title(title or "Quincy Quarries, USGS 3DEP 1 m lidar (simulation only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def quincy_play_map(tile):
    """Save the map of the patch ``tile`` (from ``quincy_patch``) to data/interim/quincy/."""
    from pace.paths import INTERIM

    r, c, sz, _ = tile.tile_id.split("_")  # "r300_c200_s30_x1", see grid_patch
    row, col, size = int(r[1:]), int(c[1:]), float(sz[1:])
    path = INTERIM / "quincy" / "01_terrain" / f"play_map_r{row}_c{col}_s{size:g}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    return quincy_map(path, (row, col, size))


def draw_route(scene, points_xyz, rgba=(0.12, 0.44, 0.92, 1.0), width=0.04) -> None:
    """Add the route as a line of thin capsules to a MuJoCo scene (viewer or renderer)."""
    import mujoco

    for a, b in zip(points_xyz[:-1], points_xyz[1:], strict=True):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.zeros(9), np.asarray(rgba, dtype=np.float32))  # fmt: skip
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a), np.asarray(b))
        scene.ngeom += 1


# --- job routes on the Quincy window (stand-in for the planner) --------------------------
# hack: until pace.planner (Henry) lands, routes come from the Oct 19 preview's method
# (prototypes/quincy_preview/plan_preview.py): 2 m cells, cost = length + lam * (-ln(1 - p))
# with its ILLUSTRATIVE slope -> p(fall) curve (1e-4 on flat ground, 0.5 at 30 deg).
# Concept: -ln(1 - p) adds up along a route to -ln P(no fall), so the planner trades meters
# against risk with one weight (lam). "shortest" is lam ~ 0, "least_cost" is lam = 100 m.
# docs/project/CONCEPTS.md#optimize.
ROUTE_CELL_M = 2.0
ROUTE_LAMBDA_M = 100.0


def illustrative_risk(slope_deg, p0: float = 1e-4, s50: float = 30.0):
    """Per-cell fall probability from slope: the preview's stand-in curve, NOT learned."""
    a = math.log(p0 / (1 - p0))
    p = 1 / (1 + np.exp(-(a - a / s50 * np.asarray(slope_deg, dtype=float))))
    return np.clip(p, 1e-6, 1 - 1e-9)


def grid_routes(z, cell_m: float, start_rc, goal_rc, lam: float = ROUTE_LAMBDA_M) -> dict:
    """Shortest and least-cost 8-connected routes over a height grid ``z`` (row 0 = north),
    from cell ``start_rc`` to ``goal_rc``. Returns {name: dict(rc, length_m, p_fall)}."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    h, w = z.shape
    gy, gx = np.gradient(np.asarray(z, dtype=float), cell_m)
    r = -np.log1p(-illustrative_risk(np.degrees(np.arctan(np.hypot(gx, gy)))))
    idx = np.arange(h * w).reshape(h, w)

    def graph(k):
        rows, cols, wts = [], [], []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0:
                    continue
                a = idx[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
                b = idx[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
                rows.append(a.ravel())
                cols.append(b.ravel())
                wts.append(cell_m * math.hypot(dy, dx) + k * r.flat[b.ravel()])
        data = (np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols)))
        return coo_matrix(data, shape=(h * w, h * w)).tocsr()

    out = {}
    # "shortest" breaks ties between equal-length routes towards the safer one
    for name, k in (("shortest", 1e-3), ("least_cost", lam)):
        _, pred = dijkstra(graph(k), indices=idx[start_rc], return_predecessors=True)
        path = [idx[goal_rc]]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        rc = np.array(np.unravel_index(path[::-1], (h, w))).T
        length = float(np.sum(cell_m * np.hypot(*np.diff(rc, axis=0).T)))
        p = 1 - math.exp(-float(r.flat[path[:-1]].sum()))
        out[name] = {"rc": rc, "length_m": length, "p_fall": p}
    return out


def quincy_job(job: str = "A", route: str = "least_cost", margin_m: float = 20.0):
    """Terrain and route for a job in ``configs/sites.yaml``: returns (tile, route_xy, info).

    The tile is a square corridor whose west edge is the robot's start (the simulator always
    spawns the robot at the west edge facing east), so jobs must head roughly east.
    ``route_xy`` is in world meters (robot spawn = origin)."""
    from pace.config import load_yaml
    from pace.sim.heightfield import grid_patch
    from pace.sim.model import START_MARGIN_M

    j = load_yaml("sites")["sites"]["quincy"]["jobs"][job]
    d = np.load(fetch_quincy_window())
    z, w0, n0 = d["z"].astype(float), float(d["west_m"]), float(d["north_m"])
    c = int(ROUTE_CELL_M)
    h, w = z.shape[0] // c, z.shape[1] // c
    zc = z[: h * c, : w * c].reshape(h, c, w, c).mean(axis=(1, 3))

    def to_rc(e, n):
        return int((n0 - n) // ROUTE_CELL_M), int((e - w0) // ROUTE_CELL_M)

    routes = grid_routes(zc, ROUTE_CELL_M, to_rc(*j["start"]), to_rc(*j["goal"]))
    rc = routes[route]["rc"]
    en = np.column_stack([w0 + (rc[:, 1] + 0.5) * c, n0 - (rc[:, 0] + 0.5) * c])
    se, sn = en[0]
    size = float(np.ceil(np.ptp(en[:, 0]) + margin_m))
    col = int(round(se - START_MARGIN_M - w0 - 0.5))
    row = int(round(n0 - 0.5 - size / 2 - sn))
    tile = grid_patch(z, 1.0, row, col, size, site="quincy", fine_cell_m=0.25)
    origin = np.array([w0 + col + 0.5 + START_MARGIN_M, n0 - row - 0.5 - size / 2])
    xy = en - origin
    xy[0] = (0.0, 0.0)  # the route starts where the robot does
    if np.abs(xy[:, 1]).max() > size / 2 - 2 or xy[:, 0].max() > size - 2 * START_MARGIN_M:
        raise ValueError(f"job {job} route leaves its {size:g} m corridor")
    info = {k: v for k, v in routes[route].items() if k != "rc"}
    info |= {"job": job, "route": route, "en": en, "patch": (row, col, size)}
    info["other"] = {k: {"length_m": v["length_m"], "p_fall": v["p_fall"]}
                     for k, v in routes.items() if k != route}  # fmt: skip
    return tile, xy, info


def route_points_3d(session: PlaySession, route, step_m: float = 0.5):
    """The route resampled every ``step_m`` and lifted 3 cm above the ground, for drawing."""
    p = np.asarray(route, dtype=float)
    pts = [np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / step_m)), endpoint=False)
           for a, b in zip(p[:-1], p[1:], strict=True)]  # fmt: skip
    xy = np.concatenate([*pts, p[-1:]])
    return np.column_stack([xy, [session.u.ground_z(x, y) + 0.03 for x, y in xy]])


# --- headless route runs (the batch behind the job tables) --------------------------------
ROUTE_GAITS = ("stock", "balance", "terrain_gait")
ROUTE_MAX_STEPS = 120_000  # 100 min of simulated time; every job A run so far ends well inside


def follow_route(
    job: str = "A",
    route: str = "least_cost",
    load_frac: float = 0.0,
    seed: int = 0,
    gait: str = "stock",
    max_steps: int = ROUTE_MAX_STEPS,
    robot: str = "leaper_phys",
    preset: str = "medium",
) -> dict:
    """Walk one job route to its goal with no window and return one result row.

    ``gait`` is ``stock`` (ARC-RL's trot), ``balance`` (stock + the balance reflex) or
    ``terrain_gait`` (trot settings picked from the slope ahead). After a fall or a stall the
    robot is stood up 1 m further along the route; ``unaided_frac`` is the share of the route
    it walked itself. Metric names follow ``configs/metrics.yaml``. Simulation only.
    """
    if gait not in ROUTE_GAITS:
        raise ValueError(f"gait must be one of {ROUTE_GAITS}, got {gait!r}")
    tile, xy, info = quincy_job(job, route)
    s = PlaySession(preset, load_frac, seed, robot=robot, terrain=tile, route=xy,
                    balance=gait == "balance", terrain_gait=gait == "terrain_gait")  # fmt: skip
    try:
        k = 0
        while k < max_steps and not s.route.done:
            s.step()
            k += 1
        length = s.route.length_m
        return {
            "job": job,
            "route": route,
            "gait": gait,
            "load_frac": float(load_frac),
            "seed": int(seed),
            "reached": bool(s.route.done),
            "time_min": round(k * s.dt / 60, 2),
            "falls": int(s.falls),
            "stalls": int(s.stalls),
            "route_m": round(length, 1),
            "walked_m": round(s.walked_m, 1),
            "assisted_m": round(s.assisted_m, 1),
            "unaided_frac": round(1 - s.assisted_m / length, 3),
            "plan_p_fall": round(float(info["p_fall"]), 4),
        }
    finally:
        s.close()


def follow_route_go1(
    job: str = "A",
    route: str = "least_cost",
    load_frac: float = 0.0,
    seed: int = 0,
    policy: str = "pretrained",
    max_steps: int = 300_000,
    video: list | None = None,
    robot: str = "go1",
    payload_layout: str = "top",
    noise: bool = True,
    speed: float | None = None,
    xy=None,
    robot_kwargs: dict | None = None,
    on_step=None,
) -> dict:
    """``follow_route`` for the Go1: the policy is steered with turn-rate commands toward the
    route's pure-pursuit point. Same fall/stall stand-up rules and result row. ``policy`` is
    ``pretrained`` or a fine-tuned ``.pt`` file; ``video`` collects frames if a list.
    ``noise`` adds Playground's sensor noise, drawn from ``seed``; without it the policy and
    the physics are deterministic and every seed gives the same run. ``speed`` is the forward
    command in m/s (default ``ROUTE_SPEED_MPS``). The row also lists where each fall and stall
    happened (``events``: kind, meters along the route, x, y), the joint energy (``energy_j``,
    the ``configs/metrics.yaml`` definition at control rate) and the hottest joint's peak
    running RMS torque (``peak_rms_nm``, robots with the heat model). ``xy`` follows these
    route points (robot frame, meters) on the job's corridor instead of the named route.
    ``robot_kwargs`` go to the robot factory (what-ifs such as ``motor_rated_nm``).
    ``on_step(env)`` is called after every control step (extra logging, e.g. a power model);
    its ``result()``, if it has one, is added to the row as ``on_step``."""
    from pace.registry import ROBOTS, WALKERS
    from pace.sim.go1 import FALL_UPRIGHT, ROUTE_SPEED_MPS, route_command

    speed = ROUTE_SPEED_MPS if speed is None else float(speed)

    tile, named_xy, info = quincy_job(job, route)
    if xy is None:
        xy = named_xy
    else:
        xy = np.asarray(xy, dtype=float)
        info = {**info, "p_fall": float("nan")}  # the stand-in planner's estimate is for its route
    env, _ = ROBOTS.get(robot)(
        load_frac,
        terrain=tile,
        max_steps=10**9,
        payload_layout=payload_layout,
        visual=video is not None,
        noise=noise,
        **(robot_kwargs or {}),
    )  # no textures unless recording

    walker = WALKERS.get("go1_ppo")(env, policy)
    follower = RouteFollower(xy)
    dt = env.dt
    env.reset(seed=seed)
    falls = stalls = k = 0
    walked = assisted = energy = peak = 0.0
    heat = getattr(env, "heat", None) if getattr(env, "motor_rated_nm", None) else None
    stall_i, stall_t = 0, 0.0
    events: list[tuple[str, float, float, float]] = []

    def stand_up(kind: str):
        nonlocal assisted, stall_i, stall_t
        x, y = (float(v) for v in env.data.qpos[:2])
        events.append((kind, round(float(follower.s[follower.i]), 1), round(x, 1), round(y, 1)))
        before = float(follower.s[follower.i])
        p = follower.restart_point()
        assisted += float(follower.s[follower.i]) - before
        env.place(float(p[0]), float(p[1]), follower.target_yaw(p))
        stall_i, stall_t = follower.i, 0.0

    try:
        while k < max_steps:
            command = route_command(env, follower, speed)
            if follower.done:
                break
            if follower.i != stall_i:
                stall_i, stall_t = follower.i, 0.0
            stall_t += dt
            if stall_t >= STALL_S:
                stalls += 1
                stand_up("stall")
                command = route_command(env, follower, speed)
            env.set_command(command)
            before = env.data.qpos[:2].copy()
            env.step(walker.act())
            k += 1
            walked += float(np.linalg.norm(env.data.qpos[:2] - before))
            energy += float(np.sum(np.abs(env.data.qfrc_actuator[6:] * env.data.qvel[6:]))) * dt
            if on_step is not None:
                on_step(env)
            if heat is not None:
                peak = max(peak, float(np.sqrt(env.heat.max())))
            if video is not None and k % 4 == 0:
                video.append(env.render())
            if env.upright() < FALL_UPRIGHT:
                falls += 1
                if video is not None:
                    video.extend([env.render()] * 10)
                stand_up("fall")
        length = follower.length_m
        return {
            "job": job, "route": route, "gait": f"go1_{Path(policy).stem}",
            "load_frac": float(load_frac), "seed": int(seed), "reached": bool(follower.done),
            "time_min": round(k * dt / 60, 2), "falls": falls, "stalls": stalls,
            "route_m": round(length, 1), "walked_m": round(walked, 1),
            "assisted_m": round(assisted, 1), "unaided_frac": round(1 - assisted / length, 3),
            "plan_p_fall": round(float(info["p_fall"]), 4),
            "speed_mps": speed, "noise": bool(noise), "events": events,
            "energy_j": round(energy, 1), "peak_rms_nm": round(peak, 1),
        } | ({"on_step": on_step.result()} if hasattr(on_step, "result") else {})  # fmt: skip
    finally:
        env.close()


def _follow_route_go1_job(job: tuple) -> dict:
    return follow_route_go1(*job)


def _follow_route_job(job: tuple) -> dict:
    """Module-level so worker processes can run it."""
    return follow_route(*job)


def route_grid(job, routes, gaits, loads, seeds, max_steps=ROUTE_MAX_STEPS, workers=1,
               robot="leaper_phys", preset="medium") -> list[dict]:  # fmt: skip
    """Every gait x route x load x seed for one job, in that order, over ``workers``."""
    from pace.parallel import map_jobs

    jobs = [
        (job, r, float(load), int(s), g, max_steps, robot, preset)
        for g in gaits for r in routes for load in loads for s in seeds
    ]  # fmt: skip
    return map_jobs(_follow_route_job, jobs, workers)
