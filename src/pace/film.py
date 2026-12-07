"""Presentation videos: a walker on its route, drawn with the cinematic look and a live HUD.

Concept: the demos in ``pace.demo`` show *what* happens (falls, arrivals); a film also shows
*why*. Each frame uses ``pace.sim.look`` (sky, sun, soft shadows, a smooth follow camera) and
draws the balance markers of ``pace.sim.balance``: the centre of mass, the box the four feet
span, the feet in contact, contact force arrows and the capture point. A heads-up display
reads the same numbers: load, speed, joint power, the hottest motor against its rated torque,
tilt and the capture-point margin, with a top-down "balance radar" and a 10 s strip chart of
the margin. The physics is the demo's, step for step. Simulation only.

``pace film carrier --seconds 30`` writes ``data/interim/films/carrier.mp4``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pace.paths import INTERIM

FILMS = INTERIM / "films"
FPS = 30
MAX_GEOM = 12000  # robot + markers + the height network (pace.sim.look.SensorOverlay)
STRIP_S = 10.0
FONT_PX = 22
PUSH_EVERY_S, PUSH_S = 3.0, 0.1


@dataclass
class Shot:
    width: int = 1280
    height: int = 720
    seconds: float = 30.0
    speed: float = 1.0  # simulated seconds per video second
    skip_s: float = 0.0  # simulated seconds walked before filming starts
    orbit_deg_per_s: float = 0.0  # slow orbit around the robot
    forces: bool = True
    overlay: bool = True
    hud: bool = True
    sensors: bool = True  # height network + IMU (pace.sim.look.SensorOverlay)
    push_mps: float = 0.0  # shove the robot sideways every PUSH_EVERY_S by this velocity change
    elevation_deg: float = -14.0  # camera pitch (more negative: more from above)
    distance_x: float = 0.85  # camera distance, x the panel's camera distance
    io_panel: bool = True  # the walker inputs -> outputs panel (top right)
    fps: int = FPS
    draft: bool = False  # smaller shadow map and less anti-aliasing: renders about 3x faster


def _font(px: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def _bold(px: int):
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def _rgb(rgba) -> tuple[int, int, int]:
    return tuple(int(255 * c) for c in rgba[:3])


class Hud:
    """Draws the heads-up display onto a rendered frame (a PIL image)."""

    def __init__(self, title: str, status: str, width: int, height: int):
        self.title, self.status = title, status
        self.w, self.h = width, height
        k = height / 720
        self.k = k
        self.f = _font(int(FONT_PX * k))
        self.fs = _font(int(0.75 * FONT_PX * k))
        self.fb = _bold(int(1.15 * FONT_PX * k))
        self.margins: deque = deque()

    def draw(
        self,
        img,
        rows: list[tuple[str, str, tuple]],
        b,
        yaw: float,
        t_s: float,
        heat: tuple[float, float] | None,
        env=None,
    ) -> None:
        from PIL import ImageDraw

        d = ImageDraw.Draw(img, "RGBA")
        k = self.k
        pad = int(16 * k)
        # title bar
        d.rectangle([0, 0, self.w, int(70 * k)], fill=(12, 16, 24, 170))
        d.text((pad, int(8 * k)), self.title, font=self.fb, fill=(255, 255, 255))
        d.text((pad, int(42 * k)), self.status, font=self.fs, fill=(255, 196, 90))
        # numbers panel
        x0, y0 = pad, int(84 * k)
        line = int(30 * k)
        pw = int(330 * k)
        ph = line * len(rows) + int(14 * k) + (int(36 * k) if heat else 0)
        d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=int(10 * k), fill=(12, 16, 24, 165))
        y = y0 + int(8 * k)
        for label, value, color in rows:
            d.text((x0 + int(12 * k), y), label, font=self.f, fill=(190, 198, 210))
            vw = d.textlength(value, font=self.f)
            d.text((x0 + pw - int(12 * k) - vw, y), value, font=self.f, fill=color)
            y += line
        if heat:  # hottest motor: running RMS torque against the rated torque
            used, rated = heat
            frac = float(np.clip(used / rated, 0, 1.2))
            bx0, bx1 = x0 + int(12 * k), x0 + pw - int(12 * k)
            by = y + int(6 * k)
            d.text((bx0, y - int(4 * k)), "hottest motor", font=self.fs, fill=(190, 198, 210))
            by += int(14 * k)
            d.rounded_rectangle(
                [bx0, by, bx1, by + int(10 * k)], radius=int(5 * k), fill=(60, 66, 80, 255)
            )
            col = (90, 200, 120) if frac < 0.8 else (255, 184, 40) if frac < 1.0 else (240, 70, 50)
            d.rounded_rectangle(
                [bx0, by, bx0 + int((bx1 - bx0) * min(frac, 1.0)), by + int(10 * k)],
                radius=int(5 * k),
                fill=col,
            )
        self._radar(d, b, yaw)
        if env is not None:
            self._io(d, env)
        self._strip(d, b, t_s)

    def _io(self, d, env) -> None:
        """What goes into the walker's network and what comes out, this control step: the
        height scan as it was read (heights relative to standing, dropped returns grey), the
        tilt and turn rate from the IMU, the command, and the 12 joint-target outputs."""
        k = self.k
        pw, x1 = int(360 * k), self.w - int(16 * k)
        x0, y0 = x1 - pw, int(84 * k)
        cell = int(20 * k)
        has_scan = bool(getattr(env, "height_scan", False))
        ph = int(326 * k) if has_scan else int(206 * k)
        d.rounded_rectangle([x0, y0, x1, y0 + ph], radius=int(10 * k), fill=(12, 16, 24, 165))
        y = y0 + int(8 * k)
        d.text(
            (x0 + int(12 * k), y),
            "walker inputs -> outputs (this step)",
            font=self.fs,
            fill=(220, 226, 236),
        )
        y += int(26 * k)
        if has_scan:
            from pace.sim.go1 import SCAN_X, SCAN_Y

            grid = np.asarray(env._scan).reshape(SCAN_Y.size, SCAN_X.size)
            gx0 = x0 + int(12 * k)
            d.text(
                (gx0, y),
                "height scan vs standing, 35 pts, 10 Hz",
                font=self.fs,
                fill=(170, 178, 192),
            )
            y += int(22 * k)
            for r in range(SCAN_Y.size):
                for c in range(SCAN_X.size):
                    v = float(grid[SCAN_Y.size - 1 - r, c])  # left side of the robot on top
                    if v == 0.0:
                        col = (90, 96, 110, 255)
                    else:  # ground higher than standing (v < 0) -> warm; lower -> cool
                        t = float(np.clip(-v / 0.15, -1, 1))
                        col = (
                            int(120 + 120 * max(t, 0)),
                            int(170 - 60 * abs(t)),
                            int(120 + 120 * max(-t, 0)),
                            255,
                        )
                    # columns run from behind (left) to ahead (right) of the robot
                    cx = gx0 + c * (cell + 2)
                    cy = y + r * (cell + 2)
                    d.rectangle([cx, cy, cx + cell, cy + cell], fill=col)
            lx = gx0 + SCAN_X.size * (cell + 2) + int(8 * k)
            d.text((lx, y), "ahead ->", font=self.fs, fill=(170, 178, 192))
            d.text((lx, y + int(22 * k)), "warm: ground nearer", font=self.fs, fill=(230, 160, 120))
            d.text(
                (lx, y + int(44 * k)), "cool: ground farther", font=self.fs, fill=(140, 170, 235)
            )
            d.text((lx, y + int(66 * k)), "grey: dropped", font=self.fs, fill=(150, 156, 170))
            y += SCAN_Y.size * (cell + 2) + int(8 * k)
        g = env.gravity()
        gyro = env.sensor("gyro")
        cmd = env.command
        d.text(
            (x0 + int(12 * k), y),
            f"IMU tilt {g[0]:+.2f} {g[1]:+.2f}  turn {gyro[2]:+.2f} rad/s",
            font=self.fs,
            fill=(220, 226, 236),
        )
        y += int(22 * k)
        d.text(
            (x0 + int(12 * k), y),
            f"command {cmd[0]:.1f} m/s fwd, {cmd[2]:+.2f} rad/s turn",
            font=self.fs,
            fill=(220, 226, 236),
        )
        y += int(28 * k)
        d.text(
            (x0 + int(12 * k), y),
            "12 joint targets (hip, thigh, knee per leg)",
            font=self.fs,
            fill=(170, 178, 192),
        )
        y += int(22 * k)
        act = np.asarray(env.last_act, float)
        bw = int((pw - int(24 * k)) / 12) - 2
        mid = y + int(28 * k)
        for i, a in enumerate(act[:12]):
            bx = x0 + int(12 * k) + i * (bw + 2) + (i // 3) * 0
            h = int(26 * k * float(np.clip(a, -1, 1)))
            col = (120, 200, 255) if a >= 0 else (255, 170, 90)
            d.rectangle([bx, min(mid, mid - h), bx + bw, max(mid, mid - h)], fill=col)
        d.line([(x0 + int(12 * k), mid), (x1 - int(12 * k), mid)], fill=(120, 130, 150), width=1)
        for leg, name in enumerate(("FR", "FL", "RR", "RL")):
            bx = x0 + int(12 * k) + leg * 3 * (bw + 2)
            d.text((bx + bw, mid + int(30 * k)), name, font=self.fs, fill=(150, 156, 170))

    def _radar(self, d, b, yaw: float) -> None:
        """Top-down view in the robot's frame: foot box, feet down, COM and capture point."""
        from pace.sim.look import margin_rgba

        k = self.k
        r = int(110 * k)
        cx, cy = self.w - r - int(24 * k), self.h - r - int(24 * k)
        d.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            fill=(12, 16, 24, 165),
            outline=(120, 130, 150, 200),
            width=max(1, int(2 * k)),
        )
        c, s = np.cos(-yaw), np.sin(-yaw)
        rot = np.array([[c, -s], [s, c]])
        rel = lambda p: rot @ (np.asarray(p[:2]) - b.com[:2])  # noqa: E731
        feet = np.array([rel(f) for f in b.feet])
        span = max(float(np.abs(feet).max()) * 1.6, 0.25)
        px = lambda v: (cx - v[1] / span * r, cy - v[0] / span * r)  # noqa: E731 (x fwd = up)
        box = [px(feet[i]) for i in (0, 1, 3, 2)]
        col = _rgb(margin_rgba(b.capture_margin_m))
        d.polygon(box, outline=(*col, 255), fill=(*col, 50), width=max(1, int(3 * k)))
        for i, f in enumerate(feet):
            x, y = px(f)
            rr = int(7 * k)
            d.ellipse(
                [x - rr, y - rr, x + rr, y + rr],
                fill=(255, 255, 255, 255) if b.contact[i] else (110, 118, 135, 255),
            )
        cpx = px(rel(b.capture))
        com = (cx, cy)
        d.line([com, cpx], fill=(64, 190, 255, 255), width=max(1, int(3 * k)))
        rr = int(6 * k)
        d.ellipse([cpx[0] - rr, cpx[1] - rr, cpx[0] + rr, cpx[1] + rr], fill=(64, 190, 255, 255))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 255, 255, 255))
        d.text(
            (cx - r, cy - r - int(26 * k)),
            "balance radar (top view)",
            font=self.fs,
            fill=(220, 226, 236),
        )

    def _strip(self, d, b, t_s: float) -> None:
        """Capture-point margin over the last ``STRIP_S`` seconds."""
        k = self.k
        self.margins.append((t_s, b.capture_margin_m))
        while self.margins and self.margins[0][0] < t_s - STRIP_S:
            self.margins.popleft()
        x0, x1 = int(16 * k), int(560 * k)
        y1 = self.h - int(20 * k)
        y0 = y1 - int(110 * k)
        d.rounded_rectangle(
            [x0, y0 - int(28 * k), x1, y1], radius=int(10 * k), fill=(12, 16, 24, 165)
        )
        d.text(
            (x0 + int(12 * k), y0 - int(24 * k)),
            "capture-point margin, last 10 s (cm, + = inside the feet)",
            font=self.fs,
            fill=(220, 226, 236),
        )
        lo, hi = -0.15, 0.25
        span = y1 - y0 - int(16 * k)

        def ymap(m):
            return y1 - int(8 * k) - (np.clip(m, lo, hi) - lo) / (hi - lo) * span

        d.line([(x0 + 8, ymap(0)), (x1 - 8, ymap(0))], fill=(200, 80, 70, 200), width=1)
        d.line([(x0 + 8, ymap(0.05)), (x1 - 8, ymap(0.05))], fill=(240, 180, 60, 120), width=1)
        if len(self.margins) > 1:
            pts = [
                (x0 + 8 + (t - (t_s - STRIP_S)) / STRIP_S * (x1 - x0 - 16), ymap(m))
                for t, m in self.margins
            ]
            d.line(pts, fill=(64, 190, 255, 255), width=max(1, int(2 * k)))


def _push_force(panel, env, push_mps: float) -> np.ndarray:
    """A sideways shove every ``PUSH_EVERY_S`` (alternating left and right), as a force held
    for ``PUSH_S`` that changes the whole robot's velocity by ``push_mps``."""
    every, hold = int(PUSH_EVERY_S / panel.dt), max(1, int(PUSH_S / panel.dt))
    k = panel.k % every
    if k >= hold or panel.k < every:
        return np.zeros(3)
    d = panel.data
    yaw = float(
        np.arctan2(
            2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]),
            1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2),
        )
    )
    side = 1.0 if (panel.k // every) % 2 else -1.0
    f = float(env.model.body_mass.sum()) * push_mps / PUSH_S
    return side * f * np.array([-np.sin(yaw), np.cos(yaw), 0.0])


def _push_arrow(scene, at, force, scale: float) -> None:
    """A red arrow into the trunk showing the last shove."""
    import mujoco

    n = float(np.linalg.norm(force))
    if n == 0 or scene.ngeom >= scene.maxgeom:
        return
    u = force / n
    start = np.asarray(at) - u * 0.9 * scale + np.array([0, 0, 0.1 * scale])
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([0.95, 0.15, 0.15, 1.0], np.float32),
    )
    mujoco.mjv_connector(
        g,
        mujoco.mjtGeom.mjGEOM_ARROW,
        0.04 * scale,
        start,
        np.asarray(at) - u * 0.25 * scale + np.array([0, 0, 0.1 * scale]),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def film(panel, shot: Shot, title: str, status: str, out: Path, echo=print) -> Path:
    """Render ``panel`` (a ``pace.demo.WalkerPanel`` built with ``cinematic=True``) to ``out``."""
    import imageio
    import mujoco
    from PIL import Image

    from pace.demo import _route_points, coarse_ground
    from pace.play import draw_route
    from pace.sim.balance import measure
    from pace.sim.go1 import FALL_UPRIGHT
    from pace.sim.look import (
        BalanceOverlay,
        FollowCamera,
        SensorOverlay,
        margin_rgba,
    )

    env, m, d = panel.env, panel.model, panel.data
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), shot.width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), shot.height)
    with coarse_ground(m):
        renderer = mujoco.Renderer(m, shot.height, shot.width, max_geom=MAX_GEOM)
    opt = mujoco.MjvOption()
    if shot.forces:
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
    cam = FollowCamera(distance=panel.camera_m * shot.distance_x, elevation=shot.elevation_deg)
    overlay = BalanceOverlay(scale=float(env.scale))
    sensors = SensorOverlay(scale=float(env.scale))
    hud = Hud(title, status, shot.width, shot.height)
    route = _route_points(panel)
    fps = shot.fps
    if shot.draft:
        m.vis.quality.shadowsize, m.vis.quality.offsamples = 2048, 2
    steps_per_frame = max(1, round(shot.speed / fps / panel.dt))
    for _ in range(int(shot.skip_s / panel.dt)):
        panel.step()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(shot.seconds * fps)
    writer = imageio.get_writer(
        out,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=8,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )
    payload_kg = (
        float(m.body_mass[env.payload_id]) if getattr(env, "payload_id", None) is not None else 0.0
    )
    last_push = (np.zeros(3), -(10**9))
    try:
        for f in range(n_frames):
            power = []
            for _ in range(steps_per_frame):
                if shot.push_mps > 0:
                    push = _push_force(panel, env, shot.push_mps)
                    d.xfrc_applied[env.trunk, :3] = push
                    if np.any(push):
                        last_push = (push.copy(), panel.k)
                panel.step()
                power.append(float(np.sum(np.abs(d.actuator_force * d.qvel[env.vj]))))
            b = measure(env)
            yaw = float(
                np.arctan2(
                    2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]),
                    1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2),
                )
            )
            t_s = panel.k * panel.dt
            c = cam.update(b.com, yaw, shot.orbit_deg_per_s * f / fps)
            renderer.update_scene(d, c, opt)
            here = int(np.argmin(np.linalg.norm(route[:, :2] - b.com[:2], axis=1)))
            near = route[here : here + 60]  # the next ~30 m of the route
            if len(near) > 1:
                draw_route(
                    renderer.scene, near, rgba=(0.15, 0.55, 1.0, 0.55), width=0.012 * env.scale
                )
            if shot.overlay:
                overlay.draw(renderer.scene, b, panel.ground_z)
            if shot.sensors:
                sensors.draw(renderer.scene, env)
            if hasattr(panel, "draw_extra"):  # e.g. pace.chaos: tracks, bubble, planned path
                panel.draw_extra(renderer.scene)
            if shot.push_mps > 0 and panel.k - last_push[1] < int(0.6 / panel.dt):
                _push_arrow(renderer.scene, d.xpos[env.trunk], last_push[0], env.scale)
            img = Image.fromarray(renderer.render())
            if shot.hud:
                speed = float(np.linalg.norm(b.com_vel[:2]))
                fell = env.upright() < FALL_UPRIGHT
                rows = [
                    ("load", f"{payload_kg:.0f} kg", (255, 255, 255)),
                    ("speed", f"{speed:.2f} m/s", (255, 255, 255)),
                    ("joint power", f"{np.mean(power) / 1000:.2f} kW", (255, 255, 255)),
                    ("tilt", f"{b.tilt_deg:.1f} deg", (255, 255, 255)),
                    (
                        "capture margin",
                        f"{100 * b.capture_margin_m:+.0f} cm",
                        _rgb(margin_rgba(b.capture_margin_m)),
                    ),
                    ("route", f"{panel.route_at_m:.0f} / {panel.route_m:.0f} m", (255, 255, 255)),
                    (
                        "falls",
                        f"{panel.falls}{'  FALL' if fell else ''}",
                        (240, 70, 50) if panel.falls else (255, 255, 255),
                    ),
                ]
                if hasattr(panel, "hud_rows"):
                    rows += panel.hud_rows()
                heat = None
                if getattr(env, "motor_rated_nm", None):
                    heat = (float(np.sqrt(env.heat.max())), float(env.motor_rated_nm))
                hud.draw(img, rows, b, yaw, t_s, heat, env if shot.io_panel else None)
            writer.append_data(np.asarray(img))
            if f % (fps * 5) == 0:
                echo(f"  frame {f}/{n_frames}  sim {t_s:.1f} s  falls {panel.falls}")
            if panel.done:
                break
    finally:
        writer.close()
        renderer.close()
    return out


def film_demo(name: str, shot: Shot | None = None, out: Path | None = None, echo=print) -> Path:
    """Film the first run of demo ``name`` from ``pace.demo.DEMOS``."""
    from pace.demo import DEMOS, WalkerPanel

    shot = shot or Shot()
    demo = DEMOS[name]
    run = demo.runs[0]
    panel = WalkerPanel(run, cinematic=True)
    try:
        title = f"{demo.title}  |  {run.label}"
        if shot.push_mps > 0:
            title = f"{demo.title}  |  shoved {shot.push_mps:g} m/s every {PUSH_EVERY_S:g} s"
        return film(panel, shot, title, demo.status, out or FILMS / f"{name}.mp4", echo=echo)
    finally:
        panel.close()
