"""Chaos runs: the heavy carrier walks job A while obstacles appear on and cross its route.

``ChaosPanel`` is ``pace.demo.WalkerPanel`` with ``pace.sim.chaos`` switched on: a
``ChaosField`` spawns the events, the lidar and tracker see them, and in the avoiding modes the
``Avoider`` replaces plain route following. ``trip`` walks one trip and counts what happened;
``pace chaos`` runs trips for every mode and chaos density and charts the rates. Simulation
only: the obstacles, the obstacle lidar and the carrier are hypothetical.

Modes:
- ``blind``: follows the route and ignores the obstacles (what the carrier did before).
- ``static``: avoids, but treats every obstacle as standing still (no velocity estimate).
- ``predict``: avoids where obstacles will be, hit price of the robot without load.
- ``pace``: avoids where obstacles will be, hit price scaled by the load (the PACE bubble).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pace.demo import Run, WalkerPanel

MODES = ("blind", "static", "predict", "pace")
MODE_LABELS = {
    "blind": "Blind: follows route",
    "static": "Avoids, no motion estimate",
    "predict": "Avoids predicted paths",
    "pace": "PACE: + load-priced bubble",
}
DENSITIES = (0.0, 0.5, 1.0, 2.0)  # chaos events per 10 m of route
TRIP_M = 120.0  # trips walk the first stretch of job A's least-cost route
HIT_FALL_S = 3.0  # a fall this soon after a hit counts as caused by it
STATUS = "SIMULATION ONLY | HYPOTHETICAL ROBOT, OBSTACLES AND LIDAR | PRELIMINARY"


@dataclass(frozen=True)
class ChaosSetup:
    mode: str = "pace"
    per_10m: float = 1.0
    payload_kg: float = 110.0
    seed: int = 800
    trip_m: float = TRIP_M
    showcase: bool = False  # one of each obstacle kind in turn, for films (ignores per_10m)


class ChaosPanel(WalkerPanel):
    """A carrier on job A with chaos events, stepping like ``WalkerPanel``."""

    def __init__(self, setup: ChaosSetup, run: Run | None = None, **env_extra):
        from pace.sim.chaos import (
            ROBOT_RADIUS_M,
            Avoider,
            ObstacleLidar,
            Tracker,
            draw_events,
            payload_factor,
            showcase_events,
        )

        if setup.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.setup = setup
        run = run or Run("Heavy carrier, lidar walker", "carrier", "", payload_kg=setup.payload_kg,
                         seed=setup.seed)  # fmt: skip
        super().__init__(run, chaos=True, **env_extra)
        self.xy = _cut(self.xy, setup.trip_m)
        from pace.core.geometry import RouteFollower

        self.follower = RouteFollower(self.xy)
        rng = np.random.default_rng(setup.seed + 7)
        self.rng = rng
        self.events = (
            showcase_events() if setup.showcase else draw_events(rng, self.follower.length_m,
                                                                 setup.per_10m)
        )  # fmt: skip
        self.robot_r = ROBOT_RADIUS_M * float(self.env.scale)
        self.factor = payload_factor(float(self.env.robot_kg), setup.payload_kg)
        self.avoider = Avoider(
            self.robot_r,
            factor=self.factor if setup.mode == "pace" else 1.0,
            predict=setup.mode in ("predict", "pace"),
            ground_price=self.ground_price,
        )
        self.lidar = ObstacleLidar(self.model, self.data, self.env.trunk, self.env.scale, rng)
        self.tracker = Tracker()
        self.tracks: list = []
        self.fall_times: list[float] = []
        self._cmd = np.array([0.8, 0.0, 0.0])
        self.restart(setup.seed)

    def restart(self, seed: int) -> None:
        super().restart(seed)
        if not hasattr(self, "events"):  # the base class restarts before the field exists
            return
        from pace.sim.chaos import ChaosField

        for e in self.events:
            e.slot, e.done, e.hit, e.hit_t, e.skipped = -1, False, False, None, False
            e.travelled_m, e.min_clear_m = 0.0, np.inf
        self.field = ChaosField(self.model, self.data, self.xy, self.env.ground_z, self.events,
                                self.dt)  # fmt: skip
        self.tracker.__init__()
        self.fall_times = []

    def ground_price(self, pts: np.ndarray) -> np.ndarray:
        """The route planner's price per meter of ground at world points: lambda x -ln(1 - p)
        per ``ROUTE_CELL_M`` cell, with p from the slope over one cell (``pace.play``)."""
        from pace.play import ROUTE_CELL_M, ROUTE_LAMBDA_M, illustrative_risk
        from pace.sim.go1 import start_x

        t = self.env.terrain
        x, y = pts[:, 0] + start_x(t, self.env.start), pts[:, 1]
        h = ROUTE_CELL_M / 2
        gx = (t.height_at(x + h, y) - t.height_at(x - h, y)) / ROUTE_CELL_M
        gy = (t.height_at(x, y + h) - t.height_at(x, y - h)) / ROUTE_CELL_M
        p = illustrative_risk(np.degrees(np.arctan(np.hypot(gx, gy))))
        return ROUTE_LAMBDA_M * -np.log1p(-p) / ROUTE_CELL_M

    @property
    def t(self) -> float:
        return self.k * self.dt

    def _stand_up(self) -> None:
        """Stand up 1 m further on (``WalkerPanel``), but never inside an obstacle."""
        for _ in range(20):
            p = self.follower.restart_point()
            if not self.field.blocked(p, self.robot_r + 0.3):
                break
        self.env.place(float(p[0]), float(p[1]), self.follower.target_yaw(p))
        self._stall_i, self._stall_t = self.follower.i, 0.0

    def _plan(self) -> np.ndarray:
        from pace.core.geometry import yaw_of
        from pace.sim.go1 import route_command

        command = np.asarray(route_command(self.env, self.follower), float)
        if self.setup.mode == "blind":
            return command
        f = self.follower
        j = int(np.searchsorted(f.s, f.s[f.i] + f.LOOKAHEAD_M))
        target = f.p[min(j, len(f.p) - 1)]
        if not self.tracks:
            return command
        yaw = yaw_of(self.data.qpos[3:7])
        return self.avoider.command(self.data.qpos[:2], yaw, target, self.tracks, command)

    def step(self) -> None:
        from pace.play import STALL_S
        from pace.sim.chaos import LIDAR_EVERY
        from pace.sim.go1 import FALL_UPRIGHT

        if self._fallen:
            self._fallen = False
            self._stand_up()
        if self.done:
            return
        self.field.step(self.route_at_m, self.t)
        if self.k % LIDAR_EVERY == 0:
            pts = self.lidar.scan()
            self.tracks = self.tracker.update(pts, self.lidar.origin[:2], self.t)
            self._cmd = self._plan()
        if self.follower.done:
            return
        if self.follower.i != self._stall_i:
            self._stall_i, self._stall_t = self.follower.i, 0.0
        self._stall_t += self.dt
        if self._stall_t >= STALL_S:
            self.stalls += 1
            self._stand_up()
        self.env.set_command(self._cmd)
        before = self.data.qpos[:2].copy()
        self.env.step(self.walker.act())
        self.k += 1
        self.walked_m += float(np.linalg.norm(self.data.qpos[:2] - before))
        if self.env.upright() < FALL_UPRIGHT:
            self.falls += 1
            self.fall_times.append(self.t)
            self._fallen = True

    # -- drawing (films) ----------------------------------------------------------------
    def draw_extra(self, scene) -> None:
        """What the robot knows: lidar returns (small white dots), each track as a ring on the
        ground (amber = moving, white = still) with its velocity arrow and where it will be in
        1 and 2 s (faint rings), the safety bubble around the robot and the planned path."""
        import mujoco

        from pace.sim.chaos import bubble_m
        from pace.sim.look import _add, _line

        sph = mujoco.mjtGeom.mjGEOM_SPHERE
        for p in self.lidar.points[::2]:
            _add(scene, sph, [0.025, 0, 0], p, (1.0, 1.0, 1.0, 0.7))
        lift = 0.04
        for tr in self.tracks:
            if tr.hits < 2:
                continue
            moving = tr.moving and self.setup.mode in ("predict", "pace")
            rgba = (1.0, 0.72, 0.15, 0.95) if moving else (0.95, 0.95, 0.95, 0.8)
            self._ring(scene, tr.pos, tr.radius, rgba, lift)
            if moving:
                for k in (1.0, 2.0):
                    self._ring(scene, tr.pos + tr.vel * k, tr.radius, (1.0, 0.72, 0.15, 0.35), lift)
                a = np.append(tr.pos, self.env.ground_z(*tr.pos) + lift + 0.5)
                b = a + np.append(tr.vel * 1.0, 0.0)
                _line(scene, a, b, (1.0, 0.72, 0.15, 0.95), 0.015)
        if self.setup.mode != "blind":
            me = self.data.qpos[:2]
            clear = self.avoider.min_clear
            rgba = (0.2, 0.85, 0.4, 0.9) if clear > 0.5 else (1.0, 0.72, 0.15, 0.9)
            if clear < 0.15:
                rgba = (0.95, 0.25, 0.2, 0.95)
            r = self.robot_r + bubble_m(self.avoider.factor)
            self._ring(scene, me, r, rgba, lift)
            path = self.avoider.best_path[::3]
            if len(path) > 1:
                pts = [np.append(q, self.env.ground_z(*q) + lift) for q in path]
                for a, b in zip(pts[:-1], pts[1:], strict=True):
                    _line(scene, a, b, (0.2, 0.85, 0.4, 0.8), 0.025)

    def _ring(self, scene, xy, r: float, rgba, lift: float, n: int = 28) -> None:
        from pace.sim.look import _line

        ang = np.linspace(0, 2 * np.pi, n + 1)
        pts = [np.array([xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), 0.0]) for a in ang]
        for p in pts:
            p[2] = self.env.ground_z(p[0], p[1]) + lift
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            _line(scene, a, b, rgba, 0.018)

    def hud_rows(self) -> list[tuple[str, str, tuple]]:
        white = (255, 255, 255)
        seen = sum(e.slot >= 0 for e in self.events)
        hits = sum(e.hit for e in self.events)
        moving = sum(tr.moving for tr in self.tracks)
        return [
            ("obstacles so far", f"{seen}", white),
            ("tracked now", f"{len(self.tracks)} ({moving} moving)", white),
            ("obstacles hit", f"{hits}", (240, 70, 50) if hits else white),
        ]

    def extra(self) -> str:
        hits = sum(e.hit for e in self.events)
        seen = sum(e.slot >= 0 for e in self.events)
        return f"chaos {seen} events, {hits} hits"


def film_chaos(setup: ChaosSetup, shot, out, echo=print):
    """Film one chaos trip with ``pace.film`` (cinematic look, HUD, the overlay above)."""
    from pace.film import film

    panel = ChaosPanel(setup, cinematic=True)
    try:
        title = f"Chaos on the route  |  {MODE_LABELS[setup.mode]}  |  {setup.payload_kg:g} kg"
        return film(panel, shot, title, STATUS, out, echo=echo)
    finally:
        panel.close()


def _cut(xy: np.ndarray, length_m: float) -> np.ndarray:
    """The first ``length_m`` of a route."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return xy[: max(2, int(np.searchsorted(s, length_m)) + 1)]


def trip(job: tuple) -> dict:
    """One trip: ``job = (ChaosSetup, max_s)``. Returns counts for the trip."""
    setup, max_s = job
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    p = ChaosPanel(setup, visual=False)
    n = int(max_s / p.dt)
    for _ in range(n):
        p.step()
        if p.done:
            break
    ev = [e for e in p.events if e.slot >= 0 or e.skipped]
    met = [e for e in ev if not e.skipped]
    hits = [e for e in met if e.hit]
    hit_falls = sum(
        any(0 <= ft - e.hit_t <= HIT_FALL_S for ft in p.fall_times) for e in hits
    )  # fmt: skip
    clear = [e.min_clear_m for e in met if np.isfinite(e.min_clear_m)]
    row = {
        "mode": setup.mode,
        "per_10m": setup.per_10m,
        "payload_kg": setup.payload_kg,
        "seed": setup.seed,
        "events": len(met),
        "skipped": len(ev) - len(met),
        "moving_events": sum(e.kind in ("rock", "walker", "cart") for e in met),
        "hits": len(hits),
        "moving_hits": sum(e.kind in ("rock", "walker", "cart") for e in hits),
        "falls": p.falls,
        "hit_falls": int(hit_falls),
        "stalls": p.stalls,
        "done": bool(p.done),
        "route_m": float(p.route_m),
        "at_m": float(p.route_at_m),
        "walked_m": float(p.walked_m),
        "time_s": float(p.t),
        "median_clear_m": float(np.median(clear)) if clear else float("nan"),
        "hits_by_kind": {k: sum(e.kind == k for e in hits) for k in {e.kind for e in met}},
    }
    p.close()
    return row


def summarize(rows: list[dict]) -> list[dict]:
    """One line per (mode, density, load): hit, fall and finish rates over trips."""
    out = []
    keys = list(dict.fromkeys((r["mode"], r["per_10m"], r["payload_kg"]) for r in rows))
    for mode, dens, kg in keys:
        rs = [r for r in rows if (r["mode"], r["per_10m"], r["payload_kg"]) == (mode, dens, kg)]
        ev = sum(r["events"] for r in rs)
        hits = sum(r["hits"] for r in rs)
        out.append(
            {
                "mode": mode,
                "per_10m": dens,
                "payload_kg": kg,
                "trips": len(rs),
                "events": ev,
                "hits": hits,
                "avoid_rate": (1 - hits / ev) if ev else float("nan"),
                "moving_hits": sum(r["moving_hits"] for r in rs),
                "moving_events": sum(r["moving_events"] for r in rs),
                "falls": sum(r["falls"] for r in rs),
                "falls_per_trip": float(np.mean([r["falls"] for r in rs])),
                "hit_falls": sum(r["hit_falls"] for r in rs),
                "finished": sum(r["done"] for r in rs),
                "stalls": sum(r["stalls"] for r in rs),
                "time_s": float(np.mean([r["time_s"] for r in rs])),
                "detour_pct": float(
                    100 * np.mean([r["walked_m"] / max(r["at_m"], 1) - 1 for r in rs])
                ),
                "median_clear_m": _nanmedian([r["median_clear_m"] for r in rs]),
            }
        )
    return out


def _nanmedian(xs) -> float:
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.median(xs)) if xs else float("nan")


def plot_summary(summary: list[dict], path, title: str, note: str) -> None:
    """Three panels against chaos density, one line per mode: obstacles hit (%), falls per
    trip, and trip time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#1f2430", "#6b7280"
    colors = {"blind": "#9ca3af", "static": "#f59e0b", "predict": "#2f6fdf", "pace": "#16a34a"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    panels = (
        ("obstacles hit (%)", lambda s: 100 * (1 - s["avoid_rate"]) if s["events"] else 0.0),
        ("falls per trip", lambda s: s["falls_per_trip"]),
        ("trip time (s)", lambda s: s["time_s"]),
    )
    for ax, (label, fn) in zip(axes, panels, strict=True):
        for mode in MODES:
            rows = sorted((s for s in summary if s["mode"] == mode), key=lambda s: s["per_10m"])
            if not rows:
                continue
            xs = [s["per_10m"] for s in rows]
            ax.plot(xs, [fn(s) for s in rows], "o-", color=colors[mode], lw=2,
                    label=MODE_LABELS[mode])  # fmt: skip
        ax.set_title(label, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("chaos events per 10 m of route", fontsize=9, color=muted)
        ax.grid(color="#e5e7eb")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=ink)
    fig.text(0.01, 0.01, note, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)
