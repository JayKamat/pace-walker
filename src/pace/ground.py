"""Ground trials: the heavy carrier walking over ice, mud, sand, gravel, loose rock, grass,
puddles, snow, slopes and the edges between them (``pace.sim.ground``), with and without
the slip reflex and before and after training on random ground.

Concept: *adaptation metrics*. A walker adapts to a ground if it keeps its feet (fall rate),
keeps going (speed retention: its speed there / its speed on firm ground), keeps its feet
planted (slip ratio: mean speed of the feet in stance / body speed), does not pay much more
for it (cost of transport ``CoT = E / (m g d)``, the work its motors do per meter per unit
of weight), stays balanced (5th-percentile capture-point margin, ``pace.sim.balance``) and
recovers fast when the ground changes under it (recovery time: after the body crosses onto a
new ground, how long until its 1 s mean speed is back to 80 % of what it was). Fall rates
come with a Wilson 95 % interval, since each is a count out of a few dozen walks.
Simulation only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

STATUS = "SIMULATION ONLY | HYPOTHETICAL ROBOT AND GROUND MODELS | PRELIMINARY"
LIDAR_WALKER = "runs/20261116_001412_go1_finetune/go1_lidar_best.pt"
SPEED = 0.8  # m/s forward command
WALK_S = 20.0
CARRIER_KG = 85.5  # the carrier studies' body mass (pace.demo): load = payload / this


@dataclass(frozen=True)
class Case:
    """One ground setting: ``layout`` names a ``GroundMap`` constructor, ``args`` its
    arguments; ``ramp`` = (uphill deg, cross-slope deg) for a tilted plane, else flat."""

    name: str
    group: str
    layout: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict, hash=False)
    ramp: tuple[float, float] | None = None

    def ground_map(self, seed: int = 0):
        from pace.sim.ground import GroundMap

        if self.layout == "patchwork":
            return GroundMap.patchwork(np.random.default_rng(seed), *self.args, **self.kwargs)
        return getattr(GroundMap, self.layout)(*self.args, **self.kwargs)


def cases() -> list[Case]:
    from pace.sim.ground import KINDS

    out = [Case(k, "surface", "uniform", (k,)) for k in KINDS]
    out += [
        Case("stripes ice|firm 1 m", "edge", "stripes", (("ice", "firm"), 1.0)),
        Case("stripes mud|gravel|ice", "edge", "stripes", (("mud", "gravel", "ice"), 1.5)),
        Case("split ice|firm", "edge", "split", ("ice", "firm")),
        Case("split mud|gravel", "edge", "split", ("mud", "gravel")),
        Case("course (7 grounds)", "edge", "course",
             (("grass", "mud", "sand", "gravel", "puddle", "wet_rock", "loose_rock"), 2.5)),
        Case("patchwork", "edge", "patchwork"),
        Case("ramp 10 deg firm", "slope", "uniform", ("firm",), ramp=(10.0, 0.0)),
        Case("ramp 10 deg wet grass", "slope", "uniform", ("wet_grass",), ramp=(10.0, 0.0)),
        Case("ramp 10 deg mud", "slope", "uniform", ("mud",), ramp=(10.0, 0.0)),
        Case("ramp 15 deg gravel", "slope", "uniform", ("gravel",), ramp=(15.0, 0.0)),
        Case("cross-slope 10 deg wet rock", "slope", "uniform", ("wet_rock",), ramp=(0.0, 10.0)),
        Case("downhill 10 deg sand", "slope", "uniform", ("sand",), ramp=(-10.0, 0.0)),
    ]  # fmt: skip
    return out


@dataclass(frozen=True)
class Mode:
    """A walker: ``policy`` (.pt), with the slip reflex if ``governor`` (``reflex`` = its
    ``SlipGovernor`` settings; empty = the defaults)."""

    name: str
    policy: str
    governor: bool = False
    reflex: tuple = ()  # (field, value) pairs for SlipGovernor
    adapt: str = ""  # ground adaptation module (pace.train.adapt) for a walker with ground
    # inputs; empty = the true ground facts (an oracle, only possible in simulation)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def recovery_times(t, vx, ground, window_s: float = 1.0, frac: float = 0.8) -> list[float]:
    """After every change of the ground under the body: seconds until the ``window_s`` mean
    forward speed is back to ``frac`` of the mean over the ``window_s`` before the change
    (nan if it never is)."""
    t, vx, ground = map(np.asarray, (t, vx, ground))
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.02
    w = max(1, int(round(window_s / dt)))
    mean = np.convolve(vx, np.ones(w) / w, mode="full")[: len(vx)]  # trailing mean
    out = []
    for i in np.flatnonzero(ground[1:] != ground[:-1]) + 1:
        if i < 2 * w:
            continue
        before = mean[i - 1]
        if before <= 0.1:
            continue
        # the first time after the change, once a full window has passed, the speed is back
        ok = np.flatnonzero(mean[i + w :] >= frac * before)
        dip = mean[i : i + 2 * w].min() if i + 1 < len(mean) else before
        out.append(0.0 if dip >= frac * before else (float(ok[0] * dt + window_s)
                                                       if ok.size else float("nan")))  # fmt: skip
    return out


# the estimate-driven reflex (pace.sim.ground.SlipGovernor with the adaptation module's grip and
# sinkage estimates): slip reflex defaults plus these terms
ADAPT_REFLEX = (("grip_gain", 2.0), ("grip_ok", 0.5), ("est_sink_gain", 10.0))


def inputs(policy: str) -> dict:
    """Which optional inputs the walker ``policy`` takes after the height scan: the slip
    inputs (``pace.sim.go1.SLIP_N``) and/or the ground facts (``EXT_N``)."""
    from pace.sim.go1 import EXT_N, SCAN_N, SLIP_N
    from pace.train.go1_policy import load_actor

    extra = int(load_actor(policy).obs_mean.shape[0]) - 48 - SCAN_N
    for slip in (False, True):
        for ext in (False, True):
            if extra == SLIP_N * slip + EXT_N * ext:
                return {"slip_obs": slip, "ext_obs": ext}
    raise ValueError(f"{policy}: unknown input layout ({extra} inputs after the scan)")


def senses_slip(policy: str) -> bool:
    """True if the walker ``policy`` takes the slip inputs (``pace.sim.go1.SLIP_N``)."""
    return inputs(policy)["slip_obs"]


def walk(job: tuple) -> dict:
    """One walk: ``job = (case, mode, payload_kg, seed, seconds)``. Forward at 0.8 m/s
    (scaled by the slip reflex in governor modes) holding the heading."""
    from pace.registry import ROBOTS, WALKERS
    from pace.sim.balance import measure
    from pace.sim.go1 import FALL_UPRIGHT
    from pace.sim.ground import GroundEnv, SlipGovernor, ramp_tile

    case, mode, payload_kg, seed, seconds = job
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    terrain = ramp_tile(*case.ramp) if case.ramp else None
    env, _ = ROBOTS.get("go1_hl_cool")(load_frac=payload_kg / CARRIER_KG, visual=False,
                                       noise=True, command=(SPEED, 0.0, 0.0), height_scan=True,
                                       terrain=terrain, start="west", payload_layout="panniers",
                                       max_steps=10**9,
                                       **inputs(mode.policy))  # fmt: skip
    genv = GroundEnv(env, case.ground_map(seed), seed=seed)
    walker = WALKERS.get("go1_ppo")(env, mode.policy)
    adapter = None
    if mode.adapt:
        from pace.train.adapt import Adapter

        adapter = Adapter(mode.adapt)
    gov = SlipGovernor(**dict(mode.reflex)) if mode.governor else None
    genv.reset(seed=seed)
    n = int(seconds / env.dt)
    total_kg = float(env.model.body_mass.sum())
    x0 = float(env.data.qpos[0])
    ts, vxs, under, margins, work = [], [], [], [], 0.0
    fell_at = None
    for k in range(n):
        q = env.data.qpos
        yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
        f = gov.update(genv, env.dt) if gov else 1.0
        env.set_command((SPEED * f, 0.0, float(np.clip(-2.0 * yaw, -0.6, 0.6))))
        if adapter is not None:
            adapter.update(env)
        genv.step(walker.act())
        d = env.data
        work += float(np.sum(np.abs(d.actuator_force * d.qvel[env.vj]))) * env.dt
        ts.append((k + 1) * env.dt)
        vxs.append(float(d.qvel[0]))
        under.append(genv.map.at(float(d.qpos[0]), float(d.qpos[1])))
        if k % 5 == 0:
            margins.append(measure(env).capture_margin_m)
        if env.upright() < FALL_UPRIGHT:
            fell_at = (k + 1) * env.dt
            break
        if env._off_patch():
            break
    dist = float(env.data.qpos[0]) - x0
    t_walk = ts[-1] if ts else 1.0
    st = genv.stats()
    rec = recovery_times(ts, vxs, under) if case.group == "edge" else []
    m = np.array(margins) if margins else np.zeros(1)
    row = {
        "case": case.name,
        "group": case.group,
        "mode": mode.name,
        "seed": seed,
        "payload_kg": payload_kg,
        "fell": fell_at is not None,
        "fell_at_s": fell_at,
        "distance_m": dist,
        "speed_mps": dist / t_walk,
        "slip_ratio": st["slip_per_stance_s"] / max(dist / t_walk, 0.1),
        "slip_speed_mps": st["slip_per_stance_s"],
        "sink_mean_cm": st["sink_mean_cm"],
        "sink_max_cm": st["sink_max_cm"],
        "rolls": st["rolls"],
        "cot": work / (total_kg * 9.81 * max(abs(dist), 0.5)),
        "margin_p05_cm": 100 * float(np.percentile(m, 5)),
        "recovery_s": float(np.nanmean(rec)) if rec and not np.all(np.isnan(rec)) else None,
        "edges": len(rec),
        "slip_speed_on": st["slip_speed_on"],
        "time_on": st["time_on"],
    }
    env.close()
    return row


def summarize(rows: list[dict]) -> list[dict]:
    """One line per (case, mode)."""
    out = []
    keys = list(dict.fromkeys((r["case"], r["mode"]) for r in rows))
    for c, mname in keys:
        rs = [r for r in rows if r["case"] == c and r["mode"] == mname]
        falls = int(sum(r["fell"] for r in rs))
        lo, hi = wilson(falls, len(rs))
        rec = [r["recovery_s"] for r in rs if r["recovery_s"] is not None]
        out.append({
            "case": c, "group": rs[0]["group"], "mode": mname, "walks": len(rs),
            "falls": falls, "fall_rate": falls / len(rs), "fall_lo": lo, "fall_hi": hi,
            "speed_mps": float(np.mean([r["speed_mps"] for r in rs])),
            "slip_ratio": float(np.median([r["slip_ratio"] for r in rs])),
            "sink_mean_cm": float(np.mean([r["sink_mean_cm"] for r in rs])),
            "sink_max_cm": float(np.max([r["sink_max_cm"] for r in rs])),
            "cot": float(np.median([r["cot"] for r in rs])),
            "margin_p05_cm": float(np.mean([r["margin_p05_cm"] for r in rs])),
            "recovery_s": float(np.mean(rec)) if rec else None,
        })  # fmt: skip
    base = {s["mode"]: s for s in out if s["case"] == "firm"}
    for s in out:
        b = base.get(s["mode"])
        s["speed_retention"] = s["speed_mps"] / b["speed_mps"] if b else None
        s["cot_ratio"] = s["cot"] / b["cot"] if b else None
    return out


# --- figures ---------------------------------------------------------------------------

# adaptation levels as one blue ramp, light to dark (ordinal): grey = the walker as it was
MODE_COLORS = {"before": "#a7adb8", "before + reflex": "#84b9f3", "after": "#257de0",
               "after + reflex": "#0f4a96"}  # fmt: skip


def _modes(summary) -> list[str]:
    seen = list(dict.fromkeys(s["mode"] for s in summary))
    return sorted(seen, key=lambda m: list(MODE_COLORS).index(m) if m in MODE_COLORS else 99)


def headline(summary: list[dict]) -> list[dict]:
    """Per walker and group (surface, edge, slope, all): mean fall rate, speed kept and the
    median cost of transport over the cases."""
    out = []
    for m in _modes(summary):
        for grp in ("surface", "edge", "slope", "all"):
            xs = [s for s in summary if s["mode"] == m and grp in ("all", s["group"])]
            out.append({"mode": m, "group": grp,
                        "fall_rate": float(np.mean([s["fall_rate"] for s in xs])),
                        "speed_kept": float(np.mean([s["speed_retention"] for s in xs])),
                        "cot": float(np.median([s["cot"] for s in xs]))})  # fmt: skip
    return out


def plot_headline(summary: list[dict], path, title: str, note: str) -> None:
    """Falls per group of cases (surfaces, edges, slopes, all) and the price: speed kept and
    cost of transport, one bar per walker."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = headline(summary)
    modes = _modes(summary)
    groups = ["surface", "edge", "slope", "all"]
    names = {"surface": "13 surfaces", "edge": "6 edge layouts", "slope": "6 slopes",
             "all": "all 25 cases"}  # fmt: skip
    get = {(r["mode"], r["group"]): r for r in rows}
    ink, muted = "#1f2430", "#6b7280"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2, 1, 1]})
    w = 0.8 / len(modes)
    x = np.arange(len(groups))
    for j, m in enumerate(modes):
        v = [100 * get[(m, g)]["fall_rate"] for g in groups]
        b = axes[0].bar(x + (j - (len(modes) - 1) / 2) * w, v, width=w * 0.92,
                        color=MODE_COLORS.get(m, "#888"), label=m, zorder=2)  # fmt: skip
        axes[0].bar_label(b, fmt="%.0f", fontsize=8, color=ink, padding=2)
    axes[0].set_xticks(x, [names[g] for g in groups])
    axes[0].set_ylabel("walks that fall (%)", color=ink)
    axes[0].set_title("Falls", loc="left", color=ink)
    axes[0].legend(fontsize=8, frameon=False, ncols=2)
    axes[0].set_ylim(0, 100)
    for ax, key, label, mult in ((axes[1], "speed_kept", "speed kept vs firm ground (%)", 100),
                                 (axes[2], "cot", "cost of transport (median)", 1)):  # fmt: skip
        v = [mult * get[(m, "all")][key] for m in modes]
        b = ax.bar(range(len(modes)), v, color=[MODE_COLORS.get(m, "#888") for m in modes],
                   zorder=2)  # fmt: skip
        ax.bar_label(b, fmt="%.0f" if mult == 100 else "%.2f", fontsize=8, color=ink, padding=2)
        ax.set_xticks(range(len(modes)), [m.replace(" + ", "\n+ ") for m in modes], fontsize=8)
        ax.set_title(label + ", all cases", loc="left", color=ink, fontsize=10)
    for ax in axes:
        ax.grid(axis="y", color="#e5e7eb", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=ink)
    fig.text(0.01, 0.01, note, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_summary(summary: list[dict], path, title: str, note: str) -> None:
    """Three panels per case (falls, speed kept, slip ratio), one bar per mode."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases_ = list(dict.fromkeys(s["case"] for s in summary))
    modes = _modes(summary)
    get = {(s["case"], s["mode"]): s for s in summary}
    ink, muted = "#1f2430", "#6b7280"
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.36 * len(cases_) + 2.2), sharey=True)
    y = np.arange(len(cases_))
    h = 0.8 / len(modes)
    panels = [("fall_rate", "walks that fall (%)", 100, (0, 105)),
              ("speed_retention", "speed kept vs firm ground (%)", 100, (0, 125)),
              ("slip_ratio", "slip ratio (stance-foot / body speed)", 1, None)]  # fmt: skip
    for ax, (key, label, mult, lim) in zip(axes, panels, strict=True):
        for j, mname in enumerate(modes):
            vals = [mult * (get[(c, mname)][key] or 0) if (c, mname) in get else 0 for c in cases_]
            ax.barh(y + (j - (len(modes) - 1) / 2) * h, vals, height=h,
                    color=MODE_COLORS.get(mname, "#888"), label=mname, zorder=2)  # fmt: skip
            if key == "fall_rate":
                for yi, c in zip(y, cases_, strict=True):
                    s = get.get((c, mname))
                    if s:
                        ax.plot([100 * s["fall_lo"], 100 * s["fall_hi"]],
                                [yi + (j - (len(modes) - 1) / 2) * h] * 2, color=ink, lw=0.6,
                                zorder=3)  # fmt: skip
        ax.set_xlabel(label, color=ink)
        if lim:
            ax.set_xlim(*lim)
        ax.grid(axis="x", color="#e5e7eb", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    groups = [next(s["group"] for s in summary if s["case"] == c) for c in cases_]
    for i in range(1, len(cases_)):
        if groups[i] != groups[i - 1]:
            for ax in axes:
                ax.axhline(i - 0.5, color="#c7ccd6", lw=0.8)
    axes[0].set_yticks(y, cases_, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=ink)
    fig.text(0.01, 0.005, note, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- films -------------------------------------------------------------------------------


class GroundPanel:
    """The carrier walking straight east over a ``Case``'s ground, for ``pace.film.film``:
    the ground types painted on the floor, puddle water drawn, a red arrow on every slipping
    foot in stance, a grey stone under a foot while it rolls. After a fall it is stood up again
    half a meter on."""

    def __init__(self, case: Case, policy: str, payload_kg: float = 110.0, seed: int = 0,
                 reflex: bool = False, length_m: float = 30.0, cinematic: bool = True,
                 adapt: str = ""):  # fmt: skip
        from pace.registry import ROBOTS, WALKERS
        from pace.sim.go1 import START_MARGIN_M
        from pace.sim.ground import GroundEnv, SlipGovernor, ground_image, ramp_tile

        self.case, self.seed = case, seed
        tile = ramp_tile(*(case.ramp or (0.0, 0.0)), size_m=length_m + 10.0, cell_m=0.25)
        # films use 10 cm cells (smooth blob edges); trials use 25 cm
        fine = Case(case.name, case.group, case.layout, case.args, {"cell_m": 0.1, **case.kwargs},
                    case.ramp)  # fmt: skip
        self.gmap = fine.ground_map(seed)
        x0 = -tile.half_m + START_MARGIN_M
        picture = ground_image(self.gmap, tile, x0, seed=seed)
        self.env, _ = ROBOTS.get("go1_hl_cool")(
            payload_kg / CARRIER_KG, terrain=tile, start="west", max_steps=10**9,
            payload_layout="panniers", noise=True, height_scan=True, cinematic=cinematic,
            floor_picture=picture, command=(SPEED, 0.0, 0.0), **inputs(policy),
        )  # fmt: skip
        self.genv = GroundEnv(self.env, self.gmap, seed=seed)
        self.walker = WALKERS.get("go1_ppo")(self.env, policy)
        self.adapter = None
        if adapt:  # the ground adaptation module feeds the walker its ground estimate
            from pace.train.adapt import Adapter

            self.adapter = Adapter(adapt)
        self.gov = SlipGovernor(**dict(reflex)) if isinstance(reflex, (tuple, dict)) else (
            SlipGovernor() if reflex else None)  # fmt: skip
        self.model, self.data = self.env.model, self.env.data
        self.dt = float(self.env.dt)
        self.track = self.env.trunk
        self.camera_m = 1.5 * float(self.env.CAMERA_M)
        self.ground_z = self.env.ground_z
        self.length_m = length_m
        self.xy = np.array([[0.0, 0.0], [length_m, 0.0]])
        self.genv.reset(seed=seed)
        self.k = self.falls = 0
        self._fallen = False

    def step(self) -> None:
        from pace.sim.go1 import FALL_UPRIGHT

        env, d = self.env, self.data
        if self._fallen:
            self._fallen = False
            env.place(float(d.qpos[0]) + 0.5, 0.0, 0.0)
            if self.gov:
                self.gov.reset()
        if self.done:
            return
        q = d.qpos
        yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
        f = self.gov.update(self.genv, self.dt) if self.gov else 1.0
        turn = float(np.clip(-2.0 * yaw - 0.5 * float(q[1]), -0.6, 0.6))  # hold the line
        env.set_command((SPEED * f, 0.0, turn))
        if self.adapter is not None:
            self.adapter.update(env)
        self.genv.step(self.walker.act())
        self.k += 1
        if env.upright() < FALL_UPRIGHT:
            self.falls += 1
            self._fallen = True

    @property
    def done(self) -> bool:
        return float(self.data.qpos[0]) >= self.length_m - 1.0

    @property
    def route_at_m(self) -> float:
        return max(0.0, float(self.data.qpos[0]))

    @property
    def route_m(self) -> float:
        return self.length_m

    def draw_extra(self, scene) -> None:
        import mujoco

        from pace.sim.ground import GROUNDS
        from pace.sim.look import _add

        env, d, g = self.env, self.data, self.genv
        s = float(env.scale)
        # puddle water: translucent boxes over puddle cells near the robot
        gm = self.gmap
        cx, cy = float(d.qpos[0]), float(d.qpos[1])
        for i, name in enumerate(gm.kinds):
            depth = GROUNDS[name].water_m
            if not depth:
                continue
            r0 = max(0, int((cy - 8 - gm.y0) / gm.cell_m))
            r1 = min(gm.grid.shape[0], int((cy + 8 - gm.y0) / gm.cell_m))
            c0 = max(0, int((cx - 8 - gm.x0) / gm.cell_m))
            c1 = min(gm.grid.shape[1], int((cx + 12 - gm.x0) / gm.cell_m))
            boxes: dict[tuple[int, int], list[int]] = {}  # (run start, end) -> rows
            for r in range(r0, r1):
                row = gm.grid[r, c0:c1] == i
                edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
                for a, b in zip(edges[::2], edges[1::2], strict=True):
                    boxes.setdefault((int(a), int(b)), []).append(r)
            for (a, b), rows in boxes.items():  # one box per block of identical runs
                for blk in np.split(np.array(rows), np.flatnonzero(np.diff(rows) > 1) + 1):
                    xa, xb = gm.x0 + (c0 + a) * gm.cell_m, gm.x0 + (c0 + b) * gm.cell_m
                    ya, yb = gm.y0 + blk[0] * gm.cell_m, gm.y0 + (blk[-1] + 1) * gm.cell_m
                    xm, ym = 0.5 * (xa + xb), 0.5 * (ya + yb)
                    z = self.ground_z(xm, ym) + depth  # a thin sheet at the water's surface
                    _add(scene, mujoco.mjtGeom.mjGEOM_BOX,
                         [0.5 * (xb - xa), 0.5 * (yb - ya), 0.002], [xm, ym, z],
                         (0.42, 0.58, 0.72, 0.32))  # fmt: skip
        # slipping feet and rolling stones
        vel = env.feet_vel_xy()
        for i, gid in enumerate(g.feet):
            fs = g.fs[i]
            p = d.geom_xpos[gid].copy()
            p[2] -= fs.sink_m
            if fs.roll_left_s > 0:
                _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035 * s] * 3,
                     p - [0, 0, 0.02 * s], (0.45, 0.43, 0.4, 1.0))  # fmt: skip
            v = vel[i]
            if fs.contact and float(np.linalg.norm(v)) > 0.15 and scene.ngeom < scene.maxgeom:
                a = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(a, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                                    np.eye(3).ravel(),
                                    np.array([0.95, 0.2, 0.15, 0.9], np.float32))  # fmt: skip
                tip = p + 0.6 * s * np.array([v[0], v[1], 0.0])
                mujoco.mjv_connector(a, mujoco.mjtGeom.mjGEOM_ARROW, 0.02 * s, p, tip)
                a.category = mujoco.mjtCatBit.mjCAT_DECOR
                scene.ngeom += 1

    def hud_rows(self) -> list[tuple[str, str, tuple]]:
        from pace.sim.ground import GROUNDS

        white, warn = (255, 255, 255), (255, 170, 60)
        g, d = self.genv, self.data
        under = GROUNDS[self.gmap.kinds[self.gmap.at(float(d.qpos[0]), float(d.qpos[1]))]]
        stance = [f for f in g.fs if f.contact]
        slip = max((float(np.linalg.norm(v)) for f, v in zip(g.fs, self.env.feet_vel_xy(),
                                                            strict=True) if f.contact),
                   default=0.0)  # fmt: skip
        sink = max((f.sink_m for f in stance), default=0.0)
        rows = [("ground", under.label, white),
                ("foot slip", f"{slip:.2f} m/s", warn if slip > 0.3 else white),
                ("sinkage", f"{100 * sink:.0f} cm", warn if sink > 0.04 else white)]  # fmt: skip
        if self.gov:
            rows.append(("slip reflex", f"{100 * self.gov.factor:.0f} % speed", white))
        return rows

    def close(self) -> None:
        self.env.close()


def film_ground(case: Case, policy: str, shot, out, title: str, reflex: bool = False,
                payload_kg: float = 110.0, seed: int = 0, adapt: str = "",
                echo=print):  # fmt: skip
    from pace.film import film

    panel = GroundPanel(case, policy, payload_kg, seed, reflex, adapt=adapt)
    try:
        return film(panel, shot, title, STATUS, out, echo=echo)
    finally:
        panel.close()


def plot_models(path, foot_r: float = 0.0434, load_n: float = 478.0) -> None:
    """The ground models at a glance: friction range per ground, Bekker force-sinkage curves
    with the 110 kg carrier's standing foot load, and the Janosi friction ramp."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pace.sim.ground import GROUNDS, bekker_force, bekker_sinkage, janosi

    ink, muted, grid = "#1f2430", "#6b7280", "#e5e7eb"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    gs = sorted(GROUNDS.values(), key=lambda g: g.mu[0])
    for i, g in enumerate(gs):
        ax.barh(i, g.mu[1] - g.mu[0], left=g.mu[0], height=0.55, color=g.color, zorder=2,
                edgecolor="#555", linewidth=0.4)  # fmt: skip
    ax.set_yticks(range(len(gs)), [g.label for g in gs], fontsize=9)
    ax.set_xlabel("Coulomb friction mu (drawn per step)", color=ink)
    ax.set_title("How grippy", loc="left", color=ink)
    ax.set_xlim(0, 1)
    ax = axes[1]
    z = np.linspace(0, 0.14, 300)
    order = ["clay", "grass", "puddle", "sand", "mud", "snow"]
    for name in order:
        g = GROUNDS[name]
        f = [bekker_force(v, foot_r, g.soil) for v in z]
        color = g.color if sum(g.color) < 2.4 else "#8da4bd"  # snow: visible on white
        ax.plot(100 * z, f, color=color, lw=2, label=g.label, zorder=3)
        zs = bekker_sinkage(load_n, foot_r, g.soil)
        ax.plot(100 * zs, load_n, "o", ms=6, color=color, mec=ink, mew=0.6, zorder=4)
    ax.axhline(load_n, color=muted, lw=1, ls="--", zorder=1)
    ax.text(0.3, load_n * 1.08, "standing foot, 110 kg load (478 N)", fontsize=8, color=muted)
    ax.set_ylim(0, 2.6 * load_n)
    ax.set_xlabel("sinkage z (cm)", color=ink)
    ax.set_ylabel("force holding the foot (N)", color=ink)
    ax.set_title("How deep: Bekker  F = (k_c/b + k_phi) z^n A(z)", loc="left", color=ink,
                 fontsize=10)  # fmt: skip
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax = axes[2]
    j = np.linspace(0, 0.1, 200)
    for name in ("gravel", "clay", "sand"):
        g = GROUNDS[name]
        mu = np.mean(g.mu)
        ax.plot(100 * j, [janosi(mu, v, g.soil.shear_k_m) for v in j], color=g.color, lw=2,
                label=f"{g.label} (K = {100 * g.soil.shear_k_m:.1f} cm)")  # fmt: skip
    ax.set_xlabel("foot slid since touchdown j (cm)", color=ink)
    ax.set_ylabel("friction the soil gives", color=ink)
    ax.set_title("How it slides: Janosi  mu (1 - e^(-j/K))", loc="left", color=ink, fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for a in axes:
        a.grid(color=grid, zorder=0)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Ground chaos: the contact models", x=0.01, ha="left", fontsize=13, color=ink)
    note = (STATUS + " | grass, sand, clay from measured or published values; ice, mud, snow, "
            "wet ground, stones are estimates")  # fmt: skip
    fig.text(0.01, 0.01, note, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
