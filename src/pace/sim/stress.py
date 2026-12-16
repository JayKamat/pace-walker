"""Balance stress tests: shoves, sensor noise, control lag, weak motors, slippery ground and a
shifted load, applied to a walking robot to find where its balance breaks.

Concept: a walker that never falls in its training conditions can still be fragile. Each
``Stress`` is one way the real world differs from the simulator: a side **push** (a sudden
velocity change of the whole robot, like a bump from a person or a branch), **noisy sensors**
(the observation noise multiplied), **lag** (actions reach the motors a few 20 ms steps late),
**weak motors** (gains and torque limits scaled down, e.g. a low battery or hot motors),
**slippery ground** (lower friction) and a **shifted load** (the payload's centre moved
forward or sideways, as when cargo slides). ``walk_stressed`` walks the robot forward on flat
ground under one stress and records falls and the lowest capture-point margin
(``pace.sim.balance``), so robustness can be read as a curve against stress strength.
Simulation only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class Stress:
    name: str = "none"
    push_mps: float = 0.0  # each shove changes the robot's velocity by this much (m/s)
    push_every_s: float = 3.0
    push_s: float = 0.1  # how long each shove lasts
    noise_x: float = 1.0  # observation noise x Playground's noise levels
    lag_steps: int = 0  # actions reach the motors this many control steps (20 ms) late
    motor_frac: float = 1.0  # motor strength: PD gains and torque limits x this
    friction: float | None = None  # ground sliding friction (Playground default 0.6)
    load_shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # payload moved (body frame)
    tags: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class StressRanges:
    """Training: draw a fresh ``Stress`` every episode from these ranges (uniform), so the
    walker practises recovering from all of them (domain randomisation). Each stress is on in
    an episode with probability ``p_on``, so clean episodes stay common."""

    push_mps: tuple[float, float] = (0.5, 2.5)
    push_every_s: tuple[float, float] = (2.0, 5.0)
    noise_x: tuple[float, float] = (1.0, 4.0)
    lag_steps: tuple[int, int] = (0, 3)  # inclusive
    motor_frac: tuple[float, float] = (0.7, 1.0)
    friction: tuple[float, float] = (0.15, 1.0)
    load_shift_fwd: tuple[float, float] = (-0.1, 0.2)  # x robot scale, m
    load_shift_side: tuple[float, float] = (-0.1, 0.1)  # x robot scale, m
    p_on: float = 0.5

    def draw(self, rng, scale: float = 1.0) -> Stress:
        on = lambda: rng.random() < self.p_on  # noqa: E731
        u = lambda r: float(rng.uniform(*r))  # noqa: E731
        return Stress(
            "random",
            push_mps=u(self.push_mps) if on() else 0.0,
            push_every_s=u(self.push_every_s),
            noise_x=u(self.noise_x) if on() else 1.0,
            lag_steps=int(rng.integers(self.lag_steps[0], self.lag_steps[1] + 1)) if on() else 0,
            motor_frac=u(self.motor_frac) if on() else 1.0,
            friction=u(self.friction) if on() else None,
            load_shift_m=(
                (u(self.load_shift_fwd) * scale, u(self.load_shift_side) * scale, 0.0)
                if on()
                else (0.0, 0.0, 0.0)
            ),
        )


BALANCE_CLIP_M = (-0.15, 0.10)  # the capture-point margin term counts between these


class StressedEnv:
    """Wraps a ``pace.sim.go1.Go1Env`` (or subclass) and applies a ``Stress``. Use it in place
    of the env: ``step``, ``reset`` and ``observation`` go through it; everything else is the
    wrapped env's. ``ranges`` draws a new stress every reset (training). ``balance_weight`` adds
    ``weight x clip(capture-point margin) x dt`` to the reward: paid for keeping the capture
    point inside the feet, charged when it leaves them."""

    def __init__(self, env, stress: Stress | None = None, seed: int = 0,
                 ranges: StressRanges | None = None, balance_weight: float = 0.0):  # fmt: skip
        self.ranges, self.balance_weight = ranges, float(balance_weight)
        stress = stress or Stress()
        self.env, self.stress = env, stress
        self.rng = np.random.default_rng(seed)
        m = env.model
        self._applied_static = False
        self._base = dict(
            gain=m.actuator_gainprm[:, 0].copy(),
            bias=m.actuator_biasprm[:, 1].copy(),
            frange=m.actuator_forcerange.copy(),
            peak=env.motor_peak_nm,
            rated=env.motor_rated_nm,
            friction=m.geom_friction[env.floor, 0],
            payload_pos=(m.body_pos[env.payload_id].copy() if env.payload_id is not None else None),
        )
        self._queue: deque = deque()
        self._push_left = 0
        self._push_force = np.zeros(3)
        self._next_push = 0
        self.pushes = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _apply_static(self) -> None:
        s, env, m, b = self.stress, self.env, self.env.model, self._base
        m.actuator_gainprm[:, 0] = b["gain"] * s.motor_frac
        m.actuator_biasprm[:, 1] = b["bias"] * s.motor_frac
        m.actuator_forcerange[:] = b["frange"] * s.motor_frac
        if b["peak"] is not None:
            env.motor_peak_nm = b["peak"] * s.motor_frac
        if b["rated"] is not None:
            env.motor_rated_nm = b["rated"] * s.motor_frac
        if s.friction is not None:
            m.geom_friction[env.floor, 0] = s.friction
        if b["payload_pos"] is not None:
            m.body_pos[env.payload_id] = b["payload_pos"] + np.asarray(s.load_shift_m)
        env.noise = s.noise_x

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 10_000)
        if self.ranges is not None:
            self.stress = self.ranges.draw(self.rng, float(getattr(self.env, "scale", 1.0)))
        self._apply_static()
        out = self.env.reset(seed=seed, options=options)
        self._apply_static()  # reset may restore motor limits (heat model)
        self._queue.clear()
        self._push_left = 0
        self._next_push = self._steps(self.stress.push_every_s)
        self.pushes = 0
        return out

    def _steps(self, seconds: float) -> int:
        return max(1, int(round(seconds / self.env.dt)))

    def observation(self):
        return self.env.observation()

    def step(self, action):
        s, env, d = self.stress, self.env, self.env.data
        # lag: hold actions in a queue
        self._queue.append(np.asarray(action, float))
        act = self._queue.popleft() if len(self._queue) > s.lag_steps else np.zeros(env.model.nu)
        # push: a horizontal force on the trunk for push_s seconds
        if s.push_mps > 0:
            self._next_push -= 1
            if self._next_push <= 0:
                angle = self.rng.uniform(0, 2 * np.pi)
                mass = float(env.model.body_mass.sum())
                f = mass * s.push_mps / s.push_s
                self._push_force = np.array([f * np.cos(angle), f * np.sin(angle), 0.0])
                self._push_left = self._steps(s.push_s)
                self._next_push = self._steps(s.push_every_s)
                self.pushes += 1
            d.xfrc_applied[env.trunk, :3] = self._push_force if self._push_left > 0 else 0.0
            self._push_left -= 1
        obs, reward, term, trunc, info = env.step(act)
        if self.balance_weight:
            from pace.sim.balance import measure

            margin = measure(env).capture_margin_m
            bonus = self.balance_weight * float(np.clip(margin, *BALANCE_CLIP_M)) * env.dt
            info["reward_capture_margin"] = margin
            reward = float(reward) + bonus
        return obs, reward, term, trunc, info

    @property
    def pushing(self) -> bool:
        return self._push_left > 0


def stress_ladder(scale: float = 1.0) -> list[Stress]:
    """The default sweep: each stress at rising strength (load shifts scale with the robot),
    then all of them at once at a moderate level."""
    out = [Stress("none")]
    out += [
        Stress(f"push {v:g} m/s", push_mps=v, tags={"kind": "push", "level": v})
        for v in (1.0, 2.0, 3.0, 4.0, 5.0)
    ]
    out += [
        Stress(f"noise x{v:g}", noise_x=v, tags={"kind": "noise", "level": v})
        for v in (4.0, 8.0, 16.0)
    ]
    out += [
        Stress(f"lag {20 * v} ms", lag_steps=v, tags={"kind": "lag", "level": 20 * v})
        for v in (1, 2, 3, 4, 5)
    ]
    out += [
        Stress(f"motors {round(100 * v)} %", motor_frac=v, tags={"kind": "motors", "level": v})
        for v in (0.8, 0.7, 0.6, 0.5)
    ]
    out += [
        Stress(f"friction {v:g}", friction=v, tags={"kind": "friction", "level": v})
        for v in (0.3, 0.15, 0.08)
    ]
    out += [
        Stress(
            f"load {round(100 * v * scale)} cm fwd",
            load_shift_m=(v * scale, 0.0, 0.0),
            tags={"kind": "load_fwd", "level": round(100 * v * scale)},
        )
        for v in (0.1, 0.2, 0.3)
    ]
    out += [
        Stress(
            f"load {round(100 * v * scale)} cm side",
            load_shift_m=(0.0, v * scale, 0.0),
            tags={"kind": "load_side", "level": round(100 * v * scale)},
        )
        for v in (0.05, 0.1, 0.15)
    ]
    out += [
        Stress(
            "all at once",
            push_mps=2.0,
            noise_x=4.0,
            lag_steps=2,
            motor_frac=0.8,
            friction=0.3,
            load_shift_m=(0.1 * scale, 0.05 * scale, 0.0),
            tags={"kind": "combined", "level": 1},
        )
    ]
    return out


def walk_stressed(job: tuple) -> dict:
    """One walk: ``job = (robot, robot_kwargs, policy, stress, seed, seconds, speed_mps)``.
    Flat ground, walk forward. Returns falls, distance and balance margins."""
    from pace.registry import ROBOTS, WALKERS
    from pace.sim.balance import measure
    from pace.sim.go1 import FALL_UPRIGHT

    robot, kwargs, policy, stress, seed, seconds, speed = job
    try:  # one thread per worker: parallel workers each running many torch threads crawl
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    env, _ = ROBOTS.get(robot)(**kwargs, visual=False, command=(speed, 0.0, 0.0), noise=True)
    s_env = StressedEnv(env, stress, seed)
    walker = WALKERS.get("go1_ppo")(env, policy)
    s_env.reset(seed=seed)
    n = int(seconds / env.dt)
    margins, fell_at = [], None
    for k in range(n):
        s_env.step(walker.act())
        if k % 5 == 0:
            margins.append(measure(env).capture_margin_m)
        if env.upright() < FALL_UPRIGHT:
            fell_at = (k + 1) * env.dt
            break
    m = np.array(margins) if margins else np.zeros(1)
    row = {
        "stress": stress.name,
        **{f"stress_{k}": v for k, v in stress.tags.items()},
        "seed": seed,
        "fell": fell_at is not None,
        "fell_at_s": fell_at,
        "distance_m": float(env.data.qpos[0]),
        "pushes": s_env.pushes,
        "margin_min_m": float(m.min()),
        "margin_p05_m": float(np.percentile(m, 5)),
        "margin_mean_m": float(m.mean()),
    }
    env.close()
    return row


def stress_jobs(
    robot: str, kwargs: dict, policy: str, stresses, seeds, seconds: float, speed: float
) -> list[tuple]:
    return [(robot, kwargs, policy, s, seed, seconds, speed) for s in stresses for seed in seeds]


def summarize(rows: list[dict]) -> list[dict]:
    """One line per stress: fall rate and margins over seeds."""
    out = []
    names = list(dict.fromkeys(r["stress"] for r in rows))
    for name in names:
        rs = [r for r in rows if r["stress"] == name]
        out.append(
            {
                "stress": name,
                "kind": rs[0].get("stress_kind", "none"),
                "level": rs[0].get("stress_level", 0),
                "walks": len(rs),
                "falls": int(sum(r["fell"] for r in rs)),
                "fall_rate": float(np.mean([r["fell"] for r in rs])),
                "margin_p05_cm": round(100 * float(np.mean([r["margin_p05_m"] for r in rs])), 1),
                "margin_mean_cm": round(100 * float(np.mean([r["margin_mean_m"] for r in rs])), 1),
            }
        )
    return out


def stress_dict(s: Stress) -> dict:
    return asdict(s)


KIND_TITLES = {
    "push": ("Side shove", "velocity change (m/s)"),
    "noise": ("Noisy sensors", "x normal noise"),
    "lag": ("Control lag", "delay (ms)"),
    "motors": ("Weak motors", "strength (%)"),
    "friction": ("Slippery ground", "friction"),
    "load_fwd": ("Load slid forward", "shift (cm)"),
    "load_side": ("Load slid sideways", "shift (cm)"),
}


def plot_summary(summary: list[dict], path, title: str) -> None:
    """Small multiples: fall rate against stress strength, one panel per stress kind, with
    the unstressed walk as the first bar of each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = next(s for s in summary if s["kind"] == "none")
    combo = next((s for s in summary if s["kind"] == "combined"), None)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey=True)
    ink, muted, bar = "#1f2430", "#6b7280", "#2f6fdf"
    for ax, (kind, (name, xlabel)) in zip(axes.ravel(), KIND_TITLES.items(), strict=False):
        rows = [s for s in summary if s["kind"] == kind]
        pct = 100 if kind == "motors" else 1
        labels = ["none"] + [f"{round(pct * s['level'], 2):g}" for s in rows]
        rates = [100 * base["fall_rate"]] + [100 * s["fall_rate"] for s in rows]
        x = np.arange(len(labels))
        ax.bar(x, rates, width=0.6, color=[muted] + [bar] * len(rows), zorder=2)
        for xi, r in zip(x, rates, strict=True):
            ax.text(xi, r + 2, f"{r:.0f}", ha="center", va="bottom", fontsize=9, color=ink)
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(name, fontsize=11, color=ink, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=muted)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", color="#e5e7eb", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    last = axes.ravel()[-1]
    last.axis("off")
    if combo is not None:
        last.text(
            0.02,
            0.62,
            "All at once",
            fontsize=11,
            color=ink,
            weight="bold",
            transform=last.transAxes,
        )
        rate = f"{100 * combo['fall_rate']:.0f} % of walks fall"
        last.text(0.02, 0.46, rate, fontsize=16, color=ink, transform=last.transAxes)
        what = "2 m/s shove, x4 noise, 40 ms lag,\n80 % motors, friction 0.3,\n"
        what += "load slid 19 cm fwd + 9 cm side"
        last.text(0.02, 0.18, what, fontsize=9, color=muted, transform=last.transAxes)
    axes[0, 0].set_ylabel("walks that fall (%)", color=ink)
    axes[1, 0].set_ylabel("walks that fall (%)", color=ink)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=ink)
    note = "SIMULATION ONLY | HYPOTHETICAL ROBOT | PRELIMINARY | 30 walks of 20 s per bar, "
    note += "flat ground, 0.8 m/s"
    fig.text(0.01, 0.005, note, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
