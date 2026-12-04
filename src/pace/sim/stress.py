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


class StressedEnv:
    """Wraps a ``pace.sim.go1.Go1Env`` (or subclass) and applies a ``Stress``. Use it in place
    of the env: ``step``, ``reset`` and ``observation`` go through it; everything else is the
    wrapped env's."""

    def __init__(self, env, stress: Stress, seed: int = 0):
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
        self._apply_static()
        out = self.env.reset(seed=seed, options=options)
        self._apply_static()  # reset may restore motor limits (heat model)
        if seed is not None:
            self.rng = np.random.default_rng(seed + 10_000)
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
        return env.step(act)

    @property
    def pushing(self) -> bool:
        return self._push_left > 0


def stress_ladder(scale: float = 1.0) -> list[Stress]:
    """The default sweep: each stress at rising strength (load shifts scale with the robot)."""
    out = [Stress("none")]
    out += [
        Stress(f"push {v:g} m/s", push_mps=v, tags={"kind": "push", "level": v})
        for v in (0.5, 1.0, 1.5, 2.0, 2.5)
    ]
    out += [
        Stress(f"noise x{v:g}", noise_x=v, tags={"kind": "noise", "level": v})
        for v in (2.0, 4.0, 8.0)
    ]
    out += [
        Stress(f"lag {20 * v} ms", lag_steps=v, tags={"kind": "lag", "level": 20 * v})
        for v in (1, 2, 3, 4)
    ]
    out += [
        Stress(f"motors {int(100 * v)} %", motor_frac=v, tags={"kind": "motors", "level": v})
        for v in (0.85, 0.7, 0.55)
    ]
    out += [
        Stress(f"friction {v:g}", friction=v, tags={"kind": "friction", "level": v})
        for v in (0.4, 0.25, 0.15)
    ]
    out += [
        Stress(
            f"load {int(100 * v)} cm fwd",
            load_shift_m=(v * scale, 0.0, 0.0),
            tags={"kind": "load_fwd", "level": v},
        )
        for v in (0.1, 0.2)
    ]
    out += [
        Stress(
            f"load {int(100 * v)} cm side",
            load_shift_m=(0.0, v * scale, 0.0),
            tags={"kind": "load_side", "level": v},
        )
        for v in (0.05, 0.1)
    ]
    return out


def walk_stressed(job: tuple) -> dict:
    """One walk: ``job = (robot, robot_kwargs, policy, stress, seed, seconds, speed_mps)``.
    Flat ground, walk forward. Returns falls, distance and balance margins."""
    from pace.registry import ROBOTS, WALKERS
    from pace.sim.balance import measure
    from pace.sim.go1 import FALL_UPRIGHT

    robot, kwargs, policy, stress, seed, seconds, speed = job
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
