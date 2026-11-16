"""One episode loop shared by every command (gait check, walk log, later SAC evaluation).

Keeping a single loop means energy, falls and distance are computed the same way everywhere.

Concept: one loop means one definition of a fall, of energy and of distance. Falls are
ARC-RL's rule (torso 0.2-1.0 m above the ground under it); energy is the metric in
configs/metrics.yaml. Deck slide 20; docs/project/CONCEPTS.md#test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class EpisodeResult:
    steps: int
    fell: bool
    dt: float
    x0: float
    y0: float
    x_end: float
    y_end: float
    episode_return: float
    energy_J: float  # sum |joint torque x joint speed| x dt, torque = gear x actuator force
    energy_cmd: float  # same with the actuator command (no gear): the gait check's "energy_rel"

    @property
    def t_end_s(self) -> float:
        return self.steps * self.dt

    @property
    def distance_m(self) -> float:
        return self.x_end - self.x0


def run_episode(
    env,
    walker,
    seed: int,
    max_steps: int,
    before_step: Callable[[], None] | None = None,
    after_step: Callable[[int, object, float, bool, dict], None] | None = None,
    max_distance_m: float = float("inf"),
) -> EpisodeResult:
    """Reset ``env`` with ``seed`` and walk until a fall, truncation, ``max_steps`` or
    ``max_distance_m`` of forward progress (the end of a terrain patch).

    ``before_step()`` runs before each step (e.g. render a frame);
    ``after_step(n, action, reward, terminated, info)`` runs after it (e.g. log a row).
    """
    env.reset(seed=seed)
    walker.reset()
    u = env.unwrapped
    data, dt = u.data, float(u.dt)
    x0, y0 = float(data.qpos[0]), float(data.qpos[1])
    energy_j = energy_cmd = ret = 0.0
    fell, n = False, 0
    for _ in range(max_steps):
        if before_step is not None:
            before_step()
        action = walker.act()
        _, reward, terminated, truncated, info = env.step(action)
        walker.advance()
        n += 1
        if after_step is not None:
            after_step(n, action, reward, terminated, info)
        ret += float(reward)
        qd = data.qvel[6:18]
        energy_cmd += float(np.sum(np.abs(data.actuator_force * qd))) * dt
        energy_j += float(np.sum(np.abs(data.qfrc_actuator[6:18] * qd))) * dt
        if terminated:
            fell = True
            break
        if truncated or float(data.qpos[0]) - x0 >= max_distance_m:
            break
    return EpisodeResult(
        steps=n,
        fell=fell,
        dt=dt,
        x0=x0,
        y0=y0,
        x_end=float(data.qpos[0]),
        y_end=float(data.qpos[1]),
        episode_return=ret,
        energy_J=energy_j,
        energy_cmd=energy_cmd,
    )
