"""Training environment that tells the policy how much load it carries.

Concept: a *payload-conditioned* policy is one network for every load. The load fraction is
appended to the observation as one extra number, so the policy can learn a different way of
walking for a light and a heavy robot. Each episode draws its load from ``loads``; listing a
load more than once makes it more likely (``[0.2, 0.2, 0.2, 0.2, 0.0]`` = 1 in 5 unloaded).

One robot env is built per distinct load with the usual factory (``pace.registry.ROBOTS``),
so the physics is exactly what the walk table and ``pace play`` use for that load.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from pace.registry import ROBOTS


class LoadEnv(gym.Env):
    """``robot`` on flat ground; observation = the robot's observation + ``[load_frac]``."""

    def __init__(self, robot: str = "leaper_phys", loads=(0.0,), **env_kwargs):
        self.robot = robot
        self.loads = tuple(float(x) for x in loads)
        if not self.loads:
            raise ValueError("loads must not be empty")
        made = {x: ROBOTS.get(robot)(x, **env_kwargs) for x in sorted(set(self.loads))}
        self._envs = {x: env for x, (env, _) in made.items()}
        info = next(iter(made.values()))[1]
        self.base_mass_kg = float(info.total_mass_kg)  # robot without payload
        self.dt = float(info.control_dt)
        self.load = self.loads[0]
        self.env = self._envs[self.load]
        self.action_space = self.env.action_space
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.env.observation_space.shape[0] + 1,), np.float64
        )

    def _obs(self, obs):
        return np.append(obs, self.load)

    def reset(self, *, seed=None, options=None):
        """Start an episode. ``options={"load": x}`` fixes the load (used for evaluation)."""
        super().reset(seed=seed)
        load = (options or {}).get("load")
        if load is None:
            load = self.loads[int(self.np_random.integers(len(self.loads)))]
        if float(load) not in self._envs:
            raise ValueError(f"load {load} is not one of {sorted(self._envs)}")
        self.load = float(load)
        self.env = self._envs[self.load]
        obs, info = self.env.reset(seed=int(self.np_random.integers(2**31)))
        return self._obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._obs(obs), reward, terminated, truncated, info

    def close(self):
        for env in self._envs.values():
            env.close()
