"""The Leaper environment on a height tile.

ARC-RL's env measures the torso and feet against z = 0. On a hill that is wrong: a robot
walking up a slope would "fall" just by gaining height. ``PaceLeaper-v1`` is the same env
with heights measured above the ground under the torso and under each foot. On flat ground
it behaves exactly like ``Leaper-v1``.
"""

from __future__ import annotations

from pace.sim.arcrl import register_envs
from pace.sim.heightfield import HeightTile
from pace.sim.model import SPAWN_HEIGHT_M, load_heights, spawn_ground_z, start_xy

ENV_ID = "PaceLeaper-v1"
LEG_RADIUS_M = 0.05  # largest leg capsule / foot radius
SPAWN_CLEARANCE_M = 0.01
_registered = False


def _make(terrain: HeightTile | None = None, **kwargs):
    """Entry point: builds the subclass lazily, because ARC-RL is found via ``sys.path``."""
    from src.envs.leaper_env_v1 import LeaperEnv

    class PaceLeaperEnv(LeaperEnv):
        def __init__(self, terrain=None, **kw):
            self._terrain = terrain
            if terrain is not None:
                self._x0, self._y0 = start_xy(terrain)
                self._z0 = spawn_ground_z(terrain)
            super().__init__(**kw)
            # feet and the joints above them (ankle, knee): the lowest points of each leg
            self._leg_body_ids = [
                self.model.body(f"{leg}_{part}").id
                for leg in ("fl", "fr", "rl", "rr")
                for part in ("foot", "lower", "middle")
            ]
            if terrain is not None:
                load_heights(self.model, terrain)
                self.init_qpos[2] = SPAWN_HEIGHT_M  # the origin is already at ground level

        def ground_z(self, x: float, y: float) -> float:
            """World height of the ground under world point (x, y)."""
            if self._terrain is None:
                return 0.0
            return float(self._terrain.height_at(x + self._x0, y + self._y0)) - self._z0

        def reset_model(self):
            obs = super().reset_model()
            if self._terrain is None:
                return obs
            # ARC-RL's reset noise can start a foot below the ground. A plane pushes it back
            # up; a heightfield traps it. Lift the robot until every leg clears the ground.
            gap = min(
                z - LEG_RADIUS_M - self.ground_z(x, y)
                for x, y, z in (self.data.body(b).xpos for b in self._leg_body_ids)
            )
            if gap < SPAWN_CLEARANCE_M:
                qpos = self.data.qpos.copy()
                qpos[2] += SPAWN_CLEARANCE_M - gap
                self.set_state(qpos, self.data.qvel.copy())
                obs = self._get_obs()
            return obs

        @property
        def is_healthy(self):
            import numpy as np

            state = self.state_vector()
            lo, hi = self._healthy_z_range
            height = state[2] - self.ground_z(state[0], state[1])
            return bool(np.isfinite(state).all() and lo <= height <= hi)

        def _gait_error(self):
            import numpy as np

            errors = 0.0
            cutoff = self._gait_duty * 2.0 * np.pi
            for i, bid in enumerate(self._foot_body_ids):
                x, y, z = self.data.body(bid).xpos
                phi = (self._phase + self.FOOT_PHASE_OFFSETS[i]) % (2.0 * np.pi)
                stance = (z - self.ground_z(x, y)) < self._foot_stance_threshold
                errors += float((phi < cutoff) != stance)
            return errors

    return PaceLeaperEnv(terrain=terrain, **kwargs)


def register() -> None:
    """Register ``PaceLeaper-v1`` with Gymnasium (once)."""
    global _registered
    register_envs()
    if _registered:
        return
    import gymnasium as gym

    gym.register(id=ENV_ID, entry_point=_make, max_episode_steps=1000)
    _registered = True
