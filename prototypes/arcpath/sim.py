"""MuJoCo simulation of the ARC-RL Leaper robot on custom terrain.

Needs a local checkout of ARC-RL (https://github.com/CarloRomeo427/ARC_RL, MIT)
pointed to by the ARC_RL_PATH environment variable.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

from .terrain import Region

_gym = None
_Base = None


def _load():
    """Import ARC-RL lazily so the rest of the package (planners, tests) works without it."""
    global _gym, _Base
    if _gym is None:
        path = os.environ.get("ARC_RL_PATH")
        if not path:
            raise RuntimeError("Set ARC_RL_PATH to your ARC_RL checkout")
        os.environ.setdefault("MUJOCO_GL", "disable")  # no rendering needed
        if path not in sys.path:
            sys.path.insert(0, path)
        import gymnasium as gym
        import src.envs  # noqa: F401  registers Leaper-v1
        from src.controllers.cpg_controller_leaper import ScriptedCPGControllerLeaper
        _gym, _Base = gym, ScriptedCPGControllerLeaper
    return _gym, _Base


def scene_xml(regions: list[Region], seed: int) -> str:
    """The Leaper model with the regions' geoms added after the floor."""
    _load()
    base = open(os.path.join(os.environ["ARC_RL_PATH"], "src/models/leaper_v1.xml")).read()
    i = base.index('name="floor"')
    end = base.index("/>", i) + 2
    rng = np.random.default_rng(seed)
    extra = [g for r in regions for g in r.geoms(rng)]
    return base[:end] + "\n" + "\n".join(extra) + base[end:]


class Robot:
    """The Leaper with its scripted CPG gait plus one steering input s in [-1, 1].

    s > 0 shortens the left legs' hip strides and lengthens the right ones,
    which turns the robot left (counter-clockwise). No training involved.
    """

    def __init__(self, regions: list[Region], seed: int = 0, preset: str = "fast"):
        gym, Base = _load()

        class Steerable(Base):
            s = 0.0

            def _leg_targets(self, leg, phi):
                h, k, a = super()._leg_targets(leg, phi)
                return h * ((1 - self.s) if leg in ("fl", "rl") else (1 + self.s)), k, a

        fd, self.xml_path = tempfile.mkstemp(suffix=".xml", prefix="arcpath_")
        with os.fdopen(fd, "w") as f:
            f.write(scene_xml(regions, seed))
        # we detect falls ourselves (terrain changes torso height), so widen the height window
        self.env = gym.make("Leaper-v1", xml_file=self.xml_path, healthy_z_range=(0.05, 5.0),
                            max_episode_steps=10 ** 7)
        self.env.reset(seed=seed)
        self.ctrl = Steerable(self.env, preset=preset)
        self.ctrl.reset()
        self.u = self.env.unwrapped
        self.dt = self.u.dt
        self.t = 0

    def close(self):
        self.env.close()
        os.remove(self.xml_path)

    @property
    def xy(self):
        return float(self.u.data.qpos[0]), float(self.u.data.qpos[1])

    @property
    def yaw(self):
        w, x, y, z = self.u.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def fallen(self):
        up_z = self.u.data.xmat[1].reshape(3, 3)[2, 2]  # torso's up axis, world z component
        return up_z < 0.3

    def step(self, steer: float) -> bool:
        """Advance one control step (0.05 s of game time). Returns True if the robot fell."""
        self.ctrl.s = float(np.clip(steer, -1, 1))
        _, _, term, _, _ = self.env.step(self.ctrl.act())
        self.ctrl.step_phase()
        self.t += 1
        return bool(term) or self.fallen


def heading_error(target, current):
    return (target - current + math.pi) % (2 * math.pi) - math.pi


def cross_patch(kind: str, param: float, seed: int, finish_x: float = 10.0, max_steps: int = 600):
    """Data collection rollout: walk straight across a 6 m patch; did it get past finish_x?"""
    from .terrain import patch_region
    robot = Robot([patch_region(kind, param)], seed)
    fell, t_cross = False, None
    try:
        for _ in range(max_steps):
            x, y = robot.xy
            steer = 1.2 * heading_error(math.atan2(-0.3 * y, 1.0), robot.yaw)  # hold the x axis
            if robot.step(float(np.clip(steer, -0.5, 0.5))):
                fell = True
                break
            if robot.xy[0] > finish_x:
                t_cross = robot.t * robot.dt
                break
        return dict(kind=kind, param=param, seed=seed, crossed=t_cross is not None, fell=fell,
                    t_cross=t_cross, x_end=round(robot.xy[0], 2), sim_s=round(robot.t * robot.dt, 2))
    finally:
        robot.close()


def follow_path(regions, waypoints, goal, seed=0, lookahead=1.5, gain=1.2, max_steer=0.5,
                goal_radius=1.0, timeout_s=120.0):
    """Drive the robot along a planned path with pure pursuit. Returns the outcome and its trajectory."""
    robot = Robot(regions, seed)
    pts = np.asarray(waypoints, float)
    progress, traj, fell = 0, [robot.xy], False
    try:
        while robot.t * robot.dt < timeout_s:
            x, y = robot.xy
            if math.dist((x, y), goal) < goal_radius:
                break
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            progress = max(progress, int(np.argmin(d[progress:progress + 20])) + progress)
            ahead = np.nonzero(d[progress:] > lookahead)[0]
            tx, ty = pts[progress + ahead[0]] if len(ahead) else goal
            steer = gain * heading_error(math.atan2(ty - y, tx - x), robot.yaw)
            if robot.step(float(np.clip(steer, -max_steer, max_steer))):
                fell = True
                break
            if robot.t % 10 == 0:
                traj.append(robot.xy)
        traj.append(robot.xy)
        reached = (not fell) and math.dist(robot.xy, goal) < goal_radius
        tr = np.asarray(traj)
        return dict(reached=reached, fell=fell, timeout=not reached and not fell,
                    time_s=round(robot.t * robot.dt, 2),
                    walked_m=round(float(np.sum(np.hypot(*np.diff(tr, axis=0).T))), 2),
                    traj=tr.round(2).tolist())
    finally:
        robot.close()
