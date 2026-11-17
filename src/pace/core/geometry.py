"""Small pure-math helpers shared by the simulator, logger and viewer."""

from __future__ import annotations

import math

import numpy as np


def quat_to_rpy(q) -> tuple[float, float, float]:
    """MuJoCo quaternion (w, x, y, z) -> roll, pitch, yaw in radians (ZYX convention)."""
    w, x, y, z = (float(v) for v in q)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def yaw_of(q) -> float:
    """Heading (yaw) of a MuJoCo quaternion (w, x, y, z), radians."""
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class RouteFollower:
    """Steer along a route (world x, y points in meters): aim at the point ``LOOKAHEAD_M``
    further along the route than the robot's nearest point (pure pursuit). Progress only
    moves forward, so the robot never turns back to a stretch it has passed."""

    LOOKAHEAD_M = 3.0
    GOAL_RADIUS_M = 1.0

    def __init__(self, points):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
            raise ValueError("route must be at least two (x, y) points")
        self.p = p
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        self.length_m = float(self.s[-1])
        self.reset()

    def reset(self) -> None:
        self.i = 0
        self.done = False

    @property
    def progress(self) -> float:
        return 1.0 if self.done else float(self.s[self.i] / self.length_m)

    def restart_point(self, ahead_m: float = 1.0):
        """The route point ``ahead_m`` past the robot's progress (where it is stood up)."""
        j = int(np.searchsorted(self.s, self.s[self.i] + ahead_m))
        self.i = min(j, len(self.p) - 1)
        return self.p[self.i].copy()

    def target_yaw(self, xy) -> float:
        xy = np.asarray(xy, dtype=float)
        ahead = slice(self.i, min(len(self.p), self.i + 40))  # search a short window ahead
        self.i += int(np.argmin(np.linalg.norm(self.p[ahead] - xy, axis=1)))
        if np.linalg.norm(self.p[-1] - xy) < self.GOAL_RADIUS_M:
            self.done = True
        j = int(np.searchsorted(self.s, self.s[self.i] + self.LOOKAHEAD_M))
        tx, ty = self.p[min(j, len(self.p) - 1)] - xy
        return math.atan2(ty, tx)
