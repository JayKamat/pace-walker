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
