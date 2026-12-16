"""Balance measures for a legged robot: centre of mass, support polygon and capture point.

Concept: a standing robot is statically stable while its centre of mass (COM), dropped
straight down, lies inside the polygon its feet span. A moving robot also carries momentum,
so the better test is the *capture point* (instantaneous capture point, Pratt et al. 2006;
Englsberger et al. 2011): treat the robot as an inverted pendulum of height ``h`` and the
point ``xi = com_xy + v_xy / omega``, ``omega = sqrt(g / h)``, is where a foot must land to
stop it. The capture point's signed distance to the edge of the feet polygon (positive
inside) is a live balance margin: it shrinks as the robot is pushed, slips or tips, and goes
negative before a fall. A trotting robot only has two feet down at a time, so the margin here
uses the polygon of *all four* feet (the "foot box"): the region it can step within, not the
instantaneous support. Simulation only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81
# FEET order in pace.sim.go1 is FR, FL, RR, RL; walking round the box: FR, FL, RL, RR
BOX_ORDER = (0, 1, 3, 2)


def polygon_margin(point_xy, poly_xy) -> float:
    """Signed distance (m) from ``point_xy`` to the edge of the convex polygon ``poly_xy``
    (vertices in order, either winding): positive inside, negative outside."""
    p = np.asarray(point_xy, float)
    v = np.asarray(poly_xy, float)
    n = len(v)
    if n == 1:
        return -float(np.linalg.norm(p - v[0]))
    if n == 2:
        return -_segment_distance(p, v[0], v[1])
    area2 = sum(v[i, 0] * v[(i + 1) % n, 1] - v[(i + 1) % n, 0] * v[i, 1] for i in range(n))
    sign = 1.0 if area2 > 0 else -1.0  # counter-clockwise: inside is left of every edge
    inside = True
    best = np.inf
    for i in range(n):
        a, b = v[i], v[(i + 1) % n]
        e = b - a
        length = float(np.linalg.norm(e))
        if length < 1e-9:
            continue
        cross = sign * (e[0] * (p - a)[1] - e[1] * (p - a)[0]) / length
        inside &= cross >= 0
        best = min(best, _segment_distance(p, a, b))
    return float(best if inside else -best)


def _segment_distance(p, a, b) -> float:
    e = b - a
    t = float(np.clip(np.dot(p - a, e) / max(float(np.dot(e, e)), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * e)))


def convex_hull(points_xy) -> np.ndarray:
    """Convex hull of 2-D points, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points_xy, float)})
    if len(pts) <= 2:
        return np.array(pts)

    def half(seq):
        out: list = []
        for p in seq:
            while (
                len(out) >= 2
                and (
                    (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                )
                <= 0
            ):
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


def capture_point(com, com_vel, ground_z: float) -> tuple[np.ndarray, float]:
    """Capture point (x, y) and the pendulum frequency omega (1/s)."""
    h = max(float(com[2]) - ground_z, 0.05)
    omega = float(np.sqrt(G / h))
    return np.asarray(com[:2], float) + np.asarray(com_vel[:2], float) / omega, omega


@dataclass
class BalanceState:
    com: np.ndarray  # (3,) whole robot incl. payload, world frame
    com_vel: np.ndarray  # (3,)
    feet: np.ndarray  # (4, 3) foot positions, FEET order
    contact: np.ndarray  # (4,) bool
    capture: np.ndarray  # (2,) capture point
    com_margin_m: float  # COM projection to the foot box edge (+ inside)
    capture_margin_m: float  # capture point to the foot box edge (+ inside)
    support: np.ndarray  # (k, 2) polygon of the feet in contact (k = 0..4)
    tilt_deg: float


def measure(env) -> BalanceState:
    """Balance state of a ``pace.sim.go1.Go1Env``-like env (needs ``model``, ``data``,
    ``trunk``, ``feet_pos()``, ``contacts()``, ``ground_z()`` and ``upright()``)."""
    import mujoco

    m, d = env.model, env.data
    mujoco.mj_subtreeVel(m, d)
    com = d.subtree_com[env.trunk].copy()
    vel = d.subtree_linvel[env.trunk].copy()
    feet = env.feet_pos()
    contact = np.asarray(env.contacts(), bool)
    ground = float(np.mean(feet[:, 2]))
    cp, _ = capture_point(com, vel, ground)
    box = feet[list(BOX_ORDER), :2]
    down = feet[contact, :2]
    support = convex_hull(down) if len(down) >= 3 else down
    tilt = float(np.degrees(np.arccos(np.clip(env.upright(), -1.0, 1.0))))
    return BalanceState(
        com=com,
        com_vel=vel,
        feet=feet,
        contact=contact,
        capture=cp,
        com_margin_m=polygon_margin(com[:2], box),
        capture_margin_m=polygon_margin(cp, box),
        support=support,
        tilt_deg=tilt,
    )
