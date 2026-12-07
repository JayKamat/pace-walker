"""Chaos events: obstacles that appear on or cross a route, a lidar that sees them, a tracker
that estimates how they move, and a local planner that steers around where they will be.

Concept: a planned route is only right for the world as it was mapped. On a real job things
turn up: a boulder that rolled down overnight, a crate someone left, a rock rolling across, a
person walking past, a cart. ``ChaosField`` spawns such events along the route as the robot
walks it (static ones pop up a few meters ahead; moving ones are timed to cross the route
about when the robot gets there; people weave a little and change pace). They are kinematic
bodies: they do not react to the robot, the worst case for a bystander that is not looking. A
robot that touches one is pushed by it. Each has a simple collision shape (sphere, box or
capsule) that the physics and the lidar use, and a separate natural look that is only drawn:
lumpy rocks, a slatted crate, a person in a hi-vis vest whose arms and legs swing, a hand cart.

The robot sees them with ``ObstacleLidar``, a HYPOTHETICAL 360-degree eight-layer lidar on its
back that returns only obstacle points (as if the ground were already filtered out), with
range noise and dropped returns. ``Tracker`` groups the points into clusters, matches clusters
to tracks frame to frame and estimates each track's velocity with an alpha-beta filter, so it
knows where a moving obstacle will be, not only where it is.

``Avoider`` replans ten times a second, in the spirit of the dynamic window approach (Fox,
Burgard and Thrun 1997): it rolls out every (forward, sideways, turn) command the walker
accepts for three seconds, predicts each tracked obstacle along a straight line at its
estimated velocity, and picks the command with the lowest cost

    cost = meters still to go to the route's look-ahead point
         + the route planner's ground price along the rollout (lambda x -ln(1 - p_fall))
         + sum over obstacles of  H x exp(-clearance / sigma(t))

The ground price matters: the route was planned around steep ground, and a dodge that steps
off it onto a slope trades a hit for a fall.

The second term is the expected price of a hit: the chance of touching an obstacle falls off
with the clearance, with a spread ``sigma`` that grows with how far ahead the prediction is.
``H``, the price of a hit, is where the load comes in: the energy a hit delivers grows with the
moving mass (robot + load), so ``H`` is scaled by (robot + load) / robot. Minimising the cost
gives a clearance of about ``sigma x ln(H / slope)``: a heavier robot keeps a wider safety
bubble, but only by the log of its mass, so it is not frozen by caution. (We measured the
walker's stopping distance first: it does not grow with load, so a stopping-distance bubble
would not be load-aware for this walker.) A command whose clearance drops below zero in the
next two seconds is refused unless every command does. The robot dodges by turning and slowing
down only: with 110 kg on its back, sidesteps and backing up made the walker fall.

Simulation only. The obstacles, the lidar and its filtering are hypothetical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

OBSTACLE_GROUP = 5  # geom group of the obstacles' collision shapes (the lidar sees only this)
OBSTACLE_BIT = 2  # contact bit: obstacles touch the robot's feet and body box, nothing else
PARK = np.array([0.0, 0.0, -50.0])  # where an unused obstacle waits, under the ground


@dataclass(frozen=True)
class Kind:
    """One kind of obstacle. ``sizes``: per slot (radius, or box half sizes), meters."""

    name: str
    shape: str  # "sphere", "box" or "capsule"
    sizes: tuple
    speed: tuple[float, float] = (0.0, 0.0)  # m/s; 0 = static
    rgba: tuple = (0.5, 0.5, 0.5, 1.0)
    weight: float = 1.0  # how often it is drawn

    @property
    def moving(self) -> bool:
        return self.speed[1] > 0


KINDS = (
    Kind("boulder", "sphere", (0.40, 0.50, 0.60), rgba=(0.50, 0.46, 0.40, 1.0)),
    Kind(
        "crate",
        "box",
        ((0.35, 0.30, 0.35), (0.45, 0.35, 0.40), (0.30, 0.45, 0.30)),
        rgba=(0.62, 0.45, 0.24, 1.0),
    ),  # fmt: skip
    Kind("rock", "sphere", (0.28, 0.35, 0.42), (0.6, 1.5), (0.30, 0.30, 0.33, 1.0)),
    Kind("walker", "capsule", ((0.22, 0.60),) * 3, (0.9, 1.5), (0.98, 0.52, 0.12, 1.0)),
    Kind("cart", "box", ((0.50, 0.35, 0.40),) * 3, (0.8, 1.8), (0.18, 0.45, 0.88, 1.0)),
)
KIND = {k.name: k for k in KINDS}


def footprint_m(kind: Kind, size) -> float:
    """Radius of the circle the obstacle covers on the ground."""
    if kind.shape == "box":
        return float(math.hypot(size[0], size[1]))
    return float(size if kind.shape == "sphere" else size[0])


def _height_m(kind: Kind, size) -> float:
    """Height of the obstacle's centre above the ground (boulders sit a third buried)."""
    if kind.shape == "sphere":
        return float(size) * (0.6 if not kind.moving else 1.0)
    if kind.shape == "box":
        return float(size[2])
    return float(size[0] + size[1])


def add_obstacle_bodies(spec, scale: float = 1.0) -> None:
    """Add every obstacle slot to a ``mujoco.MjSpec`` before it is compiled: one mocap body per
    slot with a hidden collision shape (``OBSTACLE_GROUP``, not drawn by default; its alpha is
    not 0 because ``mj_ray`` skips fully transparent geoms) and a coloured visual copy, plus
    a body box on the trunk so the robot's body, not only its feet, can be hit. The robot's feet
    and body box touch obstacles; the ground never does."""
    import mujoco

    g = mujoco.mjtGeom
    shapes = {"sphere": g.mjGEOM_SPHERE, "box": g.mjGEOM_BOX, "capsule": g.mjGEOM_CAPSULE}
    for kind in KINDS:
        for i, size in enumerate(kind.sizes):
            body = spec.worldbody.add_body(name=f"chaos_{kind.name}_{i}", mocap=True, pos=PARK)
            sz = [size, 0, 0] if kind.shape == "sphere" else list(size) + [0] * (3 - len(size))
            common = dict(type=shapes[kind.shape], size=sz, mass=0)  # kinematic: no mass
            body.add_geom(name=f"chaos_{kind.name}_{i}", group=OBSTACLE_GROUP,
                          contype=OBSTACLE_BIT, conaffinity=0, rgba=[0, 0, 0, 0.01],
                          **common)  # fmt: skip
            _add_look(spec, body, kind, size, f"chaos_{kind.name}_{i}",
                      np.random.default_rng(100 * len(kind.name) + i))  # fmt: skip
    trunk = spec.body("trunk")
    trunk.add_geom(name="chaos_bumper", type=g.mjGEOM_BOX, group=OBSTACLE_GROUP,
                   size=[0.19 * scale, 0.105 * scale, 0.08 * scale], pos=[0, 0, -0.02 * scale],
                   contype=0, conaffinity=OBSTACLE_BIT, mass=0, rgba=[0, 0, 0, 0])  # fmt: skip
    for geom in spec.geoms:
        if geom.name in ("FR", "FL", "RR", "RL"):
            geom.conaffinity = int(geom.conaffinity) | OBSTACLE_BIT


# --- looks: only what is drawn (group 1, no contacts, no mass); the physics and the lidar use
# the simple collision shapes above, so changing a look never changes a result
LIMBS = ("leg_l", "leg_r", "arm_l", "arm_r")  # a person's limbs: own mocap bodies, they swing
ROCK_TONES = ((0.50, 0.47, 0.42), (0.40, 0.37, 0.33), (0.60, 0.56, 0.49), (0.46, 0.40, 0.33))


def _quat_mul(out, a, b) -> None:
    import mujoco

    mujoco.mju_mulQuat(out, a, b)


def _quat(rng) -> list[float]:
    q = rng.normal(size=4)
    return list(q / np.linalg.norm(q))


def _vis(body, gtype, size, rgba, pos=(0, 0, 0), quat=(1, 0, 0, 0)) -> None:
    body.add_geom(type=gtype, size=list(size) + [0] * (3 - len(size)), pos=list(pos),
                  quat=list(quat), rgba=list(rgba), group=1, contype=0, conaffinity=0,
                  mass=0)  # fmt: skip


def _add_look(spec, body, kind: Kind, size, name: str, rng) -> None:
    """A natural look for one obstacle slot: lumpy rock (overlapping ellipsoids of mixed
    tones), a slatted wooden crate, a person in a hi-vis vest and hard hat whose arms and legs
    swing (``ChaosField`` moves them), or a hand cart with a bin, wheels and a handle."""
    import mujoco

    g = mujoco.mjtGeom
    if kind.name in ("boulder", "rock"):
        r = float(size)
        _vis(body, g.mjGEOM_ELLIPSOID, (r, 0.88 * r, 0.78 * r), (*ROCK_TONES[0], 1),
             quat=_quat(rng))  # fmt: skip
        for k in range(7):
            off = rng.normal(size=3) * 0.38 * r
            axes = r * rng.uniform(0.35, 0.7, 3)
            tone = ROCK_TONES[1 + k % 3]
            shade = rng.uniform(0.9, 1.08)
            _vis(body, g.mjGEOM_ELLIPSOID, axes, (*(min(1, c * shade) for c in tone), 1),
                 pos=off, quat=_quat(rng))  # fmt: skip
    elif kind.name == "crate":
        hx, hy, hz = size
        dark, light = (0.45, 0.32, 0.18, 1), (0.66, 0.50, 0.30, 1)
        _vis(body, g.mjGEOM_BOX, (0.97 * hx, 0.97 * hy, 0.97 * hz), dark)
        for z in np.linspace(-0.66, 0.66, 3) * hz:  # slats on all four sides
            for sx in (-1, 1):
                _vis(body, g.mjGEOM_BOX, (0.012, 0.93 * hy, 0.12 * hz), light,
                     pos=(sx * hx, 0, z))  # fmt: skip
            for sy in (-1, 1):
                _vis(body, g.mjGEOM_BOX, (0.93 * hx, 0.012, 0.12 * hz), light,
                     pos=(0, sy * hy, z))  # fmt: skip
        for sx in (-1, 1):  # corner posts
            for sy in (-1, 1):
                _vis(body, g.mjGEOM_BOX, (0.035, 0.035, hz), dark,
                     pos=(sx * (hx - 0.02), sy * (hy - 0.02), 0))  # fmt: skip
    elif kind.name == "walker":
        # the body frame is the collision capsule's centre, 0.82 m above the ground
        vest, shirt, skin = (0.98, 0.55, 0.10, 1), (0.30, 0.34, 0.40, 1), (0.85, 0.66, 0.52, 1)
        _vis(body, g.mjGEOM_CAPSULE, (0.15, 0.22), vest, pos=(0, 0, 0.33))
        _vis(body, g.mjGEOM_CAPSULE, (0.13, 0.08), (0.20, 0.22, 0.28, 1), pos=(0, 0, 0.06))
        _vis(body, g.mjGEOM_SPHERE, (0.11,), skin, pos=(0, 0, 0.80))
        _vis(body, g.mjGEOM_ELLIPSOID, (0.13, 0.13, 0.07), (0.98, 0.85, 0.10, 1),
             pos=(0, 0, 0.87))  # hard hat  # fmt: skip
        for limb in LIMBS:
            arm = limb.startswith("arm")
            b = spec.worldbody.add_body(name=f"{name}_{limb}", mocap=True, pos=PARK)
            length = 0.30 if arm else 0.40  # capsule half length
            _vis(b, g.mjGEOM_CAPSULE, (0.05 if arm else 0.075, length),
                 shirt if arm else (0.20, 0.22, 0.28, 1), pos=(0, 0, -length))  # fmt: skip
            if not arm:  # a boot
                _vis(b, g.mjGEOM_BOX, (0.11, 0.055, 0.04), (0.15, 0.12, 0.10, 1),
                     pos=(0.04, 0, -2 * length))  # fmt: skip
    elif kind.name == "cart":
        hx, hy, hz = size
        bin_rgba, metal = (0.16, 0.42, 0.30, 1), (0.25, 0.25, 0.27, 1)
        _vis(body, g.mjGEOM_BOX, (hx, hy, 0.5 * hz), bin_rgba, pos=(0, 0, 0.25 * hz))
        _vis(body, g.mjGEOM_BOX, (0.95 * hx, 0.95 * hy, 0.02), (0.35, 0.28, 0.20, 1),
             pos=(0, 0, 0.76 * hz))  # a load inside  # fmt: skip
        wheel = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]  # axle along y
        for sx in (-0.7, 0.7):
            for sy in (-1.03, 1.03):
                _vis(body, g.mjGEOM_CYLINDER, (0.32 * hz, 0.04), (0.08, 0.08, 0.08, 1),
                     pos=(sx * hx, sy * hy, -0.68 * hz), quat=wheel)  # fmt: skip
        for sy in (-0.8, 0.8):  # handle
            _vis(body, g.mjGEOM_CAPSULE, (0.025, 0.28), metal, pos=(-hx - 0.18, sy * hy, 0.9 * hz),
                 quat=[np.cos(0.5), 0, np.sin(-0.5), 0])  # fmt: skip
        _vis(body, g.mjGEOM_CAPSULE, (0.025, 0.8 * hy), metal, pos=(-hx - 0.4, 0, 1.25 * hz),
             quat=wheel)  # fmt: skip


@dataclass
class Event:
    """One chaos event on the route: ``s_m`` is the route distance it happens at."""

    id: int
    kind: str
    s_m: float
    side: float  # +1 / -1: which side of the route it comes from (or is offset to)
    speed: float
    jitter: float  # moving: heading error (rad); static: offset from the route (m)
    head_on: bool = False
    slot: int = -1
    pos: np.ndarray = field(default_factory=lambda: PARK.copy())
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    base_vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # before a person's weave
    born_s: float = -1.0
    travelled_m: float = 0.0
    hit: bool = False
    hit_t: float | None = None
    min_clear_m: float = math.inf
    done: bool = False
    skipped: bool = False


STATIC_LEAD_M = 6.0  # a static obstacle appears this far ahead of the robot, on its route
MOVING_LEAD_S = 6.0  # a moving one is spawned this long before it crosses the route
ROBOT_RADIUS_M = 0.24  # x robot scale: the circle around the trunk and feet (top view)


def draw_events(rng, route_len_m: float, per_10m: float, start_m: float = 8.0,
                end_margin_m: float = 8.0, kinds=KINDS) -> list[Event]:  # fmt: skip
    """Chaos events along a route: a Poisson process with ``per_10m`` events per 10 m of
    route, kinds drawn by weight, sides, speeds and offsets drawn uniformly."""
    out: list[Event] = []
    if per_10m <= 0:
        return out
    w = np.array([k.weight for k in kinds], float)
    s = start_m
    while True:
        s += float(rng.exponential(10.0 / per_10m))
        if s > route_len_m - end_margin_m:
            return out
        k = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
        out.append(
            Event(
                id=len(out),
                kind=k.name,
                s_m=s,
                side=float(rng.choice([-1.0, 1.0])),
                speed=float(rng.uniform(*k.speed)) if k.moving else 0.0,
                jitter=float(rng.uniform(-0.35, 0.35) if k.moving else rng.uniform(-0.5, 0.5)),
                head_on=bool(k.name == "cart" and rng.random() < 0.4),
            )
        )


def showcase_events(start_m: float = 8.0, gap_m: float = 7.0) -> list[Event]:
    """One of each kind, ``gap_m`` apart: for films that show every obstacle type."""
    plan = [
        ("boulder", 1.0, 0.0, 0.3, False),
        ("rock", -1.0, 1.1, 0.1, False),
        ("walker", 1.0, 1.2, -0.1, False),
        ("crate", -1.0, 0.0, -0.3, False),
        ("cart", 1.0, 1.1, 0.0, True),
        ("walker", -1.0, 1.0, 0.2, False),
        ("cart", -1.0, 1.3, 0.1, False),
    ]
    return [Event(i, k, start_m + i * gap_m, side, v, jit, head_on)
            for i, (k, side, v, jit, head_on) in enumerate(plan)]  # fmt: skip


class ChaosField:
    """Spawns, moves and retires the chaos events of one trip, and records hits.

    ``route_xy``: the route (world x, y); ``ground_z(x, y)``: terrain height. Call ``step``
    once per control step with the robot's route progress (m) and the sim time (s)."""

    def __init__(self, model, data, route_xy, ground_z, events: list[Event], dt: float):
        self.m, self.d = model, data
        self.route = np.asarray(route_xy, float)
        seg = np.diff(self.route, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
        self.ground_z = ground_z
        self.events, self.dt = events, dt
        self.slots: dict[str, list[tuple[int, int, object]]] = {}
        for kind in KINDS:
            pool = []
            for i, size in enumerate(kind.sizes):
                b = model.body(f"chaos_{kind.name}_{i}")
                pool.append((int(b.mocapid[0]), model.geom(f"chaos_{kind.name}_{i}").id, size))
            self.slots[kind.name] = pool
        self.free = {k: list(range(len(v))) for k, v in self.slots.items()}
        self.limbs = {  # walker slot -> mocap ids of its arms and legs
            i: [int(model.body(f"chaos_walker_{i}_{limb}").mocapid[0]) for limb in LIMBS]
            for i in range(len(KIND["walker"].sizes))
        }
        self.geom_event: dict[int, Event] = {}
        self.bumper = model.geom("chaos_bumper").id
        feet = [model.geom(f).id for f in ("FR", "FL", "RR", "RL")]
        self.robot_geoms = {self.bumper, *feet}
        self.trunk = model.geom_bodyid[self.bumper]
        self.scale_r = ROBOT_RADIUS_M
        self._pending = sorted(events, key=lambda e: e.s_m)
        for mid, _, _ in (s for pool in self.slots.values() for s in pool):
            data.mocap_pos[mid] = PARK
        for mids in self.limbs.values():
            data.mocap_pos[mids] = PARK

    def point(self, s_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Route point at distance ``s_m`` and the unit tangent there."""
        i = int(np.clip(np.searchsorted(self.s, s_m) - 1, 0, len(self.route) - 2))
        a, b = self.route[i], self.route[i + 1]
        t = (s_m - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        tan = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        return a + t * (b - a), tan

    @property
    def active(self) -> list[Event]:
        return [e for e in self.events if e.slot >= 0 and not e.done]

    def _place(self, e: Event) -> None:
        kind = KIND[e.kind]
        mid, _, size = self.slots[e.kind][e.slot]
        z = self.ground_z(float(e.pos[0]), float(e.pos[1])) + _height_m(kind, size)
        self.d.mocap_pos[mid] = [e.pos[0], e.pos[1], z]
        if kind.moving:
            yaw = math.atan2(e.vel[1], e.vel[0])
            if kind.shape == "sphere":  # roll: turn about the axis across the motion
                ang = e.travelled_m / float(size)
                ax = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
                self.d.mocap_quat[mid] = [math.cos(ang / 2), *(math.sin(ang / 2) * ax)]
            else:
                self.d.mocap_quat[mid] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            if kind.name == "walker":
                self._pose_person(e, yaw, np.array([e.pos[0], e.pos[1], z]))

    def _pose_person(self, e: Event, yaw: float, centre: np.ndarray) -> None:
        """Swing a person's arms and legs with their stride (1.4 m per step cycle) and bob the
        body; legs hang from the hips, arms from the shoulders."""
        mid = self.slots["walker"][e.slot][0]
        phase = 2 * math.pi * e.travelled_m / 1.4
        bob = 0.03 * abs(math.cos(phase))
        self.d.mocap_pos[mid, 2] += bob
        c, s_ = math.cos(yaw), math.sin(yaw)
        side = np.array([-s_, c, 0.0])
        qyaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        swings = (0.45, -0.45, -0.35, 0.35)  # left leg, right leg, left arm, right arm
        anchors = ((0.09, 0.02), (-0.09, 0.02), (0.21, 0.52), (-0.21, 0.52))  # (side, up)
        for limb_mid, amp, (off, up) in zip(self.limbs[e.slot], swings, anchors, strict=True):
            a = amp * math.sin(phase)
            qp = np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])  # pitch about its y
            q = np.zeros(4)
            _quat_mul(q, qyaw, qp)
            self.d.mocap_quat[limb_mid] = q
            self.d.mocap_pos[limb_mid] = centre + side * off + np.array([0, 0, up + bob])

    def _spawn(self, e: Event, t: float) -> None:
        if not self.free[e.kind]:
            e.skipped, e.done = True, True
            return
        e.slot = self.free[e.kind].pop(0)
        p, tan = self.point(e.s_m)
        nrm = np.array([-tan[1], tan[0]])
        if not KIND[e.kind].moving:
            e.pos = p + nrm * e.jitter
        elif e.head_on:  # a cart coming down the route toward the robot
            ahead = e.speed * MOVING_LEAD_S
            q, tan2 = self.point(e.s_m + ahead)
            e.pos = q + np.array([-tan2[1], tan2[0]]) * 0.3 * e.side
            e.vel = -tan2 * e.speed
        else:  # crosses the route at s_m about when the robot gets there
            c, s_ = math.cos(e.jitter), math.sin(e.jitter)
            heading = -e.side * nrm
            heading = np.array([c * heading[0] - s_ * heading[1], s_ * heading[0] + c * heading[1]])
            e.pos = p - heading * e.speed * MOVING_LEAD_S
            e.vel = heading * e.speed
        e.born_s = t
        e.base_vel = e.vel.copy()
        mid, gid, _ = self.slots[e.kind][e.slot]
        self.geom_event[gid] = e
        self.d.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]
        self._place(e)

    def _retire(self, e: Event) -> None:
        mid, gid, _ = self.slots[e.kind][e.slot]
        self.d.mocap_pos[mid] = PARK
        if e.kind == "walker":
            self.d.mocap_pos[self.limbs[e.slot]] = PARK
        self.geom_event.pop(gid, None)
        self.free[e.kind].append(e.slot)
        e.done = True

    def step(self, robot_s: float, t: float, robot_speed: float = 0.8) -> None:
        robot_xy = self.d.qpos[:2]
        while self._pending:
            e = self._pending[0]
            lead = STATIC_LEAD_M if not KIND[e.kind].moving else robot_speed * MOVING_LEAD_S
            if robot_s < e.s_m - lead:
                break
            self._pending.pop(0)
            self._spawn(e, t)
        for e in self.active:
            kind = KIND[e.kind]
            if kind.moving:
                if e.kind == "walker":  # people weave a little and change pace
                    w = 2 * math.pi * e.travelled_m / 6.0 + e.id
                    a = 0.22 * math.sin(w)
                    ca, sa = math.cos(a), math.sin(a)
                    b = e.base_vel * (1.0 + 0.1 * math.sin(0.7 * w))
                    e.vel = np.array([ca * b[0] - sa * b[1], sa * b[0] + ca * b[1]])
                e.pos = e.pos + e.vel * self.dt
                e.travelled_m += e.speed * self.dt
                self._place(e)
                if e.travelled_m > 2 * e.speed * MOVING_LEAD_S + 4.0:
                    self._retire(e)
                    continue
            elif robot_s > e.s_m + STATIC_LEAD_M:
                self._retire(e)
                continue
            size = self.slots[e.kind][e.slot][2]
            gap = float(np.linalg.norm(e.pos - robot_xy)) - footprint_m(kind, size)
            e.min_clear_m = min(e.min_clear_m, gap - self.scale_r)
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.geom_event and b in self.robot_geoms:
                    e = self.geom_event[a]
                    if not e.hit:
                        e.hit, e.hit_t = True, t

    def blocked(self, xy, clear_m: float) -> bool:
        """True if an active obstacle is within ``clear_m`` of ``xy`` (where not to stand up)."""
        for e in self.active:
            size = self.slots[e.kind][e.slot][2]
            if np.linalg.norm(e.pos - np.asarray(xy)) < footprint_m(KIND[e.kind], size) + clear_m:
                return True
        return False


# --- perception ---------------------------------------------------------------------------
LIDAR_ELEV_DEG = (-30.0, -22.0, -15.0, -10.0, -6.0, -3.0, 0.0, 4.0)
LIDAR_BEAMS, LIDAR_RANGE_M, LIDAR_NOISE_M, LIDAR_DROP = 180, 12.0, 0.02, 0.05
LIDAR_EVERY = 5  # control steps: 10 Hz


class ObstacleLidar:
    """HYPOTHETICAL 360-degree lidar on the trunk: ``LIDAR_BEAMS`` beams in each of the
    ``LIDAR_ELEV_DEG`` layers, up to ``LIDAR_RANGE_M``. It returns obstacle points only (the
    ground is assumed filtered out), with range noise and dropped returns."""

    def __init__(self, model, data, trunk_body: int, scale: float, rng):
        self.m, self.d, self.trunk, self.rng = model, data, int(trunk_body), rng
        self.mount = 0.12 * scale
        az = np.linspace(0, 2 * np.pi, LIDAR_BEAMS, endpoint=False)
        el = np.radians(LIDAR_ELEV_DEG)
        A, E = np.meshgrid(az, el)
        self.dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
        self.dirs = self.dirs.reshape(-1, 3)
        self.n = len(self.dirs)
        self.group = np.zeros(6, np.uint8)
        self.group[OBSTACLE_GROUP] = 1
        self.targets = [g for g in range(model.ngeom) if model.geom_group[g] == OBSTACLE_GROUP
                        and model.body_mocapid[model.geom_bodyid[g]] >= 0]  # fmt: skip
        self.points = np.zeros((0, 3))
        self.origin = np.zeros(3)

    def scan(self) -> np.ndarray:
        """World points (n, 3) of this sweep's returns. Only beams that point at an obstacle's
        bounding sphere are cast (``mj_ray``, one beam at a time; the others would return
        nothing anyway). ``mj_multiRay`` is not used: it missed the moving bodies."""
        import mujoco

        from pace.core.geometry import yaw_of

        d, m = self.d, self.m
        yaw = yaw_of(d.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        dirs = self.dirs @ rot.T
        self.origin = d.xpos[self.trunk] + np.array([0, 0, self.mount])
        aim = np.zeros(self.n, bool)
        for g in self.targets:
            rel = d.geom_xpos[g] - self.origin
            dist = float(np.linalg.norm(rel))
            if dist > LIDAR_RANGE_M + m.geom_rbound[g] or dist < 1e-6:
                continue
            half = math.asin(min(1.0, m.geom_rbound[g] / dist))
            aim |= dirs @ (rel / dist) >= math.cos(half + 0.02)
        pts, gid = [], np.zeros(1, np.int32)
        for i in np.flatnonzero(aim & (self.rng.random(self.n) > LIDAR_DROP)):
            r = mujoco.mj_ray(m, d, self.origin, dirs[i], self.group, 1, self.trunk, gid)
            if 0 < r < LIDAR_RANGE_M:
                pts.append(self.origin + dirs[i] * (r + self.rng.normal(0, LIDAR_NOISE_M)))
        self.points = np.array(pts) if pts else np.zeros((0, 3))
        return self.points


def clusters(points_xy: np.ndarray, gap_m: float = 0.6) -> list[np.ndarray]:
    """Group 2-D points: two points closer than ``gap_m`` are in the same cluster."""
    n = len(points_xy)
    if n == 0:
        return []
    near = np.linalg.norm(points_xy[:, None] - points_xy[None], axis=2) < gap_m
    label = -np.ones(n, int)
    k = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        stack = [i]
        label[i] = k
        while stack:
            j = stack.pop()
            for nb in np.flatnonzero(near[j] & (label < 0)):
                label[nb] = k
                stack.append(nb)
        k += 1
    return [points_xy[label == i] for i in range(k)]


@dataclass
class Track:
    id: int
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    hits: int = 1
    last_t: float = 0.0

    @property
    def moving(self) -> bool:
        return self.hits >= 3 and float(np.linalg.norm(self.vel)) > 0.2


class Tracker:
    """Clusters -> tracks with an alpha-beta filter (position and velocity). A cluster's
    centre is pushed away from the sensor by half its radius, since a lidar sees only the
    near face. Tracks not seen for ``forget_s`` are dropped."""

    ALPHA, BETA, GATE_M, FORGET_S = 0.5, 0.25, 1.2, 0.6

    def __init__(self):
        self.tracks: list[Track] = []
        self._next = 0
        self._t = None

    def update(self, points_xyz: np.ndarray, origin_xy, t: float) -> list[Track]:
        dt = 0.1 if self._t is None else max(t - self._t, 1e-3)
        self._t = t
        obs = []
        for c in clusters(points_xyz[:, :2] if len(points_xyz) else np.zeros((0, 2))):
            centre = c.mean(axis=0)
            r = max(0.2, float(np.linalg.norm(c - centre, axis=1).max()))
            away = centre - np.asarray(origin_xy)
            away /= max(float(np.linalg.norm(away)), 1e-6)
            obs.append((centre + away * 0.5 * r, r))
        used = set()
        for tr in sorted(self.tracks, key=lambda x: -x.hits):
            pred = tr.pos + tr.vel * dt
            best, best_d = None, self.GATE_M + float(np.linalg.norm(tr.vel)) * dt
            for i, (p, _) in enumerate(obs):
                dd = float(np.linalg.norm(p - pred))
                if i not in used and dd < best_d:
                    best, best_d = i, dd
            if best is None:
                tr.pos = pred
                continue
            used.add(best)
            p, r = obs[best]
            res = p - pred
            tr.pos = pred + self.ALPHA * res
            tr.vel = tr.vel + self.BETA * res / dt
            tr.radius = 0.7 * tr.radius + 0.3 * max(r, tr.radius)
            tr.hits += 1
            tr.last_t = t
        for i, (p, r) in enumerate(obs):
            if i not in used:
                self.tracks.append(Track(self._next, p, np.zeros(2), r, last_t=t))
                self._next += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= self.FORGET_S]
        return self.tracks


# --- planning ------------------------------------------------------------------------------
HORIZON_S, PLAN_DT = 3.0, 0.1
HARD_S = 2.0  # a command that touches an obstacle within this long is refused
SIGMA0_M, SIGMA_GROW = 0.25, 0.15  # prediction spread: at t s ahead, SIGMA0 + GROW x t
HIT_PRICE_M = 4.0  # price of a hit for the robot without load, in meters of walking
SIDE_PRICE, TURN_PRICE, CHANGE_PRICE, NOMINAL_BONUS = 1.0, 0.25, 0.3, 0.3
SPEEDS = (0.0, 0.25, 0.5, 0.8)
# no sidesteps and no backing up: in our first trials at 110 kg, dodges that used them (0.4 m/s
# sideways, 0.3 m/s back) caused most of the falls; turning and slowing alone caused almost none
SIDES = (0.0,)
TURNS = tuple(np.linspace(-1.2, 1.2, 9))


def payload_factor(robot_kg: float, payload_kg: float) -> float:
    """How much more a hit costs with the load: impact energy grows with the moving mass."""
    return (robot_kg + payload_kg) / robot_kg


def bubble_m(factor: float) -> float:
    """The clearance the cost settles on beside a still obstacle, if a meter of detour costs
    about a meter: where the hit price's slope H / sigma x exp(-c / sigma) drops to 1, that is
    c = sigma x ln(H / sigma). Drawn as a ring around the robot in films."""
    return SIGMA0_M * math.log(max(HIT_PRICE_M * factor / SIGMA0_M, 1.0))


class Avoider:
    """Local planner over walker commands (see the module docstring).

    ``factor``: hit price multiplier (``payload_factor``; 1 = load-blind). ``predict``: False
    treats every track as standing still (no velocity estimate)."""

    def __init__(self, robot_radius_m: float, factor: float = 1.0, predict: bool = True,
                 ground_price=None):  # fmt: skip
        self.r, self.factor, self.predict = float(robot_radius_m), float(factor), bool(predict)
        # ground_price(points (n, 2)) -> price per meter of walking there (the route planner's
        # fall-risk term), so a detour does not wander onto ground the route was planned around
        self.ground_price = ground_price
        cmds = np.array([(v, s, w) for v in SPEEDS for s in SIDES for w in TURNS])
        cmds = cmds[~((cmds[:, 0] == 0) & (cmds[:, 1] == 0) & (cmds[:, 2] != 0))]
        cmds = cmds[~((cmds[:, 0] >= 0.5) & (np.abs(cmds[:, 2]) > 0.6))]  # no hard turns at speed
        self.cmds = cmds
        self.ts = np.arange(1, int(HORIZON_S / PLAN_DT) + 1) * PLAN_DT
        self.last = np.array([0.8, 0.0, 0.0])
        self.best_path = np.zeros((0, 2))
        self.min_clear = math.inf

    def rollouts(self, xy, yaw: float, cmds=None) -> np.ndarray:
        """(n_cmd, n_t, 2) positions under each constant command."""
        v, s, w = (self.cmds if cmds is None else cmds).T
        th = yaw + w[:, None] * self.ts[None]
        vx = v[:, None] * np.cos(th) - s[:, None] * np.sin(th)
        vy = v[:, None] * np.sin(th) + s[:, None] * np.cos(th)
        return np.asarray(xy)[None, None] + np.cumsum(np.stack([vx, vy], -1), axis=1) * PLAN_DT

    def command(self, xy, yaw: float, target_xy, tracks: list[Track], nominal=None) -> np.ndarray:
        """The command to walk now. ``nominal``: the plain route-following command; it is one
        of the candidates and is preferred, so the robot only leaves its route for a reason."""
        cmds = self.cmds if nominal is None else np.vstack([self.cmds, nominal])
        paths = self.rollouts(xy, yaw, cmds)
        cost = np.linalg.norm(paths[:, -1] - np.asarray(target_xy), axis=1)
        # sidestepping and hard turns under a heavy load are what makes the walker stumble
        cost += SIDE_PRICE * np.abs(cmds[:, 1]) + TURN_PRICE * np.abs(cmds[:, 2])
        cost += CHANGE_PRICE * np.linalg.norm(cmds - self.last, axis=1)
        if nominal is not None:
            cost[-1] -= NOMINAL_BONUS
        if self.ground_price is not None:
            step = np.linalg.norm(np.diff(paths, axis=1), axis=2)  # (n_cmd, n_t - 1)
            price = self.ground_price(paths[:, 1:].reshape(-1, 2)).reshape(step.shape)
            cost += (price * step).sum(1)
        clear_all = np.full(len(cmds), np.inf)
        hard = self.ts <= HARD_S
        sigma = SIGMA0_M + SIGMA_GROW * self.ts
        for tr in tracks:
            vel = tr.vel if (self.predict and tr.hits >= 3) else np.zeros(2)
            ob = tr.pos[None] + vel[None] * self.ts[:, None]  # (n_t, 2)
            clear = np.linalg.norm(paths - ob[None], axis=2) - tr.radius - self.r
            cost += HIT_PRICE_M * self.factor * np.exp(-np.clip(clear, 0, None) / sigma).max(1)
            clear_all = np.minimum(clear_all, clear[:, hard].min(1))
        ok = clear_all > 0.0
        # if nothing is safe, get as far from the nearest obstacle as possible
        cost = np.where(ok, cost, np.inf) if ok.any() else -clear_all
        i = int(np.argmin(cost))
        self.last = cmds[i].copy()
        self.best_path = paths[i]
        self.min_clear = float(clear_all[i])
        return self.last
