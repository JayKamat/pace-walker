"""Ground chaos: the surface under each foot (ice, mud, sand, gravel, loose rock, grass,
puddles, snow, ...) and what it does to the foot: slip, sink, drag and rolling stones.

Concept: a route can be the right shape and still go wrong underfoot. A heightfield (the
lidar map) gives the ground's shape but every point of it is the same rubber-on-dirt contact.
Real ground is not: a patch of ice, a puddle, a strip of mud or a scree of loose stones under
one foot can make a heavy walker slide, sink or stumble. ``GroundMap`` lays ground types over
the world (one type, stripes, a left/right split, a patchwork of blobs, a course of types one
after another), and ``GroundEnv`` gives each foot, at every 4 ms physics step, the contact of
the ground it is on. Four effects, each a textbook model:

* **Coulomb friction** ``|f_t| <= mu f_n``. ``mu`` is drawn per stance (every touchdown) from
  the type's range, so gravel or wet grass feel a little different every step.
* **Bekker sinkage** ``p = (k_c / b + k_phi) z^n`` (pressure p under a plate of width b at
  sinkage z). Solving ``p(z) A(z) = W`` for the foot's share ``W`` of the robot's weight gives
  how deep a foot sinks; a soft layer is ``layer_m`` deep (firm ground below it). The contact
  is then a spring-damper whose stiffness is chosen each episode so a standing foot sinks
  exactly that much, so a heavier load sinks deeper.
* **Janosi-Hanamoto shear** ``tau = tau_max (1 - exp(-j / K))``: granular or soft soil only
  holds once the foot has sheared it by a few centimetres ``j``. The foot's friction grows
  from almost nothing at touchdown to ``mu`` as it slips, so each step in sand slides back a
  little.
* **Drag**: a foot buried ``delta`` deep in mud, sand or snow is held back by
  ``-c delta v`` (mud also sucks on the way up); water in a puddle adds a quadratic drag
  ``-1/2 rho C_d A |v| v`` on the leg; tall grass snags swinging feet.

and one random event: on gravel and loose rock a stone may **roll** under a loaded foot
(probability per touchdown). For a short moment the foot is on a ball bearing (``mu`` about
0.05) and is pushed sideways in a random direction.

``SlipGovernor`` is a reflex on top of any walker: it estimates slip from the feet in stance
(proprioception only, no camera) and slows the walk while the ground is letting go.

Friction values for grass, rock and asphalt are measured on a robot foot (Brandao et al.
2017); Bekker and Janosi values for sand, loam and clay come from terramechanics tables (Wong;
Smith 2014; Guo 2016, via Dallas et al. 2019); ice, wet rock, mud, snow, puddles and stones
are engineering estimates. Details and the math: docs/engineering/GROUND_CHAOS.md.
Simulation only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

G = 9.81
RHO_WATER, CD_LEG = 1000.0, 1.2


@dataclass(frozen=True)
class Soil:
    """Bekker pressure-sinkage and Janosi shear parameters (SI)."""

    kc: float  # cohesive modulus, N / m^(n+1)
    kphi: float  # frictional modulus, N / m^(n+2)
    n: float  # sinkage exponent
    shear_k_m: float  # Janosi-Hanamoto shear deformation modulus K, m
    layer_m: float  # depth of the soft layer (firm ground under it), m


@dataclass(frozen=True)
class Ground:
    """One ground type. ``mu`` is the Coulomb friction range drawn per stance."""

    name: str
    label: str
    color: tuple[float, float, float]
    mu: tuple[float, float]
    soil: Soil | None = None  # None: rigid (no sinkage, no shear)
    yield_mps: float = 0.5  # how fast the soil gives way under a foot, m/s
    creep_mps: float = 0.0  # mud: a loaded foot keeps sinking slowly, m/s
    drag: float = 0.0  # buried-foot drag c, N s / m per m of depth (x robot scale^2)
    suction: float = 0.0  # extra drag while a buried foot lifts (mud), same units
    water_m: float = 0.0  # puddle depth, m
    grass_m: float = 0.0  # grass height, m (snags swinging feet)
    snag: float = 0.0  # grass snag drag, N s / m (x robot scale^2)
    roll_p: float = 0.0  # chance a stone rolls under a foot at touchdown
    roll_s: tuple[float, float] = (0.06, 0.15)  # how long a roll lasts, s
    roll_push: float = 0.0  # sideways push while rolling, x the foot's share of weight
    source: str = "estimate"


SAND = Soil(kc=1.0e3, kphi=1.5286e6, n=1.08, shear_k_m=0.024, layer_m=0.10)  # Guo 2016
LOAM = Soil(kc=5.3e3, kphi=1.515e6, n=0.7, shear_k_m=0.025, layer_m=0.06)  # Smith 2014
CLAY = Soil(kc=13.2e3, kphi=0.6922e6, n=0.5, shear_k_m=0.010, layer_m=0.08)  # Smith 2014
MUD = Soil(kc=2.0e3, kphi=0.25e6, n=0.5, shear_k_m=0.010, layer_m=0.12)  # wet clay, estimate
SNOW = Soil(kc=4.37e3, kphi=0.19672e6, n=1.6, shear_k_m=0.02, layer_m=0.10)  # Wong, check
GRAVEL = Soil(kc=0.0, kphi=40e6, n=1.0, shear_k_m=0.008, layer_m=0.02)  # estimate
PUDDLE_BED = Soil(kc=5.3e3, kphi=1.515e6, n=0.7, shear_k_m=0.025, layer_m=0.03)

GROUNDS: dict[str, Ground] = {
    g.name: g
    for g in [
        Ground("firm", "Firm dirt", (0.55, 0.47, 0.36), (0.6, 0.9), source="baseline"),
        Ground("grass", "Grass", (0.36, 0.55, 0.25), (0.43, 0.63),
               soil=replace(LOAM, layer_m=0.015), grass_m=0.15, snag=12.0,
               source="mu measured on a robot foot, 0.53 +- 0.10 (Brandao 2017)"),
        Ground("wet_grass", "Wet grass", (0.28, 0.48, 0.24), (0.25, 0.4),
               soil=replace(LOAM, layer_m=0.02), grass_m=0.15, snag=12.0),
        Ground("wet_rock", "Wet rock", (0.42, 0.45, 0.48), (0.3, 0.45)),
        Ground("moss", "Moss / wet leaves", (0.33, 0.42, 0.22), (0.15, 0.3)),
        Ground("ice", "Ice", (0.78, 0.88, 0.95), (0.05, 0.15)),
        Ground("snow", "Snow", (0.93, 0.94, 0.96), (0.2, 0.35), soil=SNOW,
               drag=150.0),
        Ground("mud", "Mud", (0.33, 0.24, 0.16), (0.25, 0.4), soil=MUD, creep_mps=0.02,
               drag=400.0, suction=800.0),
        Ground("clay", "Wet clay", (0.52, 0.36, 0.25), (0.35, 0.5), soil=CLAY,
               drag=150.0, source="Bekker clay (Smith 2014)"),
        Ground("sand", "Dry sand", (0.86, 0.76, 0.55), (0.45, 0.6), soil=SAND,
               drag=200.0, source="Bekker sand (Guo 2016)"),
        Ground("gravel", "Gravel", (0.6, 0.58, 0.55), (0.45, 0.7), soil=GRAVEL, roll_p=0.12,
               roll_push=0.15),
        Ground("loose_rock", "Loose rock / scree", (0.5, 0.48, 0.46), (0.4, 0.8),
               roll_p=0.35, roll_s=(0.08, 0.2), roll_push=0.3),
        Ground("puddle", "Puddle", (0.35, 0.45, 0.55), (0.25, 0.4), soil=PUDDLE_BED, drag=100.0,
               water_m=0.10),
    ]
}  # fmt: skip
KINDS = tuple(GROUNDS)
ROLL_MU = 0.05  # a foot on a rolling stone
FOOT_NAMES = ("FR", "FL", "RR", "RL")


HARDPAN_M = 0.005  # below the soft layer the force doubles every this many meters (firm)


def bekker_force(z: float, foot_r: float, soil: Soil) -> float:
    """Force (N) that holds a ball foot of radius ``foot_r`` at sinkage ``z``:
    ``(k_c / b + k_phi) z^n A(z)``. The contact is a circle of radius ``a = sqrt(2 r z - z^2)``
    (``b = 2a``, ``A = pi a^2``); below ``z = r`` the lower leg is a cylinder of the same
    radius. Past the soft layer the firm ground underneath pushes back steeply."""
    zz = min(max(z, 1e-6), soil.layer_m)
    a = math.sqrt(max(2 * foot_r * zz - zz * zz, 1e-12)) if zz < foot_r else foot_r
    f = (soil.kc / (2 * a) + soil.kphi) * zz**soil.n * math.pi * a * a
    if z > soil.layer_m:
        f *= 1.0 + (z - soil.layer_m) / HARDPAN_M
    return f


def bekker_sinkage(load_n: float, foot_r: float, soil: Soil) -> float:
    """Static sinkage (m) of the foot pressed with ``load_n``: solves ``bekker_force = W``,
    capped at the soft layer's depth."""

    def force(z):
        return bekker_force(z, foot_r, soil)

    if force(soil.layer_m) <= load_n:
        return soil.layer_m
    lo, hi = 0.0, soil.layer_m
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if force(mid) < load_n else (lo, mid)
    return 0.5 * (lo + hi)


def janosi(mu: float, slip_m: float, shear_k_m: float, floor: float = 0.15) -> float:
    """Friction a soil offers after the foot has sheared it by ``slip_m``:
    ``mu (1 - exp(-j / K))``, never below ``floor x mu`` (the foot always grips a little)."""
    return mu * max(floor, 1.0 - math.exp(-slip_m / shear_k_m))


# --- where each ground is ------------------------------------------------------------------


@dataclass
class GroundMap:
    """Ground types on a square grid over the world (meters, robot start near the origin).
    ``kinds[i]`` names type ``i``; ``grid[row, col]`` is the type at
    ``x = x0 + col * cell_m``, ``y = y0 + row * cell_m`` (outside the grid: type 0)."""

    kinds: tuple[str, ...]
    grid: np.ndarray
    cell_m: float = 0.25
    x0: float = -5.0
    y0: float = -10.0
    name: str = ""
    tags: dict = field(default_factory=dict)

    def at(self, x: float, y: float) -> int:
        c = int((x - self.x0) / self.cell_m)
        r = int((y - self.y0) / self.cell_m)
        if 0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]:
            return int(self.grid[r, c])
        return 0

    def ground(self, x: float, y: float) -> Ground:
        return GROUNDS[self.kinds[self.at(x, y)]]

    def shares(self) -> dict[str, float]:
        n = np.bincount(self.grid.ravel(), minlength=len(self.kinds)) / self.grid.size
        return {k: float(v) for k, v in zip(self.kinds, n, strict=True)}

    # constructors (robot walks east, +x, from x = 0)
    @classmethod
    def _blank(cls, kinds, length_m=40.0, width_m=20.0, cell_m=0.25, x0=-5.0, **kw):
        nr, nc = int(width_m / cell_m), int(length_m / cell_m)
        return cls(tuple(kinds), np.zeros((nr, nc), np.int8), cell_m, x0, -width_m / 2, **kw)

    def _xy(self):
        r, c = np.mgrid[0 : self.grid.shape[0], 0 : self.grid.shape[1]]
        return self.x0 + (c + 0.5) * self.cell_m, self.y0 + (r + 0.5) * self.cell_m

    @classmethod
    def uniform(cls, kind: str, start_m: float = 1.0, **kw) -> GroundMap:
        """Firm ground for the first ``start_m`` meters (the walker gets going), then ``kind``."""
        g = cls._blank(("firm", kind), name=kind, tags={"layout": "uniform", "kind": kind}, **kw)
        x, _ = g._xy()
        g.grid[x >= start_m] = 1
        return g

    @classmethod
    def stripes(cls, kinds, band_m: float = 1.0, start_m: float = 1.0, **kw) -> GroundMap:
        """Bands across the path, ``band_m`` wide, cycling through ``kinds``: an edge every
        band, the hardest case for a walker that has just got used to one ground."""
        ks = ("firm", *kinds)
        g = cls._blank(ks, name="stripes " + "/".join(kinds), tags={"layout": "stripes"}, **kw)
        x, _ = g._xy()
        band = np.floor((x - start_m) / band_m).astype(int) % len(kinds) + 1
        g.grid[:] = np.where(x >= start_m, band, 0)
        return g

    @classmethod
    def split(cls, left: str, right: str, start_m: float = 1.0, **kw) -> GroundMap:
        """Left feet on one ground, right feet on another (split-mu: the robot is pulled
        toward the grippier side and yaws)."""
        g = cls._blank(("firm", left, right), name=f"split {left}|{right}",
                       tags={"layout": "split"}, **kw)  # fmt: skip
        x, y = g._xy()
        g.grid[(x >= start_m) & (y >= 0)] = 1
        g.grid[(x >= start_m) & (y < 0)] = 2
        return g

    @classmethod
    def patchwork(cls, rng, kinds=KINDS, blob_m=(0.6, 3.0), firm_share=0.25,
                  start_m: float = 1.0, **kw) -> GroundMap:  # fmt: skip
        """Random blobs (a Voronoi diagram with random cell sizes) of random types: edges
        everywhere and every pairing of grounds, the training layout."""
        ks = ("firm", *[k for k in kinds if k != "firm"])
        g = cls._blank(ks, name="patchwork", tags={"layout": "patchwork"}, **kw)
        x, y = g._xy()
        area = (x.max() - x.min()) * (y.max() - y.min())
        n = max(4, int(area / (np.mean(blob_m) ** 2)))
        sx = rng.uniform(x.min(), x.max(), n)
        sy = rng.uniform(y.min(), y.max(), n)
        w = rng.uniform(blob_m[0], blob_m[1], n)  # bigger weight: bigger blob
        types = np.where(rng.random(n) < firm_share, 0, rng.integers(1, len(ks), n))
        w2 = (w**2).astype(np.float32)
        for r0 in range(0, x.shape[0], 16):  # in row blocks: the full array can be large
            xs, ys = x[r0 : r0 + 16, :, None], y[r0 : r0 + 16, :, None]
            d = ((xs - sx) ** 2 + (ys - sy) ** 2).astype(np.float32)
            g.grid[r0 : r0 + 16] = types[np.argmin(d / w2, axis=-1)]
        g.grid[x < start_m] = 0
        return g

    @classmethod
    def course(cls, kinds, leg_m: float = 4.0, start_m: float = 1.0, **kw) -> GroundMap:
        """``kinds`` one after another along the path, ``leg_m`` each (a trip across a site)."""
        ks = ("firm", *dict.fromkeys(kinds))
        g = cls._blank(ks, name="course", tags={"layout": "course"}, **kw)
        x, _ = g._xy()
        idx = np.floor((x - start_m) / leg_m).astype(int)
        for i, k in enumerate(kinds):
            g.grid[idx == i] = ks.index(k)
        return g


@dataclass(frozen=True)
class GroundRanges:
    """Training: a fresh ground layout every episode (domain randomisation). ``p_on``: chance
    the episode has special ground at all; then a patchwork (``p_patch``), stripes or split."""

    kinds: tuple[str, ...] = KINDS
    p_on: float = 0.75
    p_patch: float = 0.6
    p_split: float = 0.15
    blob_m: tuple[float, float] = (0.6, 3.0)
    stripe_m: tuple[float, float] = (0.5, 3.0)
    firm_share: float = 0.25

    def draw(self, rng, length_m: float = 44.0, width_m: float = 24.0, x0: float = -12.0):
        """A layout around the start (the robot starts near x = y = 0 and walks any way)."""
        kw = dict(length_m=length_m, width_m=width_m, x0=x0, start_m=x0 - 1.0)
        if rng.random() < 0.5:  # start right on the special ground, or walk onto it
            kw["start_m"] = float(rng.uniform(-2.0, 3.0))
        kinds = [k for k in self.kinds if k != "firm"]
        u = rng.random()
        if rng.random() >= self.p_on:
            return GroundMap.uniform("firm", **kw)
        if u < self.p_patch:
            return GroundMap.patchwork(rng, kinds, self.blob_m, self.firm_share, **kw)
        if u < self.p_patch + self.p_split:
            a, b = rng.choice(kinds, 2, replace=False)
            return GroundMap.split(str(a), str(b), **kw)
        pick = list(rng.choice(kinds, int(rng.integers(2, 4)), replace=False))
        return GroundMap.stripes(pick, float(rng.uniform(*self.stripe_m)), **kw)


# --- the physics ---------------------------------------------------------------------------


@dataclass
class FootState:
    ground: int = 0
    contact: bool = False
    mu: float = 0.6
    slip_m: float = 0.0  # shear displacement since touchdown (Janosi j)
    roll_left_s: float = 0.0
    roll_dir: np.ndarray = field(default_factory=lambda: np.zeros(2))
    sink_m: float = 0.0  # plastic sinkage: how far the foot has pushed into the soil
    buried_m: float = 0.0  # how far the foot's bottom is below the undisturbed surface
    normal_n: float = 0.0
    mu_eff: float = 0.6  # the friction the foot has right now (shear ramp, rolling stone)


class GroundEnv:
    """Wraps a ``pace.sim.go1.Go1Env`` (or a wrapper of one) and gives each foot the ground
    of ``ground_map`` (or a fresh map from ``ranges`` every reset). Everything else is the
    wrapped env's. ``stats()`` returns what the ground did this episode (slip, sinkage, time on
    each ground, rolls).

    Sinkage is *plastic* and driven by the real contact force: at every physics step the foot
    in stance is pushed to Bekker's sinkage for its current normal force ``N``
    (``z <- max(z, z_Bekker(N))``, at most ``yield_mps`` per second, plus a slow creep in mud);
    soil does not spring back, so ``z`` never shrinks during a stance. MuJoCo's contact stays
    stiff: the foot's contact sphere is raised ``z`` inside the leg, so the leg itself ends
    ``z`` below the surface. A heavier load presses harder and sinks deeper by itself."""

    def __init__(self, env, ground_map: GroundMap | None = None, ranges: GroundRanges | None = None,
                 seed: int = 0):  # fmt: skip
        import mujoco

        self.env, self.ranges = env, ranges
        self.base = base = getattr(env, "env", env)  # the Go1Env under any other wrapper
        self.map = ground_map or GroundMap.uniform("firm")
        self.rng = np.random.default_rng(seed + 20_000)
        m = base.model
        self.feet = np.array([m.geom(n).id for n in FOOT_NAMES])
        self.foot_body = m.geom_bodyid[self.feet]
        self.foot_pos0 = m.geom_pos[self.feet].copy()
        self.foot_r = float(m.geom_size[self.feet[0], 0])
        # explicit drag is only stable below ~2 m / dt for the lower leg's mass m: keep the
        # total drag coefficient under half that
        self.c_max = 0.5 * float(m.body_mass[self.foot_body[0]]) / float(m.opt.timestep)
        f = base.floor
        self._floor_mu = float(m.geom_friction[f, 0])
        m.geom_priority[self.feet] = int(m.geom_priority[f]) + 1  # the foot's friction rules
        m.geom_condim[self.feet] = m.geom_condim[f]
        m.geom_solref[self.feet] = m.geom_solref[f]
        m.geom_solimp[self.feet] = m.geom_solimp[f]
        m.geom_friction[self.feet, 1:] = m.geom_friction[f, 1:]
        self._mj = mujoco
        self._qfrc, self._last = np.zeros(m.nv), np.zeros(m.nv)
        self._force6 = np.zeros(6)
        self.fs = [FootState() for _ in range(4)]
        self._tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for g in GROUNDS.values():  # Bekker force-sinkage curve, inverted by interpolation
            if g.soil is not None:
                z = np.linspace(0.0, g.soil.layer_m + 4 * HARDPAN_M, 400)
                self._tables[g.name] = (np.array([bekker_force(v, self.foot_r, g.soil)
                                                  for v in z]), z)  # fmt: skip
        base.substep_hook = self._substep
        self._reset_stats()

    def __getattr__(self, name):
        return getattr(self.env, name)

    def sinkage_for(self, name: str, load_n: float) -> float:
        """Bekker sinkage (m) of one foot of this robot on ground ``name`` under ``load_n``."""
        if name not in self._tables:
            return 0.0
        f, z = self._tables[name]
        return float(np.interp(load_n, f, z))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 20_000)
        if self.ranges is not None:
            self.map = self.ranges.draw(self.rng)
        self.base.data.qfrc_applied[:] -= self._last  # take back last episode's ground forces
        self._last[:] = 0.0
        self.base.model.geom_pos[self.feet] = self.foot_pos0
        out = self.env.reset(seed=seed, options=options)
        m = self.base.model
        self._floor_mu = float(m.geom_friction[self.base.floor, 0])  # may be randomised
        m.geom_pos[self.feet] = self.foot_pos0
        self.foot_load_n = float(m.body_mass.sum()) * G / 4.0  # standing share of the weight
        self.sink_target = {k: self.sinkage_for(k, self.foot_load_n) for k in self.map.kinds
                            if k in self._tables}  # fmt: skip
        self.fs = [FootState() for _ in range(4)]
        self._qfrc[:] = 0.0
        self._last[:] = 0.0
        self._reset_stats()
        self._substep(apply=False)
        return out

    def _reset_stats(self) -> None:
        self.t = 0.0
        self.st = dict(slip_m=np.zeros(4), stance_s=np.zeros(4), sink_m_s=np.zeros(4),
                       sink_max_m=0.0, rolls=0, touchdowns=0,
                       time_on={k: 0.0 for k in GROUNDS}, slip_on={k: 0.0 for k in GROUNDS},
                       stance_on={k: 0.0 for k in GROUNDS})  # fmt: skip

    def _normal_forces(self) -> np.ndarray:
        d, m = self.base.data, self.base.model
        out = np.zeros(4)
        for c in range(d.ncon):
            g1, g2 = d.contact[c].geom
            for i, g in enumerate(self.feet):
                if g in (g1, g2):
                    self._mj.mj_contactForce(m, d, c, self._force6)
                    out[i] += abs(self._force6[0])
        return out

    # per physics step -----------------------------------------------------------------------
    def _substep(self, apply: bool = True) -> None:
        base, m, d = self.base, self.base.model, self.base.data
        dt = m.opt.timestep
        scale2 = float(base.scale) ** 2
        contact = base.contacts()
        normal = self._normal_forces()
        self._qfrc[:] = 0.0
        for i, g in enumerate(self.feet):
            s = self.fs[i]
            p = d.geom_xpos[g]  # the contact sphere's centre
            gi = self.map.at(float(p[0]), float(p[1]))
            gr = GROUNDS[self.map.kinds[gi]]
            vel = base.sensor(f"{FOOT_NAMES[i]}_global_linvel")
            vxy = float(math.hypot(vel[0], vel[1]))
            surface = base.ground_z(float(p[0]), float(p[1]))
            bottom = float(p[2]) - s.sink_m - self.foot_r  # the real foot's lowest point
            s.buried_m = max(0.0, surface - bottom)
            s.normal_n = float(normal[i])
            touchdown = bool(contact[i]) and not s.contact
            if touchdown or gi != s.ground:  # a new stance or a new ground under the foot
                s.mu = (self._floor_mu if gr.name == "firm"
                        else float(self.rng.uniform(*gr.mu)))  # fmt: skip
                if touchdown:
                    s.slip_m = 0.0
                    self.st["touchdowns"] += 1
                    if gr.roll_p and self.rng.random() < gr.roll_p:
                        s.roll_left_s = float(self.rng.uniform(*gr.roll_s))
                        a = self.rng.uniform(0, 2 * np.pi)
                        s.roll_dir = np.array([math.cos(a), math.sin(a)])
                        self.st["rolls"] += 1
            s.ground, s.contact = gi, bool(contact[i])
            # sinkage: plastic, driven by the normal force, rate-limited; out of the hole once
            # the real foot is back above the surface
            if s.contact and gr.soil is not None:
                z_b = self.sinkage_for(gr.name, s.normal_n)
                z = max(s.sink_m, min(z_b, s.sink_m + gr.yield_mps * dt)) + gr.creep_mps * dt
                s.sink_m = min(z, gr.soil.layer_m + HARDPAN_M)
            elif not s.contact and bottom - surface > 0.0:
                s.sink_m = 0.0
            if gr.soil is None and s.contact:  # stepped from soil onto rock: no hole here
                s.sink_m = max(0.0, s.sink_m - 0.5 * dt)
            up = d.xmat[self.foot_body[i]].reshape(3, 3).T @ np.array([0.0, 0.0, s.sink_m])
            m.geom_pos[g] = self.foot_pos0[i] + up
            # friction: Coulomb mu, Janosi shear ramp on soil, ~0 on a rolling stone
            mu = s.mu
            if s.contact:
                s.slip_m += vxy * dt
                if gr.soil is not None:
                    mu = janosi(mu, s.slip_m, gr.soil.shear_k_m)
            if s.roll_left_s > 0:
                mu = ROLL_MU
            m.geom_friction[g, 0] = mu
            s.mu_eff = mu
            # extra forces on the foot
            c = np.zeros(3)  # drag coefficients (x, y, z), N s / m
            if s.buried_m > 0 and gr.drag:
                c += gr.drag * scale2 * s.buried_m / 0.01  # per cm buried
                if gr.suction and vel[2] > 0:
                    c[2] += gr.suction * scale2 * s.buried_m / 0.01
            if gr.water_m:
                wet = min(gr.water_m, max(0.0, surface + gr.water_m - bottom))
                if wet > 0:  # quadratic drag as a speed-dependent linear coefficient
                    area = 2 * self.foot_r * wet
                    c += 0.5 * RHO_WATER * CD_LEG * area * float(np.linalg.norm(vel))
            if gr.grass_m and not s.contact and bottom - surface < gr.grass_m:
                c[:2] += gr.snag * scale2
            f = -np.minimum(c, self.c_max) * vel
            if s.roll_left_s > 0:
                if s.contact:
                    f[:2] += gr.roll_push * self.foot_load_n * s.roll_dir
                s.roll_left_s -= dt
            if apply and np.any(f):
                self._mj.mj_applyFT(m, d, f, np.zeros(3), p, int(self.foot_body[i]), self._qfrc)
            if apply:  # statistics
                self.st["time_on"][gr.name] += dt / 4
                if s.contact:
                    self.st["slip_m"][i] += vxy * dt
                    self.st["slip_on"][gr.name] += vxy * dt
                    self.st["stance_on"][gr.name] += dt
                    self.st["stance_s"][i] += dt
                    self.st["sink_m_s"][i] += s.sink_m * dt
                    self.st["sink_max_m"] = max(self.st["sink_max_m"], s.sink_m)
        if apply:  # swap last step's ground forces for this step's (others may use qfrc_applied)
            d.qfrc_applied[:] += self._qfrc - self._last
            self._last[:] = self._qfrc
            self.t += dt
        if not getattr(base, "ext_override", True):
            base.extrinsics[:] = self.extrinsics()

    def extrinsics(self) -> np.ndarray:
        """The true ground facts under each foot (``pace.sim.go1.EXT_N``): grips
        ``(mu - 0.6) / 0.3`` then sinkages ``z / 5 cm``, feet FR, FL, RR, RL."""
        return np.array([(s.mu_eff - 0.6) / 0.3 for s in self.fs]
                        + [s.sink_m / 0.05 for s in self.fs])  # fmt: skip

    def step(self, action):
        return self.env.step(action)

    def observation(self):
        return self.env.observation()

    def ground_under_feet(self) -> list[str]:
        return [self.map.kinds[s.ground] for s in self.fs]

    def stats(self) -> dict:
        st, stance = self.st, max(float(self.st["stance_s"].sum()), 1e-9)
        return {
            "slip_m": float(st["slip_m"].sum()),
            "slip_per_stance_s": float(st["slip_m"].sum()) / stance,  # mean stance foot speed
            "sink_mean_cm": 100 * float(st["sink_m_s"].sum()) / stance,
            "sink_max_cm": 100 * float(st["sink_max_m"]),
            "rolls": int(st["rolls"]),
            "touchdowns": int(st["touchdowns"]),
            "time_on": {k: v for k, v in st["time_on"].items() if v > 0},
            "slip_speed_on": {
                k: st["slip_on"][k] / st["stance_on"][k]
                for k in st["stance_on"]
                if st["stance_on"][k] > 0
            },  # fmt: skip
        }


# --- a reflex that slows down when the ground lets go --------------------------------------


@dataclass
class SlipGovernor:
    """Slows the walk while the ground lets go. Three signals the robot could measure:

    * **slip**: the speed of the feet in stance (leg kinematics + IMU) relative to the body,
      low-passed over ``tau_s``:  ``s = mean_stance |v_foot| / max(|v_body|, v_min)``;
    * **sinkage** (``sink_gain`` > 0): how far the feet in stance are below the ground the
      lidar saw there (kinematics vs height scan; here read from the simulator, an ideal
      estimate);
    * **balance** (``margin_gain`` > 0): the capture-point margin (``pace.sim.balance``);
    * **estimated ground** (``grip_gain`` / ``est_sink_gain`` > 0): the grip and sinkage the
      ground adaptation module (``pace.train.adapt``) reads from the last second of the
      robot's own sensing, in ``env.extrinsics``; it slows down on slippery or soft ground
      before the feet slide.

    The speed factor is ``1 - gain max(0, s - s_ok) - sink_gain max(0, z - sink_ok)
    - margin_gain max(0, m_ok - m) - grip_gain max(0, grip_ok - mu_est)
    - est_sink_gain max(0, z_est - sink_ok)``, never below ``floor``. It drops at once and
    recovers at most ``1 / release_s`` per second (fast attack, slow release), so the walker
    does not speed up the moment one good step lands."""

    s_ok: float = 0.15
    gain: float = 1.5
    floor: float = 0.4
    tau_s: float = 0.4
    v_min: float = 0.3
    sink_gain: float = 0.0  # per m of sinkage past sink_ok
    sink_ok: float = 0.02
    margin_gain: float = 0.0  # per m of capture-point margin below m_ok
    m_ok: float = 0.05
    release_s: float = 0.0  # 0: recover at once
    grip_gain: float = 0.0  # per unit of estimated friction below grip_ok (mean of the feet)
    grip_ok: float = 0.5
    est_sink_gain: float = 0.0  # per m of estimated sinkage past sink_ok (mean of the feet)
    downhill_deg: float = 90.0  # no slowing for the estimate while the nose points down more
    # than this (walking slower down soft slopes made the walker fall more)
    s: float = 0.0
    factor: float = 1.0

    def update(self, env, dt: float) -> float:
        base = getattr(env, "base", None) or getattr(env, "env", env)
        contact = base.contacts()
        if contact.any():
            v_feet = np.linalg.norm(base.feet_vel_xy()[contact], axis=1).mean()
            v_body = max(float(np.linalg.norm(base.sensor("global_linvel")[:2])), self.v_min)
            raw = float(v_feet / v_body)
            a = dt / (self.tau_s + dt)
            self.s += a * (raw - self.s)
        want = 1.0 - self.gain * max(0.0, self.s - self.s_ok)
        if self.sink_gain and hasattr(env, "fs"):
            sunk = [f.buried_m for f in env.fs if f.contact]
            if sunk:
                want -= self.sink_gain * max(0.0, float(np.mean(sunk)) - self.sink_ok)
        if self.margin_gain:
            from pace.sim.balance import measure

            margin = measure(base).capture_margin_m
            want -= self.margin_gain * max(0.0, self.m_ok - margin)
        downhill = float(base.gravity()[0]) > math.sin(math.radians(self.downhill_deg))
        if (self.grip_gain or self.est_sink_gain) and not downhill:  # EXT_N: grips, sinkages
            ext = base.extrinsics
            mu = 0.6 + 0.3 * float(np.mean(ext[:4]))
            want -= self.grip_gain * max(0.0, self.grip_ok - mu)
            want -= self.est_sink_gain * max(0.0, 0.05 * float(np.mean(ext[4:])) - self.sink_ok)
        want = float(np.clip(want, self.floor, 1.0))
        if self.release_s > 0 and want > self.factor:
            want = min(want, self.factor + dt / self.release_s)
        self.factor = want
        return self.factor

    def reset(self) -> None:
        self.s, self.factor = 0.0, 1.0


class ReflexEnv:
    """Wraps an env and runs a ``SlipGovernor`` on it every control step: the walker's
    command is scaled by the reflex's factor (``Go1Env.speed_scale``), so a walker trained
    inside it learns to work with the reflex (training: the reflex in the loop)."""

    def __init__(self, env, **reflex):
        self.env = env
        self.base = getattr(env, "base", None) or getattr(env, "env", env)
        while hasattr(self.base, "env") and not hasattr(self.base, "speed_scale"):
            self.base = self.base.env
        self.gov = SlipGovernor(**reflex)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *, seed=None, options=None):
        out = self.env.reset(seed=seed, options=options)
        self.gov.reset()
        return out

    def step(self, action):
        self.base.speed_scale = self.gov.update(self.env, float(self.base.dt))
        return self.env.step(action)

    def observation(self):
        return self.env.observation()


def ramp_tile(deg: float, cross_deg: float = 0.0, size_m: float = 24.0, cell_m: float = 0.1):
    """A plane ``deg`` uphill toward +x (east) and ``cross_deg`` tilted toward +y."""
    from pace.sim.heightfield import HeightTile

    n = int(round(size_m / cell_m)) + 1
    c = (np.arange(n) - (n - 1) / 2) * cell_m
    x, y = np.meshgrid(c, c)
    z = math.tan(math.radians(deg)) * x + math.tan(math.radians(cross_deg)) * y
    z = z - z.min()
    return HeightTile("synthetic", f"ramp_{deg:g}_{cross_deg:g}", z, cell_m, slope_deg=deg)


# --- looks (films only; the physics never reads these) --------------------------------------


def _noise(rng, shape, cells: float) -> np.ndarray:
    """Smooth value noise in [-1, 1] with features about ``shape / cells`` pixels wide."""
    from scipy.ndimage import zoom

    n = max(2, int(cells))
    small = rng.uniform(-1, 1, (n, n))
    z = zoom(small, (shape[0] / n, shape[1] / n), order=3)
    return np.clip(z[: shape[0], : shape[1]], -1, 1)


def ground_image(gmap: GroundMap, tile, x0: float, px_per_m: float = 48.0, seed: int = 0):
    """RGB picture (row 0 = south) of ``gmap`` over ``tile`` for a robot that starts at tile x
    ``x0`` (world x = tile x - x0), each ground with its own texture: sand ripples, gravel
    speckle, loose stones, grass streaks, glossy ice with cracks, wet mud, puddle water, snow."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    n = int(tile.size_m * px_per_m)
    c = (np.arange(n) + 0.5) / px_per_m - tile.half_m
    tx, ty = np.meshgrid(c, c)  # row = y (south first), col = x
    wx = tx - x0
    # a gentle warp of where the picture samples the grid (at most ~0.4 cells) rounds off the
    # grid's square steps; look only, the physics reads the grid itself
    warp = 0.4 * gmap.cell_m
    sx = wx + warp * _noise(rng, (n, n), tile.size_m / 0.6)
    sy = ty + warp * _noise(rng, (n, n), tile.size_m / 0.6)
    col = np.floor((sx - gmap.x0) / gmap.cell_m).astype(int)
    row = np.floor((sy - gmap.y0) / gmap.cell_m).astype(int)
    inside = (row >= 0) & (row < gmap.grid.shape[0]) & (col >= 0) & (col < gmap.grid.shape[1])
    idx = np.zeros((n, n), int)
    idx[inside] = gmap.grid[row[inside], col[inside]]
    fine = rng.normal(0, 1, (n, n))
    blot = _noise(rng, (n, n), tile.size_m / 1.5)
    rgb = np.zeros((n, n, 3))
    for i, name in enumerate(gmap.kinds):
        mask = idx == i
        if not mask.any():
            continue
        g = GROUNDS[name]
        base = np.array(g.color)[None, None, :] * np.ones((n, n, 1))
        if name in ("sand",):  # wind ripples
            rip = np.sin(2 * np.pi * (wx * 3.2 + 0.4 * blot))
            tex = base * (1 + 0.06 * rip[..., None] + 0.04 * fine[..., None])
        elif name in ("gravel", "loose_rock"):
            size = 1.2 if name == "gravel" else 5.0
            stones = gaussian_filter(rng.random((n, n)), size)
            stones = (stones - stones.mean()) / (stones.std() + 1e-9)
            tex = base * (1 + 0.18 * np.tanh(stones)[..., None] + 0.05 * fine[..., None])
            if name == "loose_rock":  # rounded stones, lit on top, with shadowed gaps
                lit = np.clip(stones, 0, 2) / 2
                tex = base * (0.75 + 0.45 * lit[..., None] + 0.04 * fine[..., None])
                tex *= 1 - 0.3 * np.clip(-stones - 0.6, 0, 1)[..., None]
        elif name in ("grass", "wet_grass", "moss"):
            streak = gaussian_filter(rng.normal(0, 1, (n, n)), (0.6, 2.5))
            tex = base * (1 + 0.25 * streak[..., None] + 0.08 * blot[..., None])
        elif name == "ice":
            cracks = np.abs(gaussian_filter(rng.normal(0, 1, (n, n)), 6)) < 0.004
            tex = base * (1 + 0.05 * blot[..., None]) * (1 - 0.25 * cracks[..., None])
            tex = tex + 0.08 * np.clip(blot, 0, 1)[..., None]  # glossy patches
        elif name in ("mud", "clay"):
            wet = np.clip(blot * 1.5, 0, 1)
            tex = base * (1 + 0.05 * fine[..., None]) * (1 - 0.25 * wet[..., None])
            tex = tex + 0.10 * (wet > 0.7)[..., None]  # standing-water sheen
        elif name == "puddle":
            ripple = np.sin(2 * np.pi * (np.hypot(wx % 3 - 1.5, ty % 3 - 1.5) * 5))
            tex = base * (1 + 0.04 * ripple[..., None]) + 0.12 * np.clip(blot, 0, 1)[..., None]
        elif name == "snow":
            tex = base * (1 - 0.06 * np.abs(blot)[..., None] + 0.02 * fine[..., None])
        else:  # firm, wet rock
            tex = base * (1 + 0.07 * fine[..., None] + 0.08 * blot[..., None])
        rgb[mask] = tex[mask]
    rgb = gaussian_filter(rgb, (0.8, 0.8, 0))  # soften the edges a little
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
