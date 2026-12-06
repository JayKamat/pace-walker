"""Live, click-to-run versions of the progress deck's job A videos (simulation only).

``uv run pace demo`` opens a menu; ``uv run pace demo <name>`` plays one demo in a MuJoCo window,
with comparisons side by side on one clock. Every run uses the robot, walker, route, load and
seed of the study behind its slide, and repeats that study's stand-up rules: after a fall or a
20 s stall the robot is stood up 1 m further along the route and the counter goes up. The
double-click launchers are in ``demos/``.

The window is a plain GLFW one instead of MuJoCo's passive viewer because it has to draw several
robots at once and play them faster than real time.
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pace.core.geometry import RouteFollower, wrap_angle, yaw_of
from pace.paths import DATA, INTERIM, RUNS

CARRIER_KG = 85.5  # the studies express the load as a fraction of this body mass
RATED_TODAY_NM, RATED_COOLED_NM = 145.0, 174.0
LIDAR_WALKER = str(RUNS / "20261116_001412_go1_finetune" / "go1_lidar_best.pt")
BLIND_WALKER = str(RUNS / "20261115_221007_go1_finetune" / "go1_best_it2000.pt")
FALL_FOCUSED_WALKER = str(RUNS / "20261115_113954_go1_finetune" / "go1_finetuned.pt")
GO1_WALKER = str(RUNS / "20261114_031506_go1_finetune" / "go1_finetuned.pt")
GO2_KNEE_WALKER = str(RUNS / "20261114_193505_go1_finetune" / "go1_finetuned.pt")
GO1_XL_WALKER = str(RUNS / "20261114_195942_go1_finetune" / "go1_finetuned.pt")
ORIGINAL_WALKER = "pretrained"  # Playground's Go1 policy, the walker every later one grew from
MENAGERIE = DATA / "external" / "mujoco_menagerie"
CANDIDATE_ROUTES = INTERIM / "cost" / "candidates.npz"
PRICED_ROUTES = INTERIM / "cost" / "patch_energy" / "route60_routes.npz"
EVAL_SEED = 800  # first seed of the carrier studies' trips

SPEEDS = (1, 2, 5, 10, 20, 40)
DEFAULT_SPEED = 10
FALL_HOLD_S = 1.0  # wall seconds a fallen robot stays on screen before it is stood up
MAX_RUN_STEPS = 400_000
ROUTE_DRAW_M = 30.0
CAMERA_SIDE_DEG = 35.0
GROUND_DRAW_STEP, MIN_COARSE_ROWS = 4, 400  # see coarse_ground
LOOP_S = 25.0  # lineup: walkers go back to the start after this long


@dataclass(frozen=True)
class Run:
    """One robot on one route."""

    label: str
    kind: str  # "carrier", "go1" or "leaper"
    note: str
    route_file: Path | None = CANDIDATE_ROUTES  # None: the job's named least-cost route
    route_key: str = "xy_least_cost"
    policy: str = LIDAR_WALKER
    payload_kg: float = 0.0
    load_frac: float = 0.0
    rated_nm: float = RATED_COOLED_NM
    height_scan: bool = True
    seed: int = EVAL_SEED
    gait: str = "terrain_gait"  # leaper only: "terrain_gait" or "stock"


@dataclass(frozen=True)
class Bot:
    """One robot in the lineup, on flat ground. ``kind``: "cpg" (ARC-RL's hand-made gait),
    "leaper_phys", "ppo" (a trained walker) or "static" (no walker: shown standing)."""

    label: str
    kind: str
    note: str
    tag: str
    robot: str = ""
    policy: str = ""
    load_frac: float = 0.0
    layout: str = "top"
    rated_nm: float = 0.0
    height_scan: bool = False
    model_xml: Path | None = None
    seed: int = 0


@dataclass(frozen=True)
class Demo:
    name: str
    slides: str
    title: str
    status: str
    runs: tuple[Run | Bot, ...] = field(default_factory=tuple)
    speed: int = DEFAULT_SPEED


HYPOTHETICAL = "SIMULATION ONLY | HYPOTHETICAL ROBOT | PRELIMINARY"
TRAINED, HAND_MADE, NOT_TRAINED = "WALKS: trained", "WALKS: hand-made gait", "STATIC: not trained"
LINEUP = (
    Bot("Leaper, stock", "cpg", "0.22 kg, ARC-RL", HAND_MADE, robot="leaper"),
    Bot("Bastion", "cpg", "ARC-RL, 4 legs", HAND_MADE, robot="bastion"),
    Bot("Queen", "cpg", "ARC-RL, 6 legs", HAND_MADE, robot="queen"),
    Bot("Tick", "cpg", "ARC-RL, 6 legs", HAND_MADE, robot="tick"),
    Bot("Leaper, scaled", "leaper_phys", "15 kg, 40 % load", HAND_MADE, load_frac=0.4),
    Bot(
        "Unitree Go1",
        "ppo",
        "12.7 kg, 40 % load",
        TRAINED,
        robot="go1",
        policy=GO1_WALKER,
        load_frac=0.4,
    ),
    Bot(
        "Go1 + Go2 knees",
        "ppo",
        "12.7 kg, 40 % load",
        TRAINED,
        robot="go1_go2knee",
        policy=GO2_KNEE_WALKER,
        load_frac=0.4,
    ),
    Bot(
        "Go1-XL (hypothetical)",
        "ppo",
        "52 kg, no load",
        TRAINED,
        robot="go1_xl",
        policy=GO1_XL_WALKER,
    ),
    Bot(
        "Carrier, today's motors",
        "ppo",
        "85.5 kg (hypothetical), 60 kg load",
        TRAINED,
        robot="go1_hl",
        policy=FALL_FOCUSED_WALKER,
        load_frac=60.0 / CARRIER_KG,
        layout="panniers",
        rated_nm=RATED_TODAY_NM,
    ),
    Bot(
        "Carrier, cooled + lidar",
        "ppo",
        "85.5 kg (hypothetical), 110 kg load",
        TRAINED,
        robot="go1_hl",
        policy=LIDAR_WALKER,
        load_frac=110.0 / CARRIER_KG,
        layout="panniers",
        rated_nm=RATED_COOLED_NM,
        height_scan=True,
    ),
    Bot(
        "ANYmal C",
        "static",
        "45 kg, training never finished job A",
        NOT_TRAINED,
        model_xml=MENAGERIE / "anybotics_anymal_c" / "scene.xml",
    ),
    Bot(
        "Boston Dynamics Spot",
        "static",
        "Considered, no walker trained",
        NOT_TRAINED,
        model_xml=MENAGERIE / "boston_dynamics_spot" / "scene.xml",
    ),
    Bot(
        "Unitree Go2",
        "static",
        "Considered, no walker trained",
        NOT_TRAINED,
        model_xml=MENAGERIE / "unitree_go2" / "scene.xml",
    ),
)


def carrier_ladder(kg: int) -> Demo:
    """The heavy carrier at one load: the original gait, then the new walker on both motors."""
    note = f"{kg} kg side packs, least-cost route"
    return Demo(
        f"carrier-{kg}kg",
        "Backup",
        f"Carrier at {kg} kg: original gait vs today's motors vs cooled",
        HYPOTHETICAL,
        (
            Run(
                "Original gait, today's motors",
                "carrier",
                note,
                policy=ORIGINAL_WALKER,
                payload_kg=float(kg),
                rated_nm=RATED_TODAY_NM,
                height_scan=False,
            ),
            Run(
                "Lidar walker, today's motors",
                "carrier",
                note,
                payload_kg=float(kg),
                rated_nm=RATED_TODAY_NM,
            ),
            Run("Lidar walker, cooled knees", "carrier", note, payload_kg=float(kg)),
        ),
    )


DEMOS: dict[str, Demo] = {
    d.name: d
    for d in (
        Demo(
            "carrier",
            "Slide 1, 4",
            "Heavy carrier with 110 kg on job A",
            HYPOTHETICAL,
            (
                Run(
                    "Heavy carrier, lidar walker",
                    "carrier",
                    "110 kg side packs, least-cost route, 0.8 m/s",
                    payload_kg=110.0,
                ),
            ),
        ),
        Demo(
            "leaper-vs-go1",
            "Slide 5",
            "Leaper vs Go1 on the same job",
            "SIMULATION ONLY | PRELIMINARY",
            (
                Run(
                    "Leaper, terrain-aware trot",
                    "leaper",
                    "15 kg robot, 40 % load, least-cost route",
                    route_file=None,
                    load_frac=0.4,
                    seed=0,
                ),
                Run(
                    "Go1, PPO fine-tuned",
                    "go1",
                    "12.7 kg robot, 40 % load, least-cost route",
                    route_file=None,
                    policy=GO1_WALKER,
                    load_frac=0.4,
                    height_scan=False,
                    seed=0,
                ),
            ),
        ),
        Demo(
            "motor-heat",
            "Slide 6",
            "Motor heat limit at 90 kg",
            HYPOTHETICAL,
            (
                Run(
                    "Today's motors, 145 N m continuous",
                    "carrier",
                    "90 kg side packs, blind walker",
                    policy=FALL_FOCUSED_WALKER,
                    payload_kg=90.0,
                    rated_nm=RATED_TODAY_NM,
                    height_scan=False,
                    seed=0,
                ),
                Run(
                    "Cooled knees, 174 N m continuous",
                    "carrier",
                    "90 kg side packs, blind walker",
                    policy=FALL_FOCUSED_WALKER,
                    payload_kg=90.0,
                    height_scan=False,
                    seed=0,
                ),
            ),
        ),
        Demo(
            "blind-vs-lidar",
            "Slide 7",
            "Blind vs lidar walker at 110 kg",
            HYPOTHETICAL,
            (
                Run(
                    "Blind walker",
                    "carrier",
                    "110 kg side packs, least-cost route",
                    policy=BLIND_WALKER,
                    payload_kg=110.0,
                    height_scan=False,
                ),
                Run(
                    "Lidar walker",
                    "carrier",
                    "110 kg side packs, least-cost route",
                    payload_kg=110.0,
                ),
            ),
        ),
        Demo(
            "routes",
            "Slide 12",
            "Shortest vs least-cost route at 60 kg",
            HYPOTHETICAL,
            (
                Run(
                    "Shortest route",
                    "carrier",
                    "60 kg side packs, lidar walker",
                    route_file=PRICED_ROUTES,
                    route_key="xy_shortest",
                    payload_kg=60.0,
                ),
                Run(
                    "Least-cost route",
                    "carrier",
                    "60 kg side packs, lidar walker",
                    route_file=PRICED_ROUTES,
                    route_key="xy_least_usd",
                    payload_kg=60.0,
                ),
            ),
        ),
        Demo(
            "lineup",
            "Backup",
            "Every robot we tried",
            "SIMULATION ONLY | PRELIMINARY | flat ground",
            LINEUP,
            speed=1,
        ),
        Demo(
            "leaper-gait",
            "Backup",
            "Leaper: stock trot vs terrain-aware trot",
            "SIMULATION ONLY | PRELIMINARY",
            (
                Run(
                    "Stock trot",
                    "leaper",
                    "15 kg robot, 40 % load, least-cost route",
                    route_file=None,
                    load_frac=0.4,
                    seed=0,
                    gait="stock",
                ),
                Run(
                    "Terrain-aware trot",
                    "leaper",
                    "15 kg robot, 40 % load, least-cost route",
                    route_file=None,
                    load_frac=0.4,
                    seed=0,
                ),
            ),
        ),
        Demo(
            "go1-gait",
            "Backup",
            "Go1: original walker vs fine-tuned walker",
            "SIMULATION ONLY | PRELIMINARY",
            (
                Run(
                    "Original walker",
                    "go1",
                    "40 % load, average of 6 trips: 5.3 falls",
                    route_file=None,
                    policy=ORIGINAL_WALKER,
                    load_frac=0.4,
                    height_scan=False,
                    seed=4,
                ),
                Run(
                    "Fine-tuned walker",
                    "go1",
                    "40 % load, average of 6 trips: 1.0 falls",
                    route_file=None,
                    policy=GO1_WALKER,
                    load_frac=0.4,
                    height_scan=False,
                    seed=4,
                ),
            ),
        ),
        carrier_ladder(75),
        carrier_ladder(90),
    )
}


def missing_files(demo: Demo) -> list[Path]:
    """Local files (gitignored walkers, routes, lidar) this demo needs but cannot find."""
    from pace.play import quincy_window_path

    need = {quincy_window_path()}
    for r in demo.runs:
        if isinstance(r, Bot):
            need.update(Path(f) for f in (r.policy, r.model_xml) if f)
            continue
        if r.route_file is not None:
            need.add(r.route_file)
        if r.kind != "leaper" and r.policy != ORIGINAL_WALKER:
            need.add(Path(r.policy))
    return sorted(p for p in need if not p.exists())


def next_speed(speed: int, step: int) -> int:
    """The playback speed ``step`` places up or down ``SPEEDS``, stopping at both ends."""
    i = SPEEDS.index(speed) if speed in SPEEDS else SPEEDS.index(DEFAULT_SPEED)
    return SPEEDS[int(np.clip(i + step, 0, len(SPEEDS) - 1))]


def _route_xy(run: Run, named_xy) -> np.ndarray:
    if run.route_file is None:
        return np.asarray(named_xy, dtype=float)
    return np.load(run.route_file)[run.route_key].astype(float)


class WalkerPanel:
    """A Go1-family robot and PPO walker on a route: ``pace.play.follow_route_go1`` split into
    single steps. A fall is detected on one step and the robot stood up on the next, so the
    window can show the fallen robot; the physics is the same."""

    def __init__(self, run: Run, **env_extra):
        from pace.play import quincy_job
        from pace.registry import ROBOTS, WALKERS

        self.run = run
        tile, named_xy, _ = quincy_job("A", "least_cost")
        self.xy = _route_xy(run, named_xy)
        if run.kind == "carrier":
            kwargs = {"motor_rated_nm": run.rated_nm, "height_scan": run.height_scan}
            robot, layout, frac = "go1_hl", "panniers", run.payload_kg / CARRIER_KG
        else:
            kwargs, robot, layout, frac = {}, "go1", "top", run.load_frac
        self.env, _ = ROBOTS.get(robot)(
            frac,
            terrain=tile,
            max_steps=10**9,
            payload_layout=layout,
            noise=True,
            **kwargs,
            **env_extra,
        )
        self.walker = WALKERS.get("go1_ppo")(self.env, run.policy)
        self.follower = RouteFollower(self.xy)
        self.model, self.data = self.env.model, self.env.data
        self.dt = float(self.env.dt)
        self.track = self.env.trunk
        self.camera_m = 1.5 * float(self.env.CAMERA_M)
        self.ground_z = self.env.ground_z
        self.restart(run.seed)

    def restart(self, seed: int) -> None:
        self.seed = seed
        self.env.reset(seed=seed)
        self.follower.reset()
        self.k = self.falls = self.stalls = 0
        self.walked_m = 0.0
        self._stall_i, self._stall_t = 0, 0.0
        self._fallen = False

    def _stand_up(self) -> None:
        p = self.follower.restart_point()
        self.env.place(float(p[0]), float(p[1]), self.follower.target_yaw(p))
        self._stall_i, self._stall_t = self.follower.i, 0.0

    def step(self) -> None:
        from pace.play import STALL_S
        from pace.sim.go1 import FALL_UPRIGHT, route_command

        if self._fallen:
            self._fallen = False
            self._stand_up()
        if self.done:
            return
        command = route_command(self.env, self.follower)
        if self.follower.done:
            return
        if self.follower.i != self._stall_i:
            self._stall_i, self._stall_t = self.follower.i, 0.0
        self._stall_t += self.dt
        if self._stall_t >= STALL_S:
            self.stalls += 1
            self._stand_up()
            command = route_command(self.env, self.follower)
        self.env.set_command(command)
        before = self.data.qpos[:2].copy()
        self.env.step(self.walker.act())
        self.k += 1
        self.walked_m += float(np.linalg.norm(self.data.qpos[:2] - before))
        if self.env.upright() < FALL_UPRIGHT:
            self.falls += 1
            self._fallen = True

    @property
    def done(self) -> bool:
        return self.follower.done

    @property
    def route_at_m(self) -> float:
        return float(self.follower.s[self.follower.i])

    @property
    def route_m(self) -> float:
        return self.follower.length_m

    def extra(self) -> str:
        if self.run.kind != "carrier":
            return ""
        hottest = float(np.sqrt(self.env.heat.max()))
        return f"hottest joint {hottest:.0f} / {self.run.rated_nm:.0f} N m"

    def close(self) -> None:
        self.env.close()


class LeaperPanel:
    """The scaled Leaper with the terrain-aware trot, on ``PlaySession``."""

    def __init__(self, run: Run):
        from pace.play import PlaySession, quincy_job

        self.run = run
        tile, named_xy, _ = quincy_job("A", "least_cost")
        self.xy = _route_xy(run, named_xy)
        self.session = PlaySession(
            "medium",
            run.load_frac,
            run.seed,
            robot="leaper_phys",
            terrain=tile,
            route=self.xy,
            terrain_gait=run.gait == "terrain_gait",
        )
        self.model, self.data = self.session.model, self.session.data
        self.dt = self.session.dt
        self.track = self.session.torso
        self.camera_m = 3.4
        self.ground_z = self.session.u.ground_z
        self.k, self.seed = 0, run.seed

    def restart(self, seed: int) -> None:
        from pace.play import TerrainGait, steerable_controller_class

        s = self.session
        s.ctrl = steerable_controller_class()(s.env, preset="medium")
        s.gait = TerrainGait(s.u.ground_z) if self.run.gait == "terrain_gait" else None
        s.seed = seed
        s.falls = s.stalls = 0
        s.reset()
        self.k, self.seed = 0, seed

    def step(self) -> None:
        if not self.done:
            self.session.step()
            self.k += 1

    @property
    def done(self) -> bool:
        return self.session.route.done

    @property
    def falls(self) -> int:
        return self.session.falls

    @property
    def stalls(self) -> int:
        return self.session.stalls

    @property
    def route_at_m(self) -> float:
        r = self.session.route
        return float(r.s[r.i])

    @property
    def route_m(self) -> float:
        return self.session.route.length_m

    def extra(self) -> str:
        gait = self.session.gait
        return (
            f"trot setting: {gait.band.replace('_', ' ')}" if gait is not None else "one fixed trot"
        )

    def close(self) -> None:
        self.session.close()


class BotPanel:
    """One lineup robot on flat ground: it walks and returns to the start every ``LOOP_S``, or
    stands still if we never had a walker for it."""

    xy = None
    done = False
    route_at_m = route_m = 0.0
    stalls = 0

    def __init__(self, bot: Bot):
        self.run = bot
        self.static = bot.kind == "static"
        self.camera_m = 2.6
        self.dt = 0.02
        self.env = self.ctrl = self.session = self.walker = None
        getattr(self, f"_build_{bot.kind}")(bot)
        self.restart(bot.seed)

    def _build_static(self, bot: Bot) -> None:
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(bot.model_xml))
        self.data = mujoco.MjData(self.model)
        self.track = int(np.argmax(self.model.body_mass))

    def _build_cpg(self, bot: Bot) -> None:
        import gymnasium as gym

        from pace.sim.arcrl import cpg_controller_class, register_envs

        register_envs()
        self.env = gym.make(f"{bot.robot.capitalize()}-v1", max_episode_steps=10**9)
        cls = cpg_controller_class(bot.robot)
        args = {"preset": "medium"} if bot.robot == "leaper" else {"robot": bot.robot}
        self.ctrl = cls(self.env, **args)
        u = self.env.unwrapped
        self.model, self.data, self.dt, self.track = u.model, u.data, float(u.dt), 1

    def _build_leaper_phys(self, bot: Bot) -> None:
        from pace.play import PlaySession

        self.session = PlaySession("medium", bot.load_frac, bot.seed, robot="leaper_phys")
        s = self.session
        self.model, self.data, self.dt, self.track = s.model, s.data, s.dt, s.torso
        self.camera_m = 3.4

    def _build_ppo(self, bot: Bot) -> None:
        from pace.registry import ROBOTS, WALKERS

        kwargs = {"motor_rated_nm": bot.rated_nm} if bot.rated_nm else {}
        kwargs |= {"height_scan": True} if bot.height_scan else {}
        self.env, _ = ROBOTS.get(bot.robot)(
            bot.load_frac, max_steps=10**9, payload_layout=bot.layout, noise=True, **kwargs
        )
        self.walker = WALKERS.get("go1_ppo")(self.env, bot.policy)
        self.model, self.data = self.env.model, self.env.data
        self.dt, self.track = float(self.env.dt), self.env.trunk
        self.camera_m = 1.5 * float(self.env.CAMERA_M)

    def _back_to_start(self) -> None:
        import mujoco

        self._since, self._fallen = 0.0, False
        if self.static:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            mujoco.mj_forward(self.model, self.data)
        elif self.session is not None:
            self.session.reset()
        else:
            self.env.reset(seed=self.seed)
            if self.ctrl is not None:
                self.ctrl.reset()

    def restart(self, seed: int) -> None:
        self.seed, self.k, self._falls = seed, 0, 0
        if self.session is not None:
            self.session.seed, self.session.falls = seed, 0
        self._back_to_start()

    @property
    def falls(self) -> int:
        return self.session.falls if self.session is not None else self._falls

    def step(self) -> None:
        from pace.sim.go1 import FALL_UPRIGHT

        self.k += 1
        if self.static:
            return
        self._since += self.dt
        if self._fallen or self._since >= LOOP_S:
            self._back_to_start()
        if self.session is not None:
            self.session.step()
        elif self.walker is not None:
            self.env.step(self.walker.act())
            if self.env.upright() < FALL_UPRIGHT:
                self._falls += 1
                self._fallen = True
        else:
            _, _, terminated, truncated, _ = self.env.step(self.ctrl.act())
            self.ctrl.step_phase()
            if terminated or truncated:
                self._falls += int(terminated)
                self._fallen = True

    def extra(self) -> str:
        return ""

    def close(self) -> None:
        for closer in (self.session, self.env):
            if closer is not None:
                closer.close()


def make_panel(run: Run | Bot, cinematic: bool = False):
    """``cinematic``: Go1-family route runs get the presentation look (``pace.sim.look``)."""
    if isinstance(run, Bot):
        return BotPanel(run)
    if run.kind == "leaper":
        return LeaperPanel(run)
    return WalkerPanel(run, cinematic=True) if cinematic else WalkerPanel(run)


def status_line(p) -> str:
    """The live counters shown under a panel's title."""
    if isinstance(p, BotPanel):
        return p.run.tag if p.static else f"{p.run.tag}   falls {p.falls}"
    arrived = "   ARRIVED" if p.done else ""
    return (
        f"{p.k * p.dt / 60:.1f} min   {p.route_at_m:.0f} / {p.route_m:.0f} m   "
        f"falls {p.falls}   stalls {p.stalls}{arrived}"
    )


def run_headless(demo: Demo, seed_offset: int = 0, echo=print) -> list[dict]:
    """Walk every run of a demo to its goal with no window and report what happened."""
    rows = []
    for run in demo.runs:
        p = make_panel(run)
        try:
            p.restart(run.seed + seed_offset)
            limit = int(LOOP_S / p.dt) if isinstance(run, Bot) else MAX_RUN_STEPS
            while not p.done and p.k < limit:
                p.step()
            row = {
                "demo": demo.name,
                "run": run.label,
                "seed": p.seed,
                "reached": bool(p.done),
                "time_min": round(p.k * p.dt / 60, 2),
                "falls": int(p.falls),
                "stalls": int(p.stalls),
                "route_m": round(p.route_m, 1),
            }
        finally:
            p.close()
        rows.append(row)
        echo(
            f"{demo.name} | {run.label} | seed {row['seed']} | {row['time_min']} min | "
            f"falls {row['falls']} | stalls {row['stalls']} | reached {row['reached']}"
        )
    return rows


@contextmanager
def coarse_ground(model, step: int = GROUND_DRAW_STEP):
    """While a render context is built, show it every ``step``-th ground height. The job corridor
    is 25 cm cells interpolated from 1 m lidar, so every 4th height keeps all the real detail and
    draws 16 times fewer triangles. The physics keeps the full grid: it is restored on exit."""
    saved = []
    for i in range(model.nhfield):
        nrow, ncol = int(model.hfield_nrow[i]), int(model.hfield_ncol[i])
        if nrow < MIN_COARSE_ROWS or (nrow - 1) % step or (ncol - 1) % step:
            continue
        adr = int(model.hfield_adr[i])
        full = model.hfield_data[adr : adr + nrow * ncol].copy()
        thin = full.reshape(nrow, ncol)[::step, ::step]
        saved.append((i, nrow, ncol, adr, full))
        model.hfield_data[adr : adr + thin.size] = thin.ravel()
        model.hfield_nrow[i], model.hfield_ncol[i] = thin.shape
    try:
        yield
    finally:
        for i, nrow, ncol, adr, full in saved:
            model.hfield_nrow[i], model.hfield_ncol[i] = nrow, ncol
            model.hfield_data[adr : adr + full.size] = full


def _route_points(p) -> np.ndarray:
    """The panel's route every 0.5 m, 5 cm above the ground, for drawing."""
    seg = [
        np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.5)), endpoint=False)
        for a, b in zip(p.xy[:-1], p.xy[1:], strict=True)
    ]
    xy = np.concatenate([*seg, p.xy[-1:]])
    return np.column_stack([xy, [p.ground_z(x, y) + 0.05 for x, y in xy]])


def play_window(
    demo: Demo,
    seed_offset: int = 0,
    speed: int = DEFAULT_SPEED,
    snapshot: str = "",
    snapshot_at_s: float = 30.0,
    cinematic: bool = False,
) -> None:
    """Open the window and play the demo until it is closed. ``snapshot`` saves one frame to
    that PNG once ``snapshot_at_s`` simulated seconds have played, then closes the window.
    ``cinematic``: sky, sun and shadows, with the balance markers on (key B toggles them)."""
    import glfw
    import mujoco

    from pace.play import draw_route
    from pace.sim.balance import measure
    from pace.sim.look import BalanceOverlay, LidarNetwork, SensorOverlay

    if not glfw.init():
        raise RuntimeError("could not open a window (GLFW failed to start)")
    panels = [make_panel(r, cinematic) for r in demo.runs]
    for p, r in zip(panels, demo.runs, strict=True):
        if seed_offset:
            p.restart(r.seed + seed_offset)
    window = glfw.create_window(1600, 900, f"PACE demo: {demo.title}", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("could not open a window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    glfw.maximize_window(window)
    glfw.focus_window(window)

    n = len(panels)
    cols = n if n <= 3 else 5
    rows = math.ceil(n / cols)
    font = mujoco.mjtFontScale.mjFONTSCALE_250 if n <= 3 else mujoco.mjtFontScale.mjFONTSCALE_150
    title_px = 64 if n <= 3 else 40
    views = []
    for p in panels:
        p.model.vis.map.znear = 0.002
        styled = bool(getattr(getattr(p, "env", None), "cinematic", False))
        if not styled:
            p.model.vis.headlight.ambient[:] = 0.7
            p.model.vis.headlight.diffuse[:] = 0.7
            p.model.vis.quality.shadowsize = 0  # the lidar ground is drawn once, not twice
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.elevation = -18.0
        with coarse_ground(p.model):
            ctx = mujoco.MjrContext(p.model, font)
        views.append(
            {
                "cam": cam,
                "opt": mujoco.MjvOption(),
                "scene": mujoco.MjvScene(p.model, maxgeom=12000 if styled else 4000),
                "ctx": ctx,
                "route": None if p.xy is None else _route_points(p),
                "yaw": yaw_of(p.data.qpos[3:7]),
                "hold": 0.0,
                "falls": 0,
                "overlay": BalanceOverlay(float(p.env.scale)) if styled else None,
                "sensors": SensorOverlay(float(p.env.scale)) if styled else None,
                "cloud": LidarNetwork(float(p.env.scale)) if styled else None,
            }
        )
        if not styled:
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                views[-1]["scene"].flags[flag] = 0

    ui = {"paused": False, "speed": speed, "wide": False, "zoom": 1.0, "az": 0.0, "el": 0.0}
    ui |= {"clock": 0.0, "restart": None, "drag": None, "windowed": None, "balance": cinematic}
    ui["sensors"] = cinematic

    def on_key(_w, key, _sc, action, _mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE:
            ui["paused"] = not ui["paused"]
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
            ui["speed"] = next_speed(ui["speed"], 1 if key == glfw.KEY_UP else -1)
        elif key == glfw.KEY_R:
            ui["restart"] = 0
        elif key == glfw.KEY_N:
            ui["restart"] = 1
        elif key == glfw.KEY_C:
            ui["wide"] = not ui["wide"]
        elif key == glfw.KEY_B:
            ui["balance"] = not ui["balance"]
        elif key == glfw.KEY_L:
            ui["sensors"] = not ui["sensors"]
        elif key == glfw.KEY_F:
            if ui["windowed"] is None:
                ui["windowed"] = (*glfw.get_window_pos(window), *glfw.get_window_size(window))
                mon = glfw.get_primary_monitor()
                mode = glfw.get_video_mode(mon)
                glfw.set_window_monitor(
                    window, mon, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate
                )
            else:
                x, y, w, h = ui["windowed"]
                ui["windowed"] = None
                glfw.set_window_monitor(window, None, x, y, w, h, 0)

    def on_button(_w, button, action, _mods):
        pressed = button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS
        ui["drag"] = glfw.get_cursor_pos(window) if pressed else None

    def on_move(_w, x, y):
        if ui["drag"] is not None:
            ui["az"] -= 0.3 * (x - ui["drag"][0])
            ui["el"] = float(np.clip(ui["el"] - 0.2 * (y - ui["drag"][1]), -60.0, 15.0))
            ui["drag"] = (x, y)

    def on_scroll(_w, _dx, dy):
        ui["zoom"] = float(np.clip(ui["zoom"] * 0.93**dy, 0.3, 12.0))

    glfw.set_key_callback(window, on_key)
    glfw.set_mouse_button_callback(window, on_button)
    glfw.set_cursor_pos_callback(window, on_move)
    glfw.set_scroll_callback(window, on_scroll)

    keys = (
        "Space pause | Up/Down speed | R replay | N new seed | C camera | B balance | L lidar | "
        "F fullscreen | Esc quit"
    )
    last = time.perf_counter()
    try:
        while not glfw.window_should_close(window):
            now = time.perf_counter()
            wall, last = min(now - last, 0.1), now
            if ui["restart"] is not None:
                for p, v in zip(panels, views, strict=True):
                    p.restart(p.seed + ui["restart"])
                    v["hold"], v["falls"] = 0.0, 0
                ui["clock"], ui["restart"] = 0.0, None
            if not ui["paused"]:
                ui["clock"] += wall * ui["speed"]
                budget = 0.03 / len(panels)
                for p, v in zip(panels, views, strict=True):
                    t0 = time.perf_counter()
                    while (
                        not p.done
                        and now >= v["hold"]
                        and p.k * p.dt < ui["clock"]
                        and time.perf_counter() - t0 < budget
                    ):
                        p.step()
                        if p.falls > v["falls"]:
                            v["falls"], v["hold"] = p.falls, now + FALL_HOLD_S
                moving = [
                    p.k * p.dt
                    for p, v in zip(panels, views, strict=True)
                    if not p.done and now >= v["hold"]
                ]
                if moving:  # never run further ahead of the slowest robot than a moment
                    ui["clock"] = min(ui["clock"], min(moving) + ui["speed"] * 0.25)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            full = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjr_rectangle(full, 0.07, 0.08, 0.1, 1.0)
            footer = 56
            gap = 6
            w = (fb_w - gap * (cols - 1)) // cols
            h = max(1, (fb_h - footer - gap * (rows - 1)) // rows)
            for i, (p, v) in enumerate(zip(panels, views, strict=True)):
                row, col = divmod(i, cols)
                bottom = footer + (rows - 1 - row) * (h + gap)
                rect = mujoco.MjrRect(col * (w + gap), bottom, w, h)
                cam = v["cam"]
                if getattr(p, "static", False):
                    v["yaw"] += 0.006  # a robot that cannot walk turns slowly on the spot
                else:
                    v["yaw"] += 0.08 * wrap_angle(yaw_of(p.data.qpos[3:7]) - v["yaw"])
                cam.lookat[:] = p.data.xpos[p.track]
                wide = 6.0 if ui["wide"] else 1.0
                cam.distance = p.camera_m * ui["zoom"] * wide
                cam.azimuth = math.degrees(v["yaw"]) + CAMERA_SIDE_DEG + ui["az"]
                cam.elevation = (-42.0 if ui["wide"] else -18.0) + ui["el"]
                show = bool(ui["balance"] and v["overlay"] is not None)
                v["opt"].flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(show)
                mujoco.mjv_updateScene(
                    p.model,
                    p.data,
                    v["opt"],
                    None,
                    cam,
                    mujoco.mjtCatBit.mjCAT_ALL,
                    v["scene"],
                )
                if v["route"] is not None:
                    off_m = np.linalg.norm(v["route"][:, :2] - p.data.qpos[:2], axis=1)
                    near = v["route"][off_m < ROUTE_DRAW_M * wide]
                    if len(near) > 1:
                        draw_route(v["scene"], near, width=0.025 * max(1.0, wide / 2))
                if show:
                    v["overlay"].draw(v["scene"], measure(p.env), p.ground_z)
                if ui["sensors"] and v["sensors"] is not None:
                    v["sensors"].draw(v["scene"], p.env)
                    v["cloud"].draw(v["scene"], p.env)
                mujoco.mjr_render(rect, v["scene"], v["ctx"])
                lines = [status_line(p), p.run.note]
                if p.extra():
                    lines.append(p.extra())
                if now < v["hold"]:
                    lines.insert(0, "FELL - standing up 1 m further on")
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_BIG,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    rect,
                    p.run.label,
                    "",
                    v["ctx"],
                )
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    mujoco.MjrRect(rect.left, rect.bottom, rect.width, rect.height - title_px),
                    "\n".join(lines),
                    "",
                    v["ctx"],
                )
            state = "PAUSED" if ui["paused"] else f"{ui['speed']}x"
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                full,
                f"{demo.status} | {state} | seed {panels[0].seed}",
                "",
                views[0]["ctx"],
            )
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                full,
                keys if fb_w > 2600 else "Space | Up/Down | R | N | C | B | L | F | Esc",
                "",
                views[0]["ctx"],
            )
            if snapshot and ui["clock"] >= snapshot_at_s:
                rgb = np.zeros((fb_h, fb_w, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(rgb, None, full, views[0]["ctx"])
                from PIL import Image

                Image.fromarray(rgb[::-1]).save(snapshot)
                glfw.set_window_should_close(window, True)
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        for v in views:
            v["ctx"].free()
        glfw.destroy_window(window)
        glfw.terminate()
        for p in panels:
            p.close()


def play_demo(name: str, seed_offset: int = 0, speed: int = 0, **kwargs) -> None:
    """Check the demo's files, then play it in a window (``speed`` 0: the demo's own speed)."""
    import torch

    demo = DEMOS[name]
    gone = missing_files(demo)
    if gone:
        raise FileNotFoundError("Missing files:\n  " + "\n  ".join(str(p) for p in gone))
    torch.set_num_threads(1)
    print(f"Loading: {demo.title} ({demo.slides}). Simulation only.", flush=True)
    play_window(demo, seed_offset, speed or demo.speed, **kwargs)


def menu(python: str | None = None, input_fn=input, run=subprocess.run) -> None:
    """Terminal menu: each demo plays in its own process, then the menu comes back."""
    names = list(DEMOS)
    while True:
        print("\nPACE live demos (simulation only)")
        for i, n in enumerate(names, 1):
            print(f"  {i:2d}. {DEMOS[n].slides}: {DEMOS[n].title}")
        choice = input_fn("Pick a number, or q to quit: ").strip().lower()
        if choice in ("q", "quit", ""):
            return
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            run([python or sys.executable, "-m", "pace", "demo", names[int(choice) - 1]])
        else:
            print(f"Please enter 1 to {len(names)}, or q.")
