"""Name -> factory registries, so new variants plug in without editing the code that uses them.

    from pace.registry import WALKERS

    @WALKERS.register("sac")
    def _sac(env, setting="base"):
        return SacWalker(env, checkpoint=setting)

Then ``pace walk-log --walker sac`` picks it up. Built-ins are registered at the bottom of
this file with lazy imports, so importing the registry never loads MuJoCo.

- ``ROBOTS``: ``(load_frac=0.0, **env_kwargs) -> (env, info)``; built-in ``leaper``,
  ``leaper_phys``, ``go1``, ``go1_rand``, ``go1_go2knee``, ``go1_xl``, ``go1_hl``, ``go1_hl_cool``,
  ``anymal_c``.
- ``WALKERS``: ``(env, setting) -> Walker`` (``pace.core.protocols``); built-in ``cpg``,
  ``sac``, ``go1_ppo``.
- ``TERRAINS``: ``(**kwargs) -> TileGrid | None`` (None = the model's flat floor); ``flat``.
- ``PLANNERS``: ``(**kwargs) -> Planner``; none yet.
"""

from __future__ import annotations

from collections.abc import Callable


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._factories: dict[str, Callable] = {}

    def register(self, name: str, *, replace: bool = False):
        """Decorator: ``@REG.register("name")``. Re-registering a name needs ``replace=True``."""

        def deco(factory: Callable) -> Callable:
            if name in self._factories and not replace:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._factories[name] = factory
            return factory

        return deco

    def unregister(self, name: str) -> None:
        self._factories.pop(name, None)

    def get(self, name: str) -> Callable:
        try:
            return self._factories[name]
        except KeyError:
            raise KeyError(
                f"unknown {self.kind} {name!r}; registered: {', '.join(self.names()) or 'none'}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: str) -> bool:
        return name in self._factories


ROBOTS = Registry("robot")
WALKERS = Registry("walker")
TERRAINS = Registry("terrain")
PLANNERS = Registry("planner")


# --- built-ins (lazy imports: nothing heavy loads until a factory is called) ------------------
@ROBOTS.register("leaper")
def _leaper(load_frac: float = 0.0, **env_kwargs):
    """ARC-RL's stock Leaper with ``load_frac`` extra torso mass."""
    from pace.sim.leaper import make_env

    return make_env(load_frac, **env_kwargs)


@ROBOTS.register("leaper_phys")
def _leaper_phys(load_frac: float = 0.0, **env_kwargs):
    """Physically scaled Leaper (15 kg, 80 N·m motors); the load is a box on the torso."""
    from pace.sim.leaper import make_env
    from pace.sim.model import PhysScale

    return make_env(load_frac, scale=PhysScale(), **env_kwargs)


@ROBOTS.register("go1")
def _go1(load_frac: float = 0.0, **env_kwargs):
    """Unitree Go1 (MuJoCo Menagerie model, Playground task); the load is a box on its back."""
    from pace.sim.go1 import Go1Env
    from pace.sim.leaper import LeaperInfo
    from pace.sim.model import runway_m

    env_kwargs.setdefault("noise", False)  # walks and evaluation: clean sensors, facing +x
    env_kwargs.setdefault("random_yaw", False)
    env_kwargs.setdefault("command", (0.8, 0.0, 0.0))  # walk forward (routes steer it)
    env_kwargs.setdefault("rest_start", True)  # no random push at the start of a walk
    env = Go1Env(load_frac, **env_kwargs)
    m = env.model
    info = LeaperInfo(
        total_mass_kg=env.robot_kg, torso_mass_kg=float(m.body_mass[env.trunk]),
        payload_kg=load_frac * env.robot_kg, physics_dt=float(m.opt.timestep),
        control_dt=env.dt, obs_dim=48, act_dim=12,
        motor_nm=float(m.actuator_forcerange[:, 1].max()),
        runway_m=runway_m(env.terrain) if env.terrain is not None else float("inf"),
    )  # fmt: skip
    return env, info


@ROBOTS.register("go1_rand")
def _go1_rand(load_frac: float = 0.0, **env_kwargs):
    """The Go1 with Playground's physics randomisation drawn per walk (ground friction 0.4-1.0,
    link masses +-10 %, +-1 kg on the body, centre of mass, joint offsets), so seeds differ:
    for walk-table data where falls should be a chance, not a certainty."""
    env_kwargs.setdefault("randomize", True)
    return _go1(load_frac, **env_kwargs)


GO2_KNEE_NM = 45.43  # Unitree Go2 knee motor limit, MuJoCo Menagerie unitree_go2/go2.xml


@ROBOTS.register("go1_go2knee")
def _go1_go2knee(load_frac: float = 0.0, **env_kwargs):
    """The Go1 with the Go2's stronger knee motors (45.43 vs 35.55 N·m), same body: a realistic
    one-part upgrade for heavier loads."""
    env_kwargs.setdefault("knee_nm", GO2_KNEE_NM)
    return _go1(load_frac, **env_kwargs)


GO1_XL_SCALE = 1.6  # length scale of the hypothetical Go1-XL (about 52 kg)


@ROBOTS.register("go1_xl")
def _go1_xl(load_frac: float = 0.0, **env_kwargs):
    """HYPOTHETICAL: the Go1 scaled 1.6x in length (about 52 kg, joint torques x 6.6), the size
    class of the Unitree B2. For heavy-load what-ifs; not a real robot's specs."""
    env_kwargs.setdefault("scale", GO1_XL_SCALE)
    return _go1(load_frac, **env_kwargs)


# Heavy-lift Go1 (HYPOTHETICAL): scaled until its knee needs the strongest electric joint
# actuator found, MyActuator RMD-X15-450 (450 N·m peak, 145 N·m rated, 3.5 kg; reseller
# listings), with a motor heat model holding each joint to the rated torque when hot.
X15_PEAK_NM, X15_RATED_NM = 450.0, 145.0
GO1_KNEE_NM = 35.55
GO1_HL_SCALE = (X15_PEAK_NM / GO1_KNEE_NM) ** 0.25  # about 1.886 (about 86 kg)


@ROBOTS.register("go1_hl")
def _go1_hl(load_frac: float = 0.0, **env_kwargs):
    """HYPOTHETICAL heavy-lift Go1: 1.89x, about 86 kg, RMD-X15-450-class motors on every joint
    (450 N·m peak, 145 N·m continuous via a heat model)."""
    env_kwargs.setdefault("scale", GO1_HL_SCALE)
    env_kwargs.setdefault("motor_peak_nm", X15_PEAK_NM)
    env_kwargs.setdefault("motor_rated_nm", X15_RATED_NM)
    return _go1(load_frac, **env_kwargs)


HL_COOL_RATED_NM = 174.0  # what-if: X15-class joints holding 20 % more torque continuously


@ROBOTS.register("go1_hl_cool")
def _go1_hl_cool(load_frac: float = 0.0, **env_kwargs):
    """HYPOTHETICAL heavy-lift Go1 for 75 kg loads: ``go1_hl`` with joints that hold 174 N·m
    continuously instead of 145 N·m (+20 %, for example better cooling; 450 N·m peak)."""
    env_kwargs.setdefault("motor_rated_nm", HL_COOL_RATED_NM)
    return _go1_hl(load_frac, **env_kwargs)


@ROBOTS.register("anymal_c")
def _anymal_c(load_frac: float = 0.0, **env_kwargs):
    """ANYbotics ANYmal C (MuJoCo Menagerie, 45 kg); the load is a box on its back."""
    from pace.sim.anymal import AnymalEnv
    from pace.sim.leaper import LeaperInfo
    from pace.sim.model import runway_m

    env_kwargs.setdefault("noise", False)
    env_kwargs.setdefault("random_yaw", False)
    env = AnymalEnv(load_frac, **env_kwargs)
    m = env.model
    info = LeaperInfo(
        total_mass_kg=env.robot_kg, torso_mass_kg=float(m.body_mass[env.trunk]),
        payload_kg=load_frac * env.robot_kg, physics_dt=float(m.opt.timestep),
        control_dt=env.dt, obs_dim=48, act_dim=12,
        motor_nm=float(m.actuator_forcerange[:, 1].max()),
        runway_m=runway_m(env.terrain) if env.terrain is not None else float("inf"),
    )  # fmt: skip
    return env, info


@WALKERS.register("cpg")
def _cpg(env, setting: str = "medium"):
    """ARC-RL's hand-made CPG trot; ``setting`` is the preset (slow, medium, fast)."""
    from pace.sim.walkers import CPGWalker

    return CPGWalker(env, preset=setting)


@WALKERS.register("sac")
def _sac(env, setting: str):
    """A trained SAC policy; ``setting`` is the path of a ``pace.train.sac`` checkpoint."""
    from pace.train.sac import SacWalker

    return SacWalker(env, setting)


@WALKERS.register("go1_ppo")
def _go1_ppo(env, setting: str = "pretrained"):
    """Go1 policy: ``pretrained`` (Playground's PPO policy) or a fine-tuned ``.pt`` file."""
    from pace.train.go1_policy import Go1Walker

    return Go1Walker(env, setting)


@TERRAINS.register("flat")
def _flat(**_):
    """Flat ground: the robot model's own floor plane."""
    return None
