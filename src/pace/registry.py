"""Name -> factory registries, so new variants plug in without editing the code that uses them.

    from pace.registry import WALKERS

    @WALKERS.register("sac")
    def _sac(env, setting="base"):
        return SacWalker(env, checkpoint=setting)

Then ``pace walk-log --walker sac`` picks it up. Built-ins are registered at the bottom of
this file with lazy imports, so importing the registry never loads MuJoCo.

| Registry | Factory signature | Built-in |
|---|---|---|
| ``ROBOTS``    | ``(load_frac=0.0, **env_kwargs) -> (env, info)`` | ``leaper``, ``leaper_phys`` |
| ``WALKERS``   | ``(env, setting) -> Walker`` (``pace.core.protocols``) | ``cpg``, ``sac`` |
| ``TERRAINS``  | ``(**kwargs) -> TileGrid | None`` (None = the model's flat floor) | ``flat`` |
| ``PLANNERS``  | ``(**kwargs) -> Planner`` | none yet |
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


@TERRAINS.register("flat")
def _flat(**_):
    """Flat ground: the robot model's own floor plane."""
    return None
