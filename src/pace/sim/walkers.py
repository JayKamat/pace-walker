"""Walkers: objects that produce motor commands for a robot env (``pace.core.protocols.Walker``).

Register new ones in ``pace.registry.WALKERS`` (e.g. a SAC policy in ``pace.train``).
"""

from __future__ import annotations

from pace.sim.arcrl import cpg_controller_class


class CPGWalker:
    """ARC-RL's hand-made CPG trot, unchanged, behind the ``Walker`` interface."""

    name = "cpg"

    def __init__(self, env, preset: str = "medium", controller_cls=None):
        cls = controller_cls or cpg_controller_class("leaper")
        self.preset = preset
        self.ctrl = cls(env, preset=preset)

    def reset(self) -> None:
        self.ctrl.reset()

    def act(self):
        return self.ctrl.act()

    def advance(self) -> None:
        self.ctrl.step_phase()

    def settings(self) -> dict:
        return {"preset": self.preset}
