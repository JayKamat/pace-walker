"""Walkers: objects that produce motor commands for a robot env (``pace.core.protocols.Walker``).

Register new ones in ``pace.registry.WALKERS`` (e.g. a SAC policy in ``pace.train``).
"""

from __future__ import annotations

from pace.sim.arcrl import cpg_controller_class

STOCK_GEAR = 150.0
KP, KD = 0.8, 0.15  # ARC-RL's controller defaults


class CPGWalker:
    """ARC-RL's hand-made CPG trot, unchanged, behind the ``Walker`` interface."""

    name = "cpg"

    def __init__(self, env, preset: str = "medium", controller_cls=None):
        cls = controller_cls or cpg_controller_class("leaper")
        self.preset = preset
        # ARC-RL's gains are per unit of motor command. Keep them the same in N·m when the
        # motors are weaker than stock (150 N·m), so only the torque limit changes.
        k = STOCK_GEAR / float(env.unwrapped.model.actuator_gear[0, 0])
        self.ctrl = cls(env, preset=preset, kp=KP * k, kd=KD * k)

    def reset(self) -> None:
        self.ctrl.reset()

    def act(self):
        return self.ctrl.act()

    def advance(self) -> None:
        self.ctrl.step_phase()

    def settings(self) -> dict:
        return {"preset": self.preset}
