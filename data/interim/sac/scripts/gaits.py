"""Prototype (not in the package yet): three base gait structures with SAC learning on top.

The gait generator sets the leg rhythm (which legs swing together); the policy adds a
correction to its motor command: action = clip(generator + SCALE * policy, -1, 1).
"""
import numpy as np

from pace.sim.arcrl import cpg_controller_class
from pace.sim.walkers import KD, KP, STOCK_GEAR
from pace.train.env import LoadEnv

PI = np.pi
LEGS = ("fl", "fr", "rl", "rr")
# phase offset per leg (fl, fr, rl, rr), stance share of the cycle, cycles per second
GAITS = {
    "trot": dict(offsets=(0.0, PI, PI, 0.0), duty=0.60, freq=1.2),  # diagonal pairs together
    "walk": dict(offsets=(0.0, PI, 0.5 * PI, 1.5 * PI), duty=0.65, freq=1.2),  # one leg at a time
    "pace": dict(offsets=(0.0, PI, 0.0, PI), duty=0.60, freq=1.2),  # same-side pairs together
}
SCALE = 0.5


def controller(env, gait):
    base = cpg_controller_class("leaper")
    g = GAITS[gait]

    class GaitCPG(base):
        def desired_qpos(self, phase=None):
            phase = self.phase if phase is None else phase
            q = np.zeros(12)
            for i, leg in enumerate(LEGS):
                q[3 * i : 3 * i + 3] = self._leg_targets(leg, phase + g["offsets"][i])
            return q

    k = STOCK_GEAR / float(env.unwrapped.model.actuator_gear[0, 0])
    c = GaitCPG(env, preset="medium", freq=g["freq"], duty=g["duty"], kp=KP * k, kd=KD * k)
    u = env.unwrapped  # make the env's reward clock expect the same footfall pattern
    u.FOOT_PHASE_OFFSETS = np.array(g["offsets"])
    u._gait_duty, u._gait_frequency = g["duty"], g["freq"]
    u._phase_dt = 2.0 * PI * g["freq"] * u.dt
    return c


class GaitEnv(LoadEnv):
    def __init__(self, robot="leaper_phys", loads=(0.0,), gait="trot", scale=SCALE, **kw):
        super().__init__(robot, loads, **kw)
        self.gait, self.scale = gait, scale
        self._ctrls = {x: controller(e, gait) for x, e in self._envs.items()}
        self.ctrl = self._ctrls[self.load]

    def reset(self, *, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        self.ctrl = self._ctrls[self.load]
        self.ctrl.reset()
        return out

    def step(self, action):
        u = np.clip(self.ctrl.act() + self.scale * np.asarray(action), -1.0, 1.0)
        out = super().step(u)
        self.ctrl.step_phase()
        return out
