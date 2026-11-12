"""Make a Leaper environment with a payload added to the torso."""

from __future__ import annotations

from dataclasses import dataclass

from pace.sim.arcrl import register_envs
from pace.sim.heightfield import HeightTile
from pace.sim.model import PhysScale, build_xml, runway_m, stock_mass_kg, write_xml

TORSO_BODY = 1  # body index of the Leaper's main body in the MuJoCo model


@dataclass
class LeaperInfo:
    total_mass_kg: float
    torso_mass_kg: float
    payload_kg: float
    physics_dt: float
    control_dt: float
    obs_dim: int
    act_dim: int
    motor_nm: float = 150.0  # peak torque per motor
    runway_m: float = float("inf")  # forward distance available before the terrain ends


def make_env(
    payload_frac: float = 0.0,
    env_id: str = "Leaper-v1",
    scale: PhysScale | None = None,
    terrain: HeightTile | None = None,
    **kwargs,
):
    """Return (env, info). ``payload_frac`` is extra mass as a fraction of body mass.

    With no ``scale`` and no ``terrain`` this is ARC-RL's stock Leaper on its flat floor, and
    the payload is extra mass at the torso centre (unchanged behaviour). ``scale`` makes the
    physically scaled robot (``pace.sim.model.PhysScale``), whose payload is a box on top of
    the torso; ``terrain`` puts a ``HeightTile`` under the robot (already turned to the
    heading with ``pace.sim.heightfield.oriented``).
    """
    if payload_frac < 0:
        raise ValueError("payload_frac must be >= 0")
    import gymnasium as gym

    if scale is None and terrain is None:
        register_envs()
        env = gym.make(env_id, **kwargs)
        model = env.unwrapped.model
        total = float(model.body_mass.sum())
        payload = payload_frac * total
        model.body_mass[TORSO_BODY] += payload
    else:
        from pace.sim.env import ENV_ID, register

        register()
        total = scale.mass_kg if scale is not None else stock_mass_kg()
        payload = payload_frac * total
        boxed = payload if scale is not None else 0.0
        path = write_xml(build_xml(scale, boxed, terrain))
        try:
            env = gym.make(ENV_ID, xml_file=str(path), terrain=terrain, **kwargs)
        finally:
            path.unlink()
            path.parent.rmdir()
        model = env.unwrapped.model
        if scale is None:
            model.body_mass[TORSO_BODY] += payload
    info = LeaperInfo(
        total_mass_kg=total,
        torso_mass_kg=float(model.body_mass[TORSO_BODY]) - payload,
        payload_kg=payload,
        physics_dt=float(model.opt.timestep),
        control_dt=float(env.unwrapped.dt),
        obs_dim=int(env.observation_space.shape[0]),
        act_dim=int(env.action_space.shape[0]),
        motor_nm=float(model.actuator_gear[0, 0]),
        runway_m=runway_m(terrain) if terrain is not None else float("inf"),
    )
    return env, info
