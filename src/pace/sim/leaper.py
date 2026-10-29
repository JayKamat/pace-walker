"""Make a Leaper environment with a payload added to the torso."""

from __future__ import annotations

from dataclasses import dataclass

from pace.sim.arcrl import register_envs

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


def make_env(payload_frac: float = 0.0, env_id: str = "Leaper-v1", **kwargs):
    """Return (env, info). ``payload_frac`` is extra torso mass as a fraction of body mass."""
    if payload_frac < 0:
        raise ValueError("payload_frac must be >= 0")
    register_envs()
    import gymnasium as gym

    env = gym.make(env_id, **kwargs)
    model = env.unwrapped.model
    total = float(model.body_mass.sum())
    torso = float(model.body_mass[TORSO_BODY])
    payload = payload_frac * total
    model.body_mass[TORSO_BODY] = torso + payload
    info = LeaperInfo(
        total_mass_kg=total,
        torso_mass_kg=torso,
        payload_kg=payload,
        physics_dt=float(model.opt.timestep),
        control_dt=float(env.unwrapped.dt),
        obs_dim=int(env.observation_space.shape[0]),
        act_dim=int(env.action_space.shape[0]),
    )
    return env, info
