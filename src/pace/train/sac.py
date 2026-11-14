"""Train and run the learned walker: ARC-RL's SAC agent on the load-aware environment.

Concept: *SAC* (soft actor-critic) learns a walking policy by trial and error. It keeps every
step it has taken in a replay buffer and, after each new step, improves two value networks
(how good is this action here?) and the policy (pick actions the value networks like, while
staying a little random so it keeps exploring). The agent, networks and update rule are
ARC-RL's, unchanged (``third_party/ARC_RL/src/algos/agent_sac.py``); this module adds the
training loop around ``pace.train.env.LoadEnv``, evaluation per load, and checkpoints that
``SacWalker`` can load anywhere a walker is used.

Every number from here is simulation only.
"""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np

from pace.sim.arcrl import register_envs
from pace.train.env import LoadEnv

CURVE_FIELDS = ("seed", "step", "load", "eval_return", "speed_mps", "fell_frac", "ep_steps",
                "wall_s")  # fmt: skip
CHECKPOINT = "checkpoint.pt"


def _torch():
    import torch

    torch.set_num_threads(1)  # small networks: one thread each, so seeds can run side by side
    return torch


def _seed_everything(seed: int) -> None:
    torch = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)  # ARC-RL's replay buffer samples with the global numpy generator
    random.seed(seed)


def make_agent(obs_dim: int, act_dim: int, act_limit: float, width: int, start_steps: int):
    """ARC-RL's SACAgent with its default settings (lr 3e-4, gamma 0.99, batch 256)."""
    register_envs()  # puts the ARC-RL checkout on sys.path
    from src.algos.agent_sac import SACAgent

    torch = _torch()
    return SACAgent(
        env_name="leaper", obs_dim=obs_dim, act_dim=act_dim, act_limit=act_limit,
        device=torch.device("cpu"), start_steps=start_steps, hidden_sizes=(width, width),
    )  # fmt: skip


def save_checkpoint(agent, path: Path, **meta) -> Path:
    """Write networks + what is needed to rebuild them. ``policy``/``qs`` match ARC-RL's keys."""
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy": agent.policy_net.state_dict(),
            "qs": [q.state_dict() for q in agent.q_net_list],
            "log_alpha": float(agent.log_alpha.item()),
            "obs_dim": agent.obs_dim,
            "act_dim": agent.act_dim,
            "act_limit": agent.act_limit,
            "width": agent.hidden_sizes[0],
            **meta,
        },
        path,
    )
    return path


def load_checkpoint(path) -> dict:
    return _torch().load(Path(path), map_location="cpu", weights_only=True)


def load_weights(agent, ckpt: dict) -> None:
    """Continue from ``ckpt``: policy, value networks (and their targets) and temperature."""
    torch = _torch()
    agent.policy_net.load_state_dict(ckpt["policy"])
    for q, target, state in zip(agent.q_net_list, agent.q_target_net_list, ckpt["qs"], strict=True):
        q.load_state_dict(state)
        target.load_state_dict(state)
    with torch.no_grad():
        agent.log_alpha.fill_(ckpt["log_alpha"])
    agent.alpha = float(agent.log_alpha.exp().item())


def evaluate(act, env: LoadEnv, loads, episodes: int, seed: int) -> list[dict]:
    """Walk ``episodes`` episodes per load with ``act(obs) -> action`` (no exploration noise).

    One dict per load: mean return, forward speed (m/s), share of episodes that fell, steps.
    """
    out = []
    for load in loads:
        rets, speeds, fells, lens = [], [], [], []
        for ep in range(episodes):
            obs, info = env.reset(seed=seed * 1000 + ep, options={"load": load})
            x0, ret, n, fell = float(info["x_position"]), 0.0, 0, False
            while True:
                obs, reward, terminated, truncated, info = env.step(act(obs))
                ret += float(reward)
                n += 1
                if terminated or truncated:
                    fell = bool(terminated)
                    break
            rets.append(ret)
            speeds.append((float(info["x_position"]) - x0) / (n * env.dt))
            fells.append(fell)
            lens.append(n)
        out.append(
            {"load": float(load), "eval_return": float(np.mean(rets)),
             "speed_mps": float(np.mean(speeds)), "fell_frac": float(np.mean(fells)),
             "ep_steps": float(np.mean(lens))}
        )  # fmt: skip
    return out


def train_sac(
    out_dir,
    robot: str = "leaper_phys",
    loads=(0.0,),
    eval_loads=(0.0, 0.2, 0.4),
    seed: int = 0,
    steps: int = 1_000_000,
    eval_every: int = 10_000,
    eval_episodes: int = 5,
    start_steps: int = 5000,
    width: int = 256,
    init=None,
    stop=None,
    step_offset: int = 0,
) -> list[dict]:
    """Train one seed for ``steps`` env steps; returns the evaluation rows (``CURVE_FIELDS``).

    From scratch (``init`` None) this follows ARC-RL's ``main.py``: ``start_steps`` random
    actions, one update per step. With ``init`` (a checkpoint path) it continues from those
    weights: the policy acts from the first step and updates wait until ``start_steps``
    transitions are in the (new, empty) replay buffer, so the loaded networks are not trained
    on a handful of samples. ``stop(rows) -> bool`` is asked after every evaluation and ends
    training early when true (the fine-tune stop rule). Writes ``curve.csv`` (one row per
    evaluation and load, appended as it goes) and ``checkpoint.pt`` into ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(seed)
    all_loads = sorted({float(x) for x in (*loads, *eval_loads)})
    env = LoadEnv(robot, loads)
    test_env = LoadEnv(robot, all_loads)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    ckpt = load_checkpoint(init) if init else None
    if ckpt:
        width = ckpt["width"]  # continue with the network the checkpoint was trained with
    agent = make_agent(obs_dim, act_dim, float(env.action_space.high[0]), width,
                       0 if init else start_steps)  # fmt: skip
    update_after = 0
    if ckpt:
        load_weights(agent, ckpt)
        agent.start_steps = -1  # buffer_size > start_steps from the first step: policy acts
        update_after = start_steps
    env.action_space.seed(seed)
    meta = dict(robot=robot, base_mass_kg=env.base_mass_kg, loads=list(map(float, loads)),
                seed=seed)  # fmt: skip
    curve = out_dir / "curve.csv"
    with open(curve, "w", newline="") as f:
        csv.DictWriter(f, CURVE_FIELDS).writeheader()
    rows: list[dict] = []
    t0 = time.perf_counter()
    try:
        obs, _ = env.reset(seed=seed)
        for t in range(1, steps + 1):
            action = agent.get_exploration_action(obs, env)
            obs_next, reward, terminated, truncated, _ = env.step(action)
            agent.store_data(obs, action, reward, obs_next, terminated)
            if t > update_after:
                agent.train(current_env_step=t)
            obs = obs_next
            if terminated or truncated:
                obs, _ = env.reset()
            if t % eval_every == 0 or t == steps:
                wall = round(time.perf_counter() - t0, 1)
                new = [
                    {"seed": seed, "step": step_offset + t, **r, "wall_s": wall}
                    for r in evaluate(agent.get_test_action, test_env, eval_loads,
                                      eval_episodes, seed)
                ]  # fmt: skip
                rows += new
                with open(curve, "a", newline="") as f:
                    csv.DictWriter(f, CURVE_FIELDS).writerows(new)
                save_checkpoint(agent, out_dir / CHECKPOINT, step=step_offset + t, **meta)
                if stop is not None and stop(new):
                    break
    finally:
        env.close()
        test_env.close()
    return rows


class SacWalker:
    """A trained policy behind the ``Walker`` interface (``pace.core.protocols``).

    ``checkpoint`` is a file written by ``train_sac``. The load the policy is told about is
    read from the env's model (total mass over the robot's own mass), so the same walker works
    at any payload the env was built with.
    """

    name = "sac"

    def __init__(self, env, checkpoint):
        register_envs()
        from src.algos.core import TanhGaussianPolicy

        self._torch = _torch()
        self.checkpoint = str(checkpoint)
        ckpt = load_checkpoint(checkpoint)
        self._env = env.unwrapped
        mass = float(self._env.model.body_mass.sum())
        self.load = round(mass / ckpt["base_mass_kg"] - 1.0, 4)  # the model file rounds masses
        if ckpt["obs_dim"] != self._env.observation_space.shape[0] + 1:
            raise ValueError(f"{checkpoint} was trained on a different robot observation")
        self.policy = TanhGaussianPolicy(
            ckpt["obs_dim"], ckpt["act_dim"], (ckpt["width"],) * 2,
            action_limit=ckpt["act_limit"], layer_norm=True,
        )  # fmt: skip
        self.policy.load_state_dict(ckpt["policy"])
        self.policy.eval()

    def reset(self) -> None:
        pass

    def act(self):
        obs = np.append(self._env._get_obs(), self.load)
        with self._torch.no_grad():
            x = self._torch.as_tensor(obs, dtype=self._torch.float32).unsqueeze(0)
            action = self.policy(x, deterministic=True, return_log_prob=False)[0]
        return action.numpy().reshape(-1)

    def advance(self) -> None:
        pass

    def settings(self) -> dict:
        return {"checkpoint": self.checkpoint}
