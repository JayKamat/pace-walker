"""Ground adaptation module (RMA-style phase 2).

Concept: a walker trained with the true ground facts under each foot (grip and sinkage,
``pace.sim.go1.EXT_N`` inputs, phase 1) cannot get them on a real robot. The adaptation
module estimates them from what the robot already feels: the last second of its own
proprioception (body velocity, gyro, gravity, joint angles and speeds, last action, command;
the first 48 inputs). A small 1-D convolution over those 52 steps (as in RMA, Kumar et al.
2021) is trained by regression on walks over random ground layouts, first with the true facts
in the loop, then with its own estimates in the loop (DAgger), so it learns on the states it
will see. ``Adapter`` runs it next to a walker: every control step it writes its estimate into
``env.extrinsics`` (``env.ext_override = True``).

HYPOTHETICAL robot and ground models; simulation only."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HISTORY = 52  # control steps of proprioception the module reads (~1 s at 50 Hz; the strided
# first convolution then ends exactly on the newest step)
PROPRIO = 48  # the walker's own-sensing inputs (pace.sim.go1 observation, first 48)
SPEED = 0.8  # forward command, m/s (as pace.ground)


def _torch():
    import torch

    return torch


def adapt_net(n_out: int):
    """The module: per-step 48 -> 32 projection, three 1-D convolutions over time, -> facts."""
    nn = _torch().nn

    class AdaptNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(PROPRIO, 32), nn.ELU())
            self.conv = nn.Sequential(
                nn.Conv1d(32, 32, 8, stride=4), nn.ELU(),
                nn.Conv1d(32, 32, 5), nn.ELU(),
                nn.Conv1d(32, 32, 5), nn.ELU(),
            )  # fmt: skip
            self.out = nn.Linear(32 * ((HISTORY - 8) // 4 + 1 - 8), n_out)

        def forward(self, x):  # x: (batch, HISTORY, PROPRIO), normalised
            h = self.proj(x).transpose(1, 2)
            return self.out(self.conv(h).flatten(1))

    return AdaptNet()


class Adapter:
    """Runs a trained module next to a walker: ``update(env)`` once per control step, before
    the walker acts. Until a full second of history exists the buffer repeats the first frame."""

    def __init__(self, path):
        torch = _torch()
        d = torch.load(path, weights_only=False)
        self.net = adapt_net(int(d["n_out"]))
        self.net.load_state_dict(d["net"])
        self.net.eval()
        self.mean, self.inv_std = np.asarray(d["mean"]), np.asarray(d["inv_std"])
        self.buf: np.ndarray | None = None

    def reset(self) -> None:
        self.buf = None

    def push(self, proprio: np.ndarray) -> np.ndarray:
        torch = _torch()
        x = (np.asarray(proprio[:PROPRIO]) - self.mean) * self.inv_std
        if self.buf is None:
            self.buf = np.repeat(x[None], HISTORY, axis=0)
        else:
            self.buf = np.roll(self.buf, -1, axis=0)
            self.buf[-1] = x
        with torch.no_grad():
            return self.net(torch.as_tensor(self.buf, dtype=torch.float32)[None])[0].numpy()

    def update(self, env) -> np.ndarray:
        """Reads the env's proprioception, writes the estimate into ``env.extrinsics``."""
        env.ext_override = True
        est = self.push(env.observation())
        env.extrinsics[:] = est
        return est


def collect(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    """One walk on a random ground layout (``pace.sim.ground.GroundRanges``) and a random ramp;
    ``job = (policy, seed, adapter_path or "", reflex, seconds, payload_kg)``. Returns the
    proprioception (T, 48) and the true ground facts (T, EXT_N) at every control step."""
    from pace.registry import ROBOTS, WALKERS
    from pace.sim.go1 import EXT_N, FALL_UPRIGHT, SCAN_N
    from pace.sim.ground import GroundEnv, GroundRanges, SlipGovernor, ramp_tile
    from pace.train.go1_policy import load_actor

    policy, seed, adapter, reflex, seconds, payload_kg = job
    torch = _torch()
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    deg = float(rng.choice([0.0, 0.0, 0.0, 5.0, 10.0, 15.0]))
    terrain = ramp_tile(deg) if deg else None
    env, _ = ROBOTS.get("go1_hl_cool")(load_frac=payload_kg / 85.5, visual=False, noise=True,
                                       command=(SPEED, 0.0, 0.0), height_scan=True,
                                       terrain=terrain, start="west", payload_layout="panniers",
                                       max_steps=10**9,
                                       ext_obs=load_actor(policy).obs_mean.shape[0]
                                       == 48 + SCAN_N + EXT_N)  # fmt: skip
    gmap = GroundRanges(p_on=1.0).draw(rng)
    genv = GroundEnv(env, gmap, seed=seed)
    walker = WALKERS.get("go1_ppo")(env, policy)
    ad = Adapter(adapter) if adapter else None
    gov = SlipGovernor() if reflex else None
    genv.reset(seed=seed)
    xs, ys = [], []
    for _ in range(int(seconds / env.dt)):
        q = env.data.qpos
        yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
        f = gov.update(genv, env.dt) if gov else 1.0
        env.set_command((SPEED * f, 0.0, float(np.clip(-2.0 * yaw, -0.6, 0.6))))
        truth = genv.extrinsics()
        if ad is not None:
            o = env.observation()
            ad.update(env)
        else:
            env.extrinsics[:] = truth
            o = env.observation()
        xs.append(o[:PROPRIO].copy())
        ys.append(truth)
        genv.step(walker.act())
        if env.upright() < FALL_UPRIGHT or env._off_patch():
            break
    env.close()
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def windows(walks, every: int = 2):
    """(history window, facts at its last step) index pairs over a list of walks."""
    out = []
    for w, (x, _) in enumerate(walks):
        out += [(w, t) for t in range(0, len(x), every)]
    return out


def _batch(walks, idx, mean, inv_std):
    xb = np.empty((len(idx), HISTORY, PROPRIO), np.float32)
    yb = np.empty((len(idx), walks[0][1].shape[1]), np.float32)
    for k, (w, t) in enumerate(idx):
        x, y = walks[w]
        lo = t - HISTORY + 1
        seg = x[max(lo, 0) : t + 1]
        if lo < 0:  # the start of a walk: repeat the first frame (as Adapter does)
            seg = np.concatenate([np.repeat(seg[:1], -lo, axis=0), seg])
        xb[k] = (seg - mean) * inv_std
        yb[k] = y[t]
    return xb, yb


def fit(walks, test, epochs: int = 8, batch: int = 512, lr: float = 1e-3, seed: int = 0,
        init: dict | None = None, echo=print) -> dict:  # fmt: skip
    """Trains the module on ``walks`` (list of (proprio, facts)) and scores it on ``test``.
    Returns the saved dict (net weights, normalisation, scores)."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    allx = np.concatenate([x for x, _ in walks])
    mean = allx.mean(0) if init is None else init["mean"]
    inv_std = 1.0 / (allx.std(0) + 1e-3) if init is None else init["inv_std"]
    n_out = walks[0][1].shape[1]
    net = adapt_net(n_out)
    if init is not None:
        net.load_state_dict(init["net"])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    idx = windows(walks)
    for ep in range(epochs):
        rng.shuffle(idx)
        tot = 0.0
        for i in range(0, len(idx), batch):
            xb, yb = _batch(walks, idx[i : i + batch], mean, inv_std)
            loss = torch.nn.functional.mse_loss(net(torch.as_tensor(xb)), torch.as_tensor(yb))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(xb)
        echo(f"epoch {ep + 1}: train mse {tot / len(idx):.4f}")
    scores = score(net, test, mean, inv_std)
    echo(f"test: grip MAE {scores['grip_mae_mu']:.3f} mu, R2 {scores['grip_r2']:.2f}; "
         f"sink MAE {scores['sink_mae_cm']:.2f} cm, R2 {scores['sink_r2']:.2f}")  # fmt: skip
    return {"net": net.state_dict(), "mean": mean, "inv_std": inv_std, "n_out": n_out,
            "history": HISTORY, "scores": scores}  # fmt: skip


def score(net, test, mean, inv_std) -> dict:
    """Mean absolute error (in mu and cm) and R² of the estimates on held-out walks."""
    torch = _torch()
    idx = windows(test, every=5)
    xb, yb = _batch(test, idx, mean, inv_std)
    with torch.no_grad():
        p = net(torch.as_tensor(xb)).numpy()
    r2 = lambda a, b: 1 - np.mean((a - b) ** 2) / max(np.var(b), 1e-9)  # noqa: E731
    return {
        "grip_mae_mu": float(np.mean(np.abs(p[:, :4] - yb[:, :4]))) * 0.3,
        "grip_r2": float(r2(p[:, :4], yb[:, :4])),
        "sink_mae_cm": float(np.mean(np.abs(p[:, 4:] - yb[:, 4:]))) * 5.0,
        "sink_r2": float(r2(p[:, 4:], yb[:, 4:])),
        "n_windows": len(idx),
    }


def save(d: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _torch().save(d, path)
    return path
