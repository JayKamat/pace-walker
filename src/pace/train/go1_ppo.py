"""Fine-tune the Go1 walking policy with PPO on real terrain and payload (CPU, many robots at once).

Concept: *PPO* (proximal policy optimisation) is the standard method for training legged-robot
policies. Many robots walk in parallel; after every short batch of steps, the policy is nudged
toward actions that did better than expected, but only a little (the "proximal" clip), so
learning stays stable. We use ``rsl_rl``, the PPO library from ETH Zurich's legged-robotics lab
that MuJoCo Playground also uses. *Fine-tuning*: instead of learning from nothing, the actor
starts as Playground's trained Go1 policy (``pace.train.go1_policy``), and training continues
on Quincy lidar patches with a payload drawn per episode. A fresh critic is first trained
alone for a few iterations (actor frozen) so the first policy updates are not driven by a
random value estimate.

The actor sees the same 48 numbers as the pretrained policy; the critic also sees the
payload, foot contacts and the true body velocity (it is only used in training). Actions pass
through ``tanh`` in the environment, matching the pretrained policy. Simulation only.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from pace.sim.go1 import Go1Env

FORWARD_EVAL = (0.8, 0.0, 0.0)  # m/s forward, the evaluation command
EVAL_FIELDS = ("iteration", "env_steps", "load", "fell_frac", "distance_m", "speed_mps",
               "wall_s", "ground")  # fmt: skip


def quincy_tiles(window, n: int, size_m: float, seed: int, max_p90_deg: float = 30.0):
    """``n`` random square patches of a lidar window (``.npz`` with ``z`` and ``cell_m``, row 0
    = north), as row/col of their NW corner in meters, keeping those whose 90th-percentile
    slope is at most ``max_p90_deg``. At Quincy about a third of random 20 m patches are
    steeper than 25 deg and 15 % hold the quarry's cliffs."""
    d = np.load(window)
    z, c = d["z"], float(d["cell_m"])
    gy, gx = np.gradient(z, c)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    rng = np.random.default_rng(seed)
    hi, k = int(z.shape[0] * c - size_m) - 1, int(round(size_m / c))
    out = []
    while len(out) < n:
        r, col = (int(v) for v in rng.integers(0, hi, 2))
        rr, cc = int(r / c), int(col / c)
        if np.percentile(slope[rr : rr + k, cc : cc + k], 90) <= max_p90_deg:
            out.append((r, col))
    return out


def make_env(spec: dict) -> Go1Env:
    terrain = None
    if spec.get("routes_file"):
        terrain = load_routes(spec["routes_file"])[0]
    elif spec.get("patch") is not None:
        from pace.sim.heightfield import grid_patch

        d = np.load(spec["window"])
        r, c = spec["patch"]
        terrain = grid_patch(d["z"], float(d["cell_m"]), r, c, spec["size_m"], site="quincy")
        if spec.get("rocks"):  # made-up sub-metre rocks the 1 m lidar cannot see
            from pace.sim.heightfield import add_rocks

            terrain = add_rocks(terrain, **spec["rocks"])
    cls, extra = Go1Env, {}
    if spec.get("robot", "go1") == "anymal_c":
        from pace.sim.anymal import AnymalEnv as cls
    elif spec.get("robot") in ("go1_hl", "go1_hl_cool"):
        from pace.registry import GO1_HL_SCALE, HL_COOL_RATED_NM, X15_PEAK_NM, X15_RATED_NM

        rated = HL_COOL_RATED_NM if spec["robot"] == "go1_hl_cool" else X15_RATED_NM
        extra.update(scale=GO1_HL_SCALE, motor_peak_nm=X15_PEAK_NM, motor_rated_nm=rated)
    elif spec.get("scale"):  # any geometric scale of the Go1 (size studies)
        extra["scale"] = float(spec["scale"])
    elif spec.get("robot") == "go1_xl":
        from pace.registry import GO1_XL_SCALE

        extra["scale"] = GO1_XL_SCALE
    elif spec.get("robot") == "go1_go2knee":
        from pace.registry import GO2_KNEE_NM

        extra["knee_nm"] = GO2_KNEE_NM
    if spec.get("payload_layout"):
        extra["payload_layout"] = spec["payload_layout"]
    env = cls(**extra, terrain=terrain, payload_range=spec.get("payload_range"),
                  payload_frac=spec.get("payload_frac", 0.0), command=spec.get("command"),
                  randomize=spec.get("randomize", True), noise=spec.get("noise", True),
                  random_yaw=spec.get("random_yaw", True), start=spec.get("start", "center"),
                  max_steps=spec.get("max_steps", 1000),
                  visual=spec.get("visual", False),
                  fall_upright=spec.get("fall_upright", 0.0),
                  height_scan=spec.get("height_scan", False),
                  **({"slip_obs": True} if spec.get("slip_obs") else {}),
                  **({"ext_obs": True} if spec.get("ext_obs") else {}))  # fmt: skip
    if spec.get("ground") is not None or spec.get("ground_map_seed") is not None:
        # ground chaos: each foot gets the ground it stands on (ice, mud, sand, ...): a fresh
        # random layout every episode in training, a fixed patchwork per test patch
        from pace.sim.ground import GroundEnv, GroundMap, GroundRanges

        if spec.get("ground_map_seed") is not None:
            gmap = GroundMap.patchwork(np.random.default_rng(spec["ground_map_seed"]),
                                       length_m=44.0, width_m=24.0, x0=-12.0)  # fmt: skip
            env = GroundEnv(env, gmap, seed=int(spec.get("seed", 0)))
        else:
            ranges = GroundRanges(**{k: tuple(v) if isinstance(v, list) else v
                                     for k, v in spec["ground"].items()})  # fmt: skip
            env = GroundEnv(env, ranges=ranges, seed=int(spec.get("seed", 0)))
    if spec.get("reflex") is not None:  # the slip reflex in the loop (pace.sim.ground)
        from pace.sim.ground import ReflexEnv

        env = ReflexEnv(env, **spec["reflex"])
    if spec.get("stress") is not None or spec.get("balance_weight"):
        # balance training: a new random stress every episode and a capture-point reward term
        from pace.sim.stress import StressedEnv, StressRanges

        ranges = None
        if spec.get("stress") is not None:
            ranges = StressRanges(**{k: tuple(v) if isinstance(v, list) else v
                                     for k, v in spec["stress"].items()})  # fmt: skip
        env = StressedEnv(env, ranges=ranges, balance_weight=spec.get("balance_weight", 0.0),
                          seed=int(spec.get("seed", 0)))  # fmt: skip
    return env


class RouteTask:
    """Training on job routes: each episode starts at a random point along one of the routes,
    facing along it, and the command steers the robot along the route (as in a real job)."""

    def __init__(self, env: Go1Env, routes: list, rng):
        from pace.core.geometry import RouteFollower

        self.env, self.rng = env, rng
        self.followers = [RouteFollower(r) for r in routes]
        self.f = self.followers[0]

    def reset(self) -> None:
        self.f = self.followers[int(self.rng.integers(len(self.followers)))]
        self.f.reset()
        s0 = self.rng.uniform(0.0, max(0.0, self.f.length_m - 15.0))
        self.f.i = int(np.searchsorted(self.f.s, s0))
        p = self.f.p[self.f.i]
        self.env.place(float(p[0]), float(p[1]), self.f.target_yaw(p))

    def steer(self) -> bool:
        """Set the command; True once the route's end is reached."""
        from pace.sim.go1 import route_command

        self.env.set_command(route_command(self.env, self.f))
        return self.f.done


def load_routes(path) -> tuple:
    """(HeightTile, [route xy arrays]) from a file written by ``save_routes``."""
    from pace.sim.heightfield import HeightTile

    d = np.load(path)
    tile = HeightTile(str(d["site"]), str(d["tile_id"]), d["z"], float(d["cell_m"]))
    return tile, [d[k] for k in sorted(d.files) if k.startswith("route_")]


def save_routes(path, tile, routes: dict) -> Path:
    """Write a job corridor (``tile``) and its routes (name -> world xy) for route training."""
    path = Path(path)
    np.savez_compressed(path, z=tile.z, cell_m=tile.cell_m, site=tile.site, tile_id=tile.tile_id,
                        **{f"route_{k}": np.asarray(v) for k, v in routes.items()})  # fmt: skip
    return path


def _privileged(env: Go1Env, obs) -> np.ndarray:
    d = env.data
    contact = env.contacts()
    height = d.qpos[2] - env.ground_z(d.qpos[0], d.qpos[1])
    extra = [env.sensor("local_linvel"), env.payload_frac, contact, height]
    return np.hstack([obs, *extra]).astype(np.float32)


def _worker(conn, specs, seed):
    import torch

    torch.set_num_threads(1)
    envs = [make_env(s) for s in specs]
    rng = np.random.default_rng(seed)
    tasks = [RouteTask(e, load_routes(s["routes_file"])[1], rng) if s.get("routes_file") else None
             for e, s in zip(envs, specs, strict=True)]  # fmt: skip

    def reset(i):
        o, _ = envs[i].reset()
        if tasks[i] is not None:
            tasks[i].reset()
            tasks[i].steer()
            o = envs[i].observation()
        return o

    obs = []
    for i, e in enumerate(envs):
        e.reset(seed=seed + i)
        obs.append(reset(i))
    while True:
        cmd, data = conn.recv()
        if cmd == "obs":
            conn.send(
                (
                    np.stack(obs),
                    np.stack([_privileged(e, o) for e, o in zip(envs, obs, strict=True)]),
                )
            )
        elif cmd == "step":
            out = []
            for i, (e, a) in enumerate(zip(envs, data, strict=True)):
                o, r, term, trunc, info = e.step(np.tanh(a))
                if tasks[i] is not None:
                    term = term or e.upright() < 0.3  # a fall on a route ends the episode
                    trunc = trunc or tasks[i].steer()
                    o = e.observation()
                ep = None
                if term or trunc:
                    ep = (bool(term), e.payload_frac, e.steps)
                    o = reset(i)
                obs[i] = o
                out.append((o, _privileged(e, o), r, term, trunc, ep))
            conn.send(out)
        elif cmd == "close":
            for e in envs:
                e.close()
            conn.close()
            return


class Go1VecEnv:
    """``rsl_rl``'s VecEnv over Go1 envs spread across worker processes (CPU)."""

    def __init__(self, specs: list[dict], workers: int, obs_mean, obs_inv_std, seed: int = 0):
        import torch

        self.torch = torch
        self.num_envs, self.num_actions = len(specs), 12
        self.max_episode_length = max(s.get("max_steps", 1000) for s in specs)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.device, self.cfg = "cpu", {}
        self.mean, self.inv_std = np.asarray(obs_mean), np.asarray(obs_inv_std)
        ctx = mp.get_context("spawn")
        chunks = np.array_split(np.arange(self.num_envs), workers)
        self.chunks = [c for c in chunks if len(c)]
        self.conns, self.procs = [], []
        for k, idx in enumerate(self.chunks):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, [specs[i] for i in idx], seed + 1000 * k),
                            daemon=True)  # fmt: skip
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.falls = self.episodes = 0

    def _pack(self, actor, critic):
        from tensordict import TensorDict

        t = self.torch
        actor = (np.asarray(actor) - self.mean) * self.inv_std
        return TensorDict({"policy": t.as_tensor(actor, dtype=t.float32),
                           "critic": t.as_tensor(np.asarray(critic), dtype=t.float32)},
                          batch_size=[self.num_envs])  # fmt: skip

    def get_observations(self):
        for c in self.conns:
            c.send(("obs", None))
        parts = [c.recv() for c in self.conns]
        return self._pack(np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]))

    def step(self, actions):
        t = self.torch
        acts = actions.detach().cpu().numpy()
        for c, idx in zip(self.conns, self.chunks, strict=True):
            c.send(("step", acts[idx]))
        rows = [r for c in self.conns for r in c.recv()]
        obs = np.stack([r[0] for r in rows])
        priv = np.stack([r[1] for r in rows])
        rew = t.as_tensor([r[2] for r in rows], dtype=t.float32)
        term = np.array([r[3] for r in rows])
        trunc = np.array([r[4] for r in rows])
        done = term | trunc
        self.episode_length_buf += 1
        self.episode_length_buf[t.as_tensor(done)] = 0
        eps = [r[5] for r in rows if r[5] is not None]
        self.episodes += len(eps)
        self.falls += sum(e[0] for e in eps)
        extras = {"time_outs": t.as_tensor(trunc & ~term), "log": {}}
        if eps:
            extras["log"]["/episode/fell"] = float(np.mean([e[0] for e in eps]))
            extras["log"]["/episode/payload"] = float(np.mean([e[1] for e in eps]))
        return self._pack(obs, priv), rew, t.as_tensor(done, dtype=t.long), extras

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


def ppo_config(steps_per_env: int, entropy: float, lr: float, init_std: float,
               actor_norm: bool = False) -> dict:  # fmt: skip
    """rsl_rl settings: Playground-like PPO for legged robots, sized for a CPU."""
    return {
        "num_steps_per_env": steps_per_env, "save_interval": 50, "multi_gpu": None,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "critic"]},
        "actor": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128],
                  "activation": "swish", "obs_normalization": actor_norm,
                  "distribution_cfg": {"class_name": "GaussianDistribution",
                                       "init_std": init_std, "std_type": "log"}},
        "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128],
                   "activation": "swish", "obs_normalization": True},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 4, "num_mini_batches": 4,
                      "clip_param": 0.2, "gamma": 0.97, "lam": 0.95, "value_loss_coef": 1.0,
                      "entropy_coef": entropy, "learning_rate": lr, "max_grad_norm": 1.0,
                      "schedule": "adaptive", "desired_kl": 0.01},
        "logger": "tensorboard",
    }  # fmt: skip


def load_pretrained_into(actor_model, pretrained) -> None:
    """Copy the pretrained Go1 actor into rsl_rl's actor MLP (hidden layers and the 12 action
    outputs; rsl_rl keeps its own exploration noise)."""
    import torch

    linears = [m for m in actor_model.mlp if isinstance(m, torch.nn.Linear)]
    src = [*pretrained.hidden, pretrained.out]
    with torch.no_grad():
        for dst, s in zip(linears[:-1], src[:-1], strict=True):
            dst.weight.copy_(s.weight)
            dst.bias.copy_(s.bias)
        linears[-1].weight.copy_(src[-1].weight[:12])
        linears[-1].bias.copy_(src[-1].bias[:12])


def export_actor(actor_model, pretrained, path, **meta):
    """Save the rsl_rl actor back as a ``Go1Actor`` checkpoint (``go1_ppo:<path>`` walker)."""
    import copy

    import torch

    from pace.train.go1_policy import save_actor

    out = copy.deepcopy(pretrained)
    linears = [m for m in actor_model.mlp if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for dst, s in zip([*out.hidden], linears[:-1], strict=True):
            dst.weight.copy_(s.weight)
            dst.bias.copy_(s.bias)
        out.out.weight[:12].copy_(linears[-1].weight)
        out.out.bias[:12].copy_(linears[-1].bias)
        norm = getattr(actor_model, "obs_normalizer", None)
        if hasattr(norm, "_mean"):  # trained from scratch: fold rsl_rl's normaliser in
            out.obs_mean.copy_(norm._mean[0])
            out.obs_inv_std.copy_(1.0 / (norm._std[0] + norm.eps))
    return save_actor(out, path, **meta)


def _eval_job(job):
    import torch

    from pace.train.go1_policy import load_actor

    torch.set_num_threads(1)
    ckpt, spec, seed, steps = job
    env = make_env(spec)
    actor = load_actor(ckpt).eval()
    env.reset(seed=seed)
    x0 = float(env.data.qpos[0])
    fell = False
    for _ in range(steps):
        with torch.no_grad():
            a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            fell = bool(term)
            break
    d = float(env.data.qpos[0]) - x0
    env.close()
    return fell, d, env.steps * env.dt


def evaluate(ckpt, window, patches, loads, size_m: float, steps: int = 1000, workers: int = 8,
             robot: str = "go1", payload_layout: str = "top", height_scan: bool = False,
             rocks: dict | None = None, ground: bool = False, slip_obs: bool = False,
             reflex: dict | None = None, ext_obs: bool = False):  # fmt: skip
    """Walk forward at 0.8 m/s from the west edge of each eval patch at each load (clean
    sensors, no randomisation); one row per load: share fallen, mean distance and speed.
    ``ground``: each patch also gets a fixed random patchwork of ground types."""
    from pace.parallel import map_jobs

    jobs = [(str(ckpt), dict(robot=robot, payload_layout=payload_layout, window=str(window),
                             patch=p, size_m=size_m,
                             payload_frac=x, command=FORWARD_EVAL,
                             randomize=False, noise=False, random_yaw=False, start="west",
                             max_steps=steps, height_scan=height_scan,
                             rocks=None if not rocks else {**rocks, "seed": 7000 + i},
                             ground_map_seed=9000 + i if ground else None,
                             slip_obs=slip_obs, reflex=reflex, ext_obs=ext_obs), i, steps)
            for x in loads for i, p in enumerate(patches)]  # fmt: skip
    res = map_jobs(_eval_job, jobs, workers)
    rows = []
    for k, x in enumerate(loads):
        r = res[k * len(patches) : (k + 1) * len(patches)]
        rows.append({"load": x, "ground": "patchwork" if ground else "",
                     "fell_frac": float(np.mean([f for f, _, _ in r])),
                     "distance_m": float(np.mean([d for _, d, _ in r])),
                     "speed_mps": float(np.mean([d / t for _, d, t in r]))})  # fmt: skip
    return rows


def _forward(rng, share: float):
    """The job's command for ``share`` of the robots (None: Playground's random commands)."""
    return FORWARD_EVAL if share > 0 and rng.random() < share else None


def finetune_go1(out_dir, window, iterations: int = 500, num_envs: int = 128, workers: int = 14,
                 steps_per_env: int = 24, loads=(0.0, 0.4), flat_share: float = 0.25,
                 patch_m: float = 20.0, max_p90_deg: float = 30.0, critic_warmup: int = 20,
                 eval_every: int = 50,
                 eval_patches: int = 10, eval_loads=(0.0, 0.2, 0.4), seed: int = 0,
                 lr: float = 3e-4, entropy: float = 0.005, init_std: float = 0.3,
                 init: str = "pretrained", routes_file: str = "", route_share: float = 0.0,
                 robot: str = "go1", payload_layout: str = "top", fall_upright: float = 0.0,
                 height_scan: bool = False, rocks_per_m2: float = 0.0, rocks_max_m: float = 0.15,
                 rocks_cluster: int = 0, stress: dict | None = None,
                 balance_weight: float = 0.0, ground: dict | None = None,
                 forward_share: float = 0.0, slip_obs: bool = False,
                 reflex: dict | None = None, resume: str = "", ext_obs: bool = False,
                 echo=print) -> list[dict]:  # fmt: skip
    """PPO training of a walking policy on patches of the lidar ``window`` (``.npz``, see
    ``quincy_tiles``). ``init`` is Playground's Go1 policy, a ``.pt``, or ``scratch`` for a
    fresh network (e.g. ``robot="anymal_c"``). ``fall_upright`` > 0 ends training episodes at
    that tilt (``FALL_UPRIGHT`` = the route-run fall rule) instead of only upside down.
    ``height_scan`` gives the walker the lidar height scan (a 48-input walker is widened, its
    scan weights starting at zero); ``rocks_*`` scatter made-up rocks (clustered if
    ``rocks_cluster``) on the training and test patches. ``stress`` (``StressRanges`` fields)
    draws shoves, noise, lag, weak motors, slippery ground and a shifted load per episode, and
    ``balance_weight`` rewards a capture-point margin (``pace.sim.stress.StressedEnv``);
    evaluation stays clean so curves compare with earlier runs. ``ground`` (``GroundRanges``
    fields) gives every episode a random layout of ground types (``pace.sim.ground``); the
    walker is then also evaluated on the test patches covered with fixed patchworks.
    ``forward_share`` of the robots off the routes always get the job's command (0.8 m/s
    straight ahead) instead of Playground's random commands. ``slip_obs`` gives the walker
    ``SLIP_N`` more inputs (each foot's slip in stance, a widened walker's new weights start
    at zero); ``reflex`` (``SlipGovernor`` fields) runs the slip reflex in the loop, in
    training and evaluation. ``resume`` is an rsl_rl ``model_<n>.pt`` of an interrupted run with
    the same settings: training continues from it (weights, optimizer, iteration count).
    Writes ``curve.csv`` (evaluations),
    ``go1_finetuned.pt`` (the walker) and rsl_rl's own logs into ``out_dir``."""
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from pace.train.go1_policy import load_actor

    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = init == "scratch"
    if scratch:  # a fresh network; rsl_rl learns the observation scaling as it trains
        from pace.train.go1_policy import actor_class

        pretrained = actor_class()()
        critic_warmup = 0
    else:
        pretrained = load_actor(init)  # the starting actor ("pretrained" or a fine-tuned .pt)
    from pace.sim.go1 import EXT_N, SCAN_N, SLIP_N

    blocks = [
        (48, 0.0),
        (SCAN_N if height_scan else 0, 10.0),
        (SLIP_N if slip_obs else 0, 10.0),
        (EXT_N if ext_obs else 0, 1.0),
    ]  # (inputs, scale of new ones) in input order
    want = sum(k for k, _ in blocks)
    have = int(pretrained.obs_mean.shape[0])
    if have < want:  # new inputs start with zero weights
        from pace.train.go1_policy import widen_actor

        scales = [v for k, v in blocks for _ in range(k)][have:]
        pretrained = widen_actor(pretrained, want - have, scales)
    rocks = (dict(per_m2=rocks_per_m2, max_height_m=rocks_max_m, cluster=rocks_cluster)
             if rocks_per_m2 > 0 else None)  # fmt: skip
    rng = np.random.default_rng(seed)
    train_patches = quincy_tiles(window, num_envs, patch_m, seed, max_p90_deg)
    eval_set = quincy_tiles(window, eval_patches, patch_m, seed + 999, max_p90_deg)
    specs = []
    for i in range(num_envs):
        u = rng.random()
        if routes_file and u < route_share:
            specs.append(dict(robot=robot, payload_layout=payload_layout,
                              routes_file=str(routes_file), payload_range=tuple(loads),
                              randomize=True, noise=True, random_yaw=False, start="west",
                              max_steps=1000, fall_upright=fall_upright,
                              height_scan=height_scan, stress=stress, ground=ground,
                              balance_weight=balance_weight, seed=seed + i,
                              slip_obs=slip_obs, reflex=reflex, ext_obs=ext_obs))  # fmt: skip
            continue
        flat = u < route_share + flat_share * (1 - route_share)
        specs.append(dict(robot=robot, payload_layout=payload_layout, window=str(window),
                          patch=None if flat else train_patches[i],
                          size_m=patch_m,
                          payload_range=tuple(loads), randomize=True, noise=True,
                          fall_upright=fall_upright, height_scan=height_scan,
                          rocks=None if flat or not rocks else {**rocks, "seed": seed + i},
                          stress=stress, balance_weight=balance_weight, seed=seed + i,
                          ground=ground, command=_forward(rng, forward_share),
                          slip_obs=slip_obs, reflex=reflex, ext_obs=ext_obs))  # fmt: skip
    env = Go1VecEnv(specs, workers, pretrained.obs_mean.numpy(), pretrained.obs_inv_std.numpy(),
                    seed)  # fmt: skip
    rows: list[dict] = []
    curve = out_dir / "curve.csv"
    with open(curve, "w", newline="") as f:
        csv.DictWriter(f, EVAL_FIELDS).writeheader()
    t0 = time.perf_counter()

    def record(it: int, ckpt: Path):
        evals = evaluate(ckpt, window, eval_set, eval_loads, patch_m, workers=workers,
                         robot=robot, payload_layout=payload_layout, height_scan=height_scan,
                         rocks=rocks, slip_obs=slip_obs, reflex=reflex,
                         ext_obs=ext_obs)  # fmt: skip
        if ground is not None:
            evals += evaluate(ckpt, window, eval_set, eval_loads, patch_m, workers=workers,
                              robot=robot, payload_layout=payload_layout,
                              height_scan=height_scan, rocks=rocks, ground=True,
                              slip_obs=slip_obs, reflex=reflex, ext_obs=ext_obs)  # fmt: skip
        new = [{"iteration": it, "env_steps": it * num_envs * steps_per_env, **r,
                "wall_s": round(time.perf_counter() - t0, 1)} for r in evals]  # fmt: skip
        rows.extend(new)
        with open(curve, "a", newline="") as f:
            csv.DictWriter(f, EVAL_FIELDS).writerows(new)
        parts = [f"{r['ground'] or 'clean'} {100 * r['load']:.0f}%: "
                 f"fell {100 * r['fell_frac']:.0f}% {r['distance_m']:.1f} m"
                 for r in new]  # fmt: skip
        echo(" | ".join(parts) + f"  (iteration {it})")

    try:
        from pace.train.go1_policy import save_actor

        pre = save_actor(pretrained, out_dir / "pretrained.pt", source=init)
        if not resume:
            record(0, pre)
        runner = OnPolicyRunner(
            env,
            ppo_config(steps_per_env, entropy, lr, init_std, actor_norm=scratch),
            log_dir=str(out_dir / "rsl_rl"),
            device="cpu",
        )
        actor = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.get_policy()
        if not scratch:
            load_pretrained_into(actor, pretrained)
        done = 0
        if resume:  # continue an interrupted run where its last rsl_rl checkpoint left off
            runner.load(resume)
            done = runner.current_learning_iteration - critic_warmup
            critic_warmup = 0
        if critic_warmup:  # train the fresh critic alone first
            for p in actor.parameters():
                p.requires_grad_(False)
            runner.learn(critic_warmup)
            for p in actor.parameters():
                p.requires_grad_(True)
        while done < iterations:
            n = min(eval_every - done % eval_every, iterations - done)
            runner.learn(n)
            done += n
            ckpt = export_actor(actor, pretrained, out_dir / "go1_finetuned.pt",
                                iteration=done, loads=list(loads))  # fmt: skip
            shutil.copy(ckpt, out_dir / f"go1_finetuned_it{done}.pt")  # keep every checkpoint
            record(done, ckpt)
    finally:
        env.close()
    return rows
