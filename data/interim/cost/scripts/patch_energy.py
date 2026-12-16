"""Energy per Quincy patch type for the HYPOTHETICAL heavy-lift Go1 (lidar walker), SIMULATION ONLY.

Each run walks forward at a commanded speed across a 20 m lidar patch (4 headings by rotating the patch),
with or without made-up rocks, at several loads. Every 0.5 s it logs where the robot is, the
ground height and the running energy by part (power_model.PowerModel, no regen and regen).

uv run python data/interim/cost/scripts/patch_energy.py <out_prefix> <n_patches> [kgs] [workers] [speeds]
-> <out>_runs.csv (one row per run) and <out>_samples.parquet (0.5 s samples)."""

import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "data/interim/cost/scripts")
from power_model import PARTS, PowerModel  # noqa: E402

POLICY = "runs/20261116_001412_go1_finetune/go1_lidar_best.pt"
ROCKS = {"none": None,
         "rocks15": dict(per_m2=0.3, max_height_m=0.15, cluster=6),
         "rocks20": dict(per_m2=0.5, max_height_m=0.2, cluster=6)}  # fmt: skip
SAMPLE_EVERY = 25  # control steps (0.5 s)


def tile_features(z: np.ndarray, cell: float) -> dict:
    """Walking strip (4 m wide, along +x through the centre): grade, slope, roughness."""
    n = z.shape[0]
    mid, half = n // 2, int(round(2.0 / cell))
    s = z[mid - half : mid + half + 1, :]
    gy, gx = np.gradient(z, cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))[mid - half : mid + half + 1, :]
    xs = np.arange(n) * cell
    a, b = np.polyfit(np.tile(xs, s.shape[0]), s.ravel(), 1)
    resid = s - (a * xs + b)
    return {"grade": float(a), "slope_mean_deg": float(slope.mean()),
            "slope_p90_deg": float(np.percentile(slope, 90)),
            "rough_m": float(resid.std())}  # fmt: skip


def run(job):
    import torch

    from pace.registry import GO1_HL_SCALE, HL_COOL_RATED_NM, X15_PEAK_NM
    from pace.sim.go1 import FALL_UPRIGHT, Go1Env
    from pace.sim.heightfield import HeightTile, add_rocks, grid_patch
    from pace.train.go1_policy import load_actor

    torch.set_num_threads(1)
    run_id, window, patch, k, rocks, kg, seed, v = job
    d = np.load(window)
    t = grid_patch(d["z"], float(d["cell_m"]), *patch, 20.0, site="quincy")
    t = HeightTile(site=t.site, tile_id=f"{t.tile_id}_r{k}", z=np.rot90(t.z, k).copy(), cell_m=t.cell_m)
    feats = tile_features(t.z, t.cell_m)
    if ROCKS[rocks]:
        t = add_rocks(t, **ROCKS[rocks], seed=7000 + run_id % 997)
    env = Go1Env(scale=GO1_HL_SCALE, motor_peak_nm=X15_PEAK_NM, motor_rated_nm=HL_COOL_RATED_NM,
                 payload_layout="panniers", terrain=t, payload_frac=kg / 85.5,
                 command=(v, 0.0, 0.0), randomize=False, noise=True, random_yaw=False,
                 start="west", max_steps=int(1.6 * 18.0 / v / 0.02), visual=False, fall_upright=FALL_UPRIGHT,
                 height_scan=True)  # fmt: skip
    actor = load_actor(POLICY).eval()
    models = {"": PowerModel(), "regen_": PowerModel(regen=True)}
    env.reset(seed=seed)
    acc = dict.fromkeys(PARTS, 0.0) | {"regen_electric": 0.0}
    samples, fell, steps, peak = [], False, 0, 0.0
    t0 = time.time()

    def sample():
        x, y = (float(v) for v in env.data.qpos[:2])
        samples.append({"run_id": run_id, "t": steps * env.dt, "x": x, "y": y,
                        "gz": env.ground_z(x, y), **{f"E_{p}": v for p, v in acc.items()}})  # fmt: skip

    sample()
    while True:
        with torch.no_grad():
            a = actor.act(torch.as_tensor(env.observation()).unsqueeze(0))[0].numpy()
        _, _, term, trunc, _ = env.step(a)
        steps += 1
        tau, w = env.data.actuator_force[:12], env.data.qvel[env.vj][:12]
        p = models[""].parts(tau, w)
        for q in PARTS:
            acc[q] += p[q] * env.dt
        acc["regen_electric"] += models["regen_"].parts(tau, w)["electric"] * env.dt
        peak = max(peak, float(np.sqrt(env.heat.max())))
        if steps % SAMPLE_EVERY == 0:
            sample()
        if term or trunc:
            fell = bool(term)
            break
    sample()
    dist = float(env.data.qpos[0])
    env.close()
    row = {"run_id": run_id, "patch_r": patch[0], "patch_c": patch[1], "rot": k, "rocks": rocks,
           "payload_kg": kg, "speed_cmd": v, "seed": seed, "fell": fell, "stalled": (not fell) and dist < 9.0, "dist_m": dist, "time_s": steps * env.dt,
           "peak_rms_nm": peak, "wall_s": time.time() - t0, **feats,
           **{f"E_{p}": v for p, v in acc.items()}}  # fmt: skip
    return row, samples


if __name__ == "__main__":
    from pace.parallel import map_jobs
    from pace.play import fetch_quincy_window
    from pace.train.go1_ppo import quincy_tiles

    out, n = sys.argv[1], int(sys.argv[2])
    kgs = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "0,45,90").split(",")]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    speeds = [float(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "0.8").split(",")]
    W = str(fetch_quincy_window())
    patches = quincy_tiles(W, n, 20.0, seed=5130, max_p90_deg=30.0)
    jobs = []
    for i, p in enumerate(patches):
        for k in range(4):
            for rocks in ROCKS:
                for kg in kgs:
                    for v in speeds:
                        jobs.append((len(jobs), W, p, k, rocks, kg, 100 + len(jobs), v))
    print(f"{len(jobs)} runs on {workers} workers", flush=True)
    t0 = time.time()
    res = map_jobs(run, jobs, workers)
    runs = pd.DataFrame([r for r, _ in res])
    samp = pd.DataFrame([s for _, ss in res for s in ss])
    runs.to_csv(out + "_runs.csv", index=False)
    samp.to_parquet(out + "_samples.parquet", index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min; fell {runs.fell.mean():.3f}", flush=True)
