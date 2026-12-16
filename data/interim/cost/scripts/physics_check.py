"""Is the 75 kg fall a physics-simulation artefact? Re-walk job A with different physics settings.
Settings: base (Playground's: 4 ms step, pyramidal cone, Newton solver with 1 iteration), iters
(100 solver iterations, MuJoCo's default), dt2 (2 ms step), iters_dt2 (both), elliptic (elliptic
friction cone + 100 iterations), fullcol (trunk and legs collide with the ground, not only feet). uv run python physics_check.py <setting[@kg],...> <n> <out.csv> [first_seed]"""
import sys

import numpy as np
import pandas as pd

W = "runs/20261115_113954_go1_finetune/go1_finetuned.pt"
_ORIG = {}  # each worker runs many jobs: undo the previous job's patches first


def job(args):
    setting, seed = args
    kg = 75.0
    if "@" in setting:  # e.g. iters@50 = 50 kg
        setting, kg = setting.split("@")[0], float(setting.split("@")[1])
    import mujoco

    import pace.sim.go1 as go1
    from pace.play import follow_route_go1

    if not _ORIG:
        _ORIG.update(dt=go1.SIM_DT, build=go1.build_model)
    go1.SIM_DT, go1.build_model = _ORIG["dt"], _ORIG["build"]
    if "dt2" in setting:
        go1.SIM_DT = 0.002
    orig = _ORIG["build"]

    def patched(*a, **k):
        m = orig(*a, **k)
        if "iters" in setting:  # MuJoCo's default solver effort (Playground uses 1 iteration)
            m.opt.iterations, m.opt.ls_iterations = 100, 50
        if setting == "elliptic":
            m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            m.opt.iterations, m.opt.ls_iterations = 100, 50
        if setting == "fullcol":  # legs and trunk touch the ground too (not only the feet)
            for g in range(m.ngeom):
                body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
                if m.geom_bodyid[g] != 0 and m.geom_group[g] == 3 and body != "payload":
                    m.geom_conaffinity[g] = 1
        return m

    go1.build_model = patched
    xy = np.load("data/interim/cost/candidates.npz")["xy_least_cost"]
    r = follow_route_go1("A", "least_cost", kg / 85.5, seed, W, 300_000, None, "go1_hl", "panniers", True,
                         0.8, xy, {"motor_rated_nm": 174.0})
    r["setting"] = setting if kg == 75 else f"{setting}@{kg:g}"
    return r


if __name__ == "__main__":
    from pace.parallel import map_jobs

    settings, n, out = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3]
    s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rows = map_jobs(job, [(s, i) for s in settings for i in range(s0, s0 + n)], 14)
    d = pd.DataFrame(rows); d["clean"] = (d.falls == 0) & (d.stalls == 0)
    d.to_csv(out, index=False)
    print(d.groupby("setting", sort=False).agg(runs=("seed", "size"), clean=("clean", "sum"), falls=("falls", "sum"),
          time_min=("time_min", "mean")).to_string())
