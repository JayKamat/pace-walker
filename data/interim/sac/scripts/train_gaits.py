"""Train SAC on top of each base gait, side by side. Run from this folder:
uv run python train_gaits.py [steps]   -> runs/gaits_<steps>/<gait>_seed<n>/{curve.csv,checkpoint.pt}"""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

LOADS = [0.0, 0.2, 0.4]


def job(args):
    gait, seed, steps, out = args
    import pace.train.sac as sac
    from gaits import GaitEnv

    sac.LoadEnv = partial(GaitEnv, gait=gait)  # same training loop, gait generator underneath
    sac.train_sac(out, loads=LOADS, eval_loads=LOADS, seed=seed, steps=steps,
                  eval_every=10_000, eval_episodes=3)
    return out


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
    root = Path(__file__).resolve().parents[4] / "runs" / f"gaits_{steps}"
    jobs = [(g, s, steps, str(root / f"{g}_seed{s}")) for g in ("trot", "walk", "pace") for s in (0, 1)]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        for out in pool.map(job, jobs):
            print("done", out, flush=True)
