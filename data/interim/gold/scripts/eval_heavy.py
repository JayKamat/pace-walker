"""Held-out Quincy patches (40) at 0 / 50 / 100 / 150 % load: before vs after heavy-load training.
uv run python eval_heavy.py <before.pt> <after.pt> <out.csv>"""
import sys

import pandas as pd

from pace.play import fetch_quincy_window
from pace.train.go1_ppo import evaluate, quincy_tiles

if __name__ == "__main__":
    before, after, out = sys.argv[1:4]
    W = fetch_quincy_window()
    P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    rows = [{"policy": n, **r} for n, c in (("before", before), ("after", after))
            for r in evaluate(c, W, P, (0.0, 0.5, 1.0, 1.5), 20.0, workers=14)]
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df.pivot(index="load", columns="policy", values=["fell_frac", "distance_m"]).round(2))
