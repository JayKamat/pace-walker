"""40 held-out Quincy patches at 0-200 % load: stock-knee heavy walker vs Go2-knee walker.
uv run python eval_knee.py <stock_knee.pt> <go2_knee.pt> <out.csv>"""
import sys

import pandas as pd

from pace.play import fetch_quincy_window
from pace.train.go1_ppo import evaluate, quincy_tiles

if __name__ == "__main__":
    a, b, out = sys.argv[1:4]
    W = fetch_quincy_window()
    P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    L = (0.0, 0.5, 1.0, 1.5, 2.0)
    rows = [{"version": "Go1 knees (35.6 N·m), heavy-trained", **r} for r in evaluate(a, W, P, L, 20.0, workers=14, robot="go1")]
    rows += [{"version": "Go2 knees (45.4 N·m), heavy-trained", **r} for r in evaluate(b, W, P, L, 20.0, workers=14, robot="go1_go2knee")]
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df.pivot(index="load", columns="version", values=["fell_frac", "distance_m"]).round(2).to_string())
