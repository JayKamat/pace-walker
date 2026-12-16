"""40 held-out Quincy patches: the Go1-XL at 0 / 25 / 50 / 75 kg, before and after training.
uv run python eval_xl.py <before.pt> <after.pt> <out.csv>"""
import sys

import pandas as pd

from pace.play import fetch_quincy_window
from pace.train.go1_ppo import evaluate, quincy_tiles

if __name__ == "__main__":
    before, after, out = sys.argv[1:4]
    W = fetch_quincy_window()
    P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    kg = (0, 25, 50, 75)
    L = tuple(k / 52.2 for k in kg)
    rows = []
    for name, c in (("before", before), ("after", after)):
        for k, r in zip(kg, evaluate(c, W, P, L, 20.0, workers=14, robot="go1_xl")):
            rows.append({"policy": name, "payload_kg": k, **r})
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df.pivot(index="payload_kg", columns="policy", values=["fell_frac", "distance_m", "speed_mps"]).round(2).to_string())
