"""Heavy-lift Go1 (go1_hl): 40 held-out Quincy patches at 0-100 kg for one or more walkers.
uv run python eval_hl.py <out.csv> <name=policy.pt> ..."""
import sys

import pandas as pd

from pace.play import fetch_quincy_window
from pace.train.go1_ppo import evaluate, quincy_tiles

if __name__ == "__main__":
    out, pols = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    W = fetch_quincy_window()
    P = quincy_tiles(W, 40, 20.0, seed=4242, max_p90_deg=30.0)
    kg = (0, 25, 50, 75, 100)
    rows = []
    for name, c in pols:
        for k, r in zip(kg, evaluate(c, W, P, tuple(x / 85.5 for x in kg), 20.0, workers=14, robot="go1_hl")):
            rows.append({"policy": name, "payload_kg": k, **r})
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df.pivot(index="payload_kg", columns="policy", values=["fell_frac", "distance_m"]).round(2).to_string())
