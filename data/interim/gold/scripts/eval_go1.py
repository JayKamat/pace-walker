"""Before/after on held-out Quincy patches: walk forward 0.8 m/s for 20 s from each patch's
west edge at 0 / 20 / 40 % load. uv run python eval_go1.py <run dir> [patches] [workers]"""
import sys
from pathlib import Path

import pandas as pd

from pace.play import fetch_quincy_window
from pace.train.go1_ppo import evaluate, quincy_tiles

W = fetch_quincy_window()

if __name__ == "__main__":
    run = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    patches = quincy_tiles(W, n, 20.0, seed=4242, max_p90_deg=30.0)  # not used in training
    rows = []
    for name, ckpt in (("pretrained", run / "pretrained.pt"), ("fine-tuned", run / "go1_finetuned.pt")):
        for r in evaluate(ckpt, W, patches, (0.0, 0.2, 0.4), 20.0, workers=workers):
            rows.append({"policy": name, **r})
    df = pd.DataFrame(rows)
    df.to_csv(run / "eval_heldout.csv", index=False)
    print(df.round(3).to_string(index=False))
