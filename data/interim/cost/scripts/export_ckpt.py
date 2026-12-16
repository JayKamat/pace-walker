"""Export one rsl_rl checkpoint of a go1_finetune run as a go1_ppo walker (.pt).
uv run python export_ckpt.py <run_dir> <model_N.pt> <out.pt>"""
import sys

import torch

from pace.train.go1_policy import load_actor, save_actor

run, model, out = sys.argv[1:4]
actor = load_actor(f"{run}/pretrained.pt")
sd = torch.load(f"{run}/rsl_rl/{model}", map_location="cpu", weights_only=False)["actor_state_dict"]
lin = [k[:-7] for k in sd if k.endswith(".weight")]  # mlp.0, mlp.2, mlp.4, mlp.6
with torch.no_grad():
    for dst, k in zip([*actor.hidden], lin[:-1], strict=True):
        dst.weight.copy_(sd[k + ".weight"]); dst.bias.copy_(sd[k + ".bias"])
    actor.out.weight[:12].copy_(sd[lin[-1] + ".weight"]); actor.out.bias[:12].copy_(sd[lin[-1] + ".bias"])
save_actor(actor, out, source=f"{run}/rsl_rl/{model}")
print("saved", out)
