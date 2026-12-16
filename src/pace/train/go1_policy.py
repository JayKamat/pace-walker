"""The Go1 walking policy as a PyTorch network, starting from Playground's PPO-trained ONNX file.

Concept: a policy trained elsewhere can be *fine-tuned* only if we hold its weights in a
trainable form. Playground ships its Go1 policy as ONNX (for running, not training). The
network is small and plain: normalise the 48 observations, three hidden layers (512, 256,
128) with swish activations, then 24 outputs, of which the first 12 (through tanh) are the
actions and the other 12 set the exploration noise during training. ``from_onnx`` copies those
weights exactly into ``Go1Actor``, which PPO can then keep training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HIDDEN = (512, 256, 128)


def _torch():
    import torch

    return torch


def actor_class():
    torch = _torch()
    nn = torch.nn

    class Go1Actor(nn.Module):
        def __init__(self, obs_dim: int = 48, act_dim: int = 12, hidden=HIDDEN):
            super().__init__()
            self.register_buffer("obs_mean", torch.zeros(obs_dim))
            self.register_buffer("obs_inv_std", torch.ones(obs_dim))
            dims = (obs_dim, *hidden)
            self.hidden = nn.ModuleList(
                nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:], strict=True)
            )
            self.out = nn.Linear(hidden[-1], 2 * act_dim)
            self.act_dim = act_dim

        def forward(self, obs):
            x = (obs - self.obs_mean) * self.obs_inv_std
            for layer in self.hidden:
                x = nn.functional.silu(layer(x))  # swish: x * sigmoid(x)
            return self.out(x)

        def act(self, obs):
            """Deterministic action in [-1, 1] (what the ONNX file outputs)."""
            return torch.tanh(self.forward(obs)[..., : self.act_dim])

    return Go1Actor


def from_onnx(path):
    """``Go1Actor`` with the weights of Playground's ONNX policy (checked to match it)."""
    import onnx
    from onnx import numpy_helper

    torch = _torch()
    g = onnx.load(str(path)).graph
    w = {t.name: numpy_helper.to_array(t).copy() for t in g.initializer}
    find = lambda key: next(v for k, v in w.items() if key in k)  # noqa: E731
    actor = actor_class()()
    with torch.no_grad():
        actor.obs_mean.copy_(torch.as_tensor(find("mlp_1/sub/")))
        actor.obs_inv_std.copy_(torch.as_tensor(find("truediv_recip")))
        layers = [*actor.hidden, actor.out]
        for i, layer in enumerate(layers):
            layer.weight.copy_(torch.as_tensor(find(f"hidden_{i}_1/Cast")).T)
            layer.bias.copy_(torch.as_tensor(find(f"hidden_{i}_1/BiasAdd")))
    return actor


def load_actor(setting: str = "pretrained"):
    """``"pretrained"`` = Playground's ONNX policy; otherwise a ``.pt`` file saved by
    ``save_actor`` (e.g. our fine-tuned policy)."""
    if setting in ("", "pretrained"):
        from pace.sim.go1 import pretrained_onnx

        return from_onnx(pretrained_onnx())
    torch = _torch()
    ckpt = torch.load(Path(setting), map_location="cpu", weights_only=True)
    actor = actor_class()(obs_dim=int(ckpt["actor"]["obs_mean"].shape[0]))
    actor.load_state_dict(ckpt["actor"])
    return actor


def widen_actor(actor, extra: int, extra_inv_std=10.0):
    """The same actor with ``extra`` more inputs (e.g. a lidar height scan) whose first-layer
    weights start at zero, so it acts exactly as before until training uses them. The new
    inputs are normalised as (x - 0) * ``extra_inv_std`` (one number, or one per input)."""
    torch = _torch()
    wide = actor_class()(obs_dim=actor.obs_mean.shape[0] + extra)
    with torch.no_grad():
        n = actor.obs_mean.shape[0]
        wide.obs_mean[:n] = actor.obs_mean
        wide.obs_inv_std[:n] = actor.obs_inv_std
        wide.obs_inv_std[n:] = torch.as_tensor(extra_inv_std, dtype=wide.obs_inv_std.dtype)
        first, src = wide.hidden[0], actor.hidden[0]
        first.weight.zero_()
        first.weight[:, :n] = src.weight
        first.bias.copy_(src.bias)
        rest = zip([*wide.hidden[1:], wide.out], [*actor.hidden[1:], actor.out], strict=True)
        for dst, s in rest:
            dst.load_state_dict(s.state_dict())
    return wide


def save_actor(actor, path, **meta) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _torch().save({"actor": actor.state_dict(), **meta}, path)
    return path


class Go1Walker:
    """A Go1 policy behind the ``Walker`` interface: reads the env's observation, returns
    its action. Steer it with ``env.unwrapped.set_command(...)``."""

    name = "go1_ppo"

    def __init__(self, env, setting: str = "pretrained"):
        self.env = env.unwrapped
        self.setting = setting or "pretrained"
        self.actor = load_actor(self.setting).eval()
        self._torch = _torch()

    def reset(self) -> None:
        pass

    def act(self) -> np.ndarray:
        obs = self._torch.as_tensor(self.env.observation()).unsqueeze(0)
        with self._torch.no_grad():
            return self.actor.act(obs)[0].numpy()

    def advance(self) -> None:
        pass

    def settings(self) -> dict:
        return {"policy": self.setting}
