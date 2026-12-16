"""Ground adaptation module (pace.train.adapt): shapes, history padding, fitting."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
EXT_N = pytest.importorskip("pace.sim.go1").EXT_N  # needs the sim extra (gymnasium)

from pace.train import adapt  # noqa: E402


def _walks(n, T=120, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        fact = rng.uniform(-1, 1)  # a ground fact the walk's sensing shows (with noise)
        x = rng.normal(size=(T, adapt.PROPRIO)).astype(np.float32)
        x[:, 0] = fact + 0.3 * rng.normal(size=T)
        y = np.full((T, EXT_N), fact, np.float32)
        out.append((x, y))
    return out


def test_net_maps_history_to_facts():
    net = adapt.adapt_net(EXT_N)
    y = net(torch.zeros(3, adapt.HISTORY, adapt.PROPRIO))
    assert tuple(y.shape) == (3, EXT_N)


def test_batch_pads_the_start_with_the_first_frame():
    walks = _walks(1, T=10)
    xb, yb = adapt._batch(walks, [(0, 2)], np.zeros(adapt.PROPRIO), np.ones(adapt.PROPRIO))
    x = walks[0][0]
    assert np.allclose(xb[0, : adapt.HISTORY - 2], x[0])
    assert np.allclose(xb[0, -1], x[2])
    assert np.allclose(yb[0], walks[0][1][2])


def test_fit_learns_a_visible_fact_and_adapter_runs(tmp_path):
    torch.set_num_threads(1)
    test = _walks(12, T=40, seed=1)
    d = adapt.fit(_walks(60, T=40), test, epochs=6, batch=32, echo=lambda *_: None)
    path = adapt.save(d, tmp_path / "m.pt")
    ad = adapt.Adapter(path)
    est, true = [], []
    for x, y in test:  # run the module along each walk, as next to a walker
        ad.reset()
        for row in x:
            e = ad.push(np.concatenate([row, np.zeros(40)]))  # extra inputs are ignored
        est.append(e[0])
        true.append(y[-1, 0])
    assert est[0].shape == () and np.corrcoef(est, true)[0, 1] > 0.8
