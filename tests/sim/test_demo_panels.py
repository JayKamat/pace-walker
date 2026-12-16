"""Demo panels walk exactly like the batch route runs behind the slides."""

import numpy as np
import pytest

from pace.demo import LeaperPanel, Run, WalkerPanel
from pace.play import follow_route_go1, quincy_window_path

pytestmark = pytest.mark.sim


@pytest.fixture(autouse=True)
def needs_quincy():
    if not quincy_window_path().exists():
        pytest.skip("Quincy lidar window not downloaded")


GO1 = Run("Go1", "go1", "", route_file=None, policy="pretrained", load_frac=0.2, seed=3)


def test_walker_panel_matches_the_batch_route_run():
    steps = 400
    row = follow_route_go1("A", "least_cost", 0.2, 3, "pretrained", max_steps=steps)
    p = WalkerPanel(GO1)
    try:
        for _ in range(steps):
            p.step()
        assert (p.falls, p.stalls) == (row["falls"], row["stalls"])
        assert round(p.walked_m, 1) == row["walked_m"]
    finally:
        p.close()


def test_walker_panel_replays_the_same_run():
    p = WalkerPanel(GO1)
    try:
        for _ in range(50):
            p.step()
        first = p.data.qpos.copy()
        p.restart(GO1.seed)
        for _ in range(50):
            p.step()
        assert np.allclose(p.data.qpos, first)
    finally:
        p.close()


def test_leaper_panel_walks_and_restarts():
    p = LeaperPanel(Run("Leaper", "leaper", "", route_file=None, load_frac=0.4, seed=0))
    try:
        for _ in range(40):
            p.step()
        assert p.k == 40 and p.data.qpos[0] > 0
        p.restart(1)
        assert p.k == 0 and p.falls == 0
    finally:
        p.close()


def test_lineup_panels_walk_and_stand():
    from pathlib import Path

    from pace.demo import GO1_WALKER, LINEUP, BotPanel

    if not Path(GO1_WALKER).exists():
        pytest.skip("fine-tuned Go1 walker checkpoint not on this machine (runs/ is local)")
    missing = [b.model_xml for b in LINEUP if b.model_xml and not Path(b.model_xml).exists()]
    if missing:
        pytest.skip("lineup robots not fetched from Menagerie (see README, Watch it)")

    walker = BotPanel(next(b for b in LINEUP if b.robot == "go1"))
    still = BotPanel(next(b for b in LINEUP if b.kind == "static"))
    try:
        start = walker.data.qpos[0]
        pose = still.data.qpos.copy()
        for _ in range(100):
            walker.step()
            still.step()
        assert walker.data.qpos[0] > start + 0.5
        assert np.array_equal(still.data.qpos, pose)
    finally:
        walker.close()
        still.close()


def test_coarse_ground_leaves_the_physics_grid_untouched():
    from pace.demo import coarse_ground

    p = WalkerPanel(GO1)
    try:
        m = p.model
        before = m.hfield_data.copy()
        rows = int(m.hfield_nrow[0])
        with coarse_ground(m):
            assert int(m.hfield_nrow[0]) == (rows - 1) // 4 + 1
        assert int(m.hfield_nrow[0]) == rows
        assert np.array_equal(m.hfield_data, before)
    finally:
        p.close()
