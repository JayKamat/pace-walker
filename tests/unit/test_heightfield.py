import numpy as np
import pytest

from pace.sim.heightfield import HEADINGS_DEG, HeightTile, oriented, refine, synth_tile


def test_synth_tile_has_the_requested_slope_and_roughness():
    t = synth_tile(slope_deg=10, size_m=8, cell_m=0.1)
    rise = t.height_at(2.0, 0.0) - t.height_at(0.0, 0.0)
    assert rise == pytest.approx(2.0 * np.tan(np.radians(10)))
    assert t.height_at(0.0, 2.0) == pytest.approx(t.height_at(0.0, 0.0))  # level across
    rough = synth_tile(roughness_m=0.02, size_m=8, cell_m=0.1, seed=3)
    assert rough.z.std() == pytest.approx(0.02)
    assert np.array_equal(rough.z, synth_tile(roughness_m=0.02, size_m=8, cell_m=0.1, seed=3).z)


def test_synth_steps_rise_by_step_height():
    t = synth_tile(step_m=0.05, size_m=8, cell_m=0.1)
    assert t.height_at(1.6, 0) - t.height_at(1.4, 0) == pytest.approx(0.05)


def test_oriented_turns_uphill_to_the_heading():
    t = synth_tile(slope_deg=10, size_m=8, cell_m=0.1)
    g = np.tan(np.radians(10))
    for heading in HEADINGS_DEG:
        o = oriented(t, heading)
        forward = o.height_at(1.0, 0.0) - o.height_at(0.0, 0.0)
        assert forward == pytest.approx(g * np.cos(np.radians(heading)), abs=1e-6)
    assert oriented(t, 0) is t


def test_height_at_is_bilinear_and_clamped():
    t = HeightTile("s", "t", np.array([[0.0, 1, 2, 3]] * 4), cell_m=1.0)
    assert t.size_m == 3.0 and t.half_m == 1.5
    assert t.height_at(0.0, 0.0) == pytest.approx(1.5)
    assert t.height_at(99.0, 0.0) == pytest.approx(3.0)


def test_refine_keeps_the_shape_on_a_finer_grid():
    t = synth_tile(slope_deg=5, size_m=8, cell_m=1.0)
    f = refine(t, cell_m=0.1)
    assert f.cell_m == 0.1 and f.size_m == pytest.approx(8.0)
    assert f.height_at(1.3, 0.4) == pytest.approx(t.height_at(1.3, 0.4))


def test_bad_tiles_are_rejected():
    with pytest.raises(ValueError):
        HeightTile("s", "t", np.zeros((4, 5)), 0.1)
    with pytest.raises(ValueError):
        HeightTile("s", "t", np.full((4, 4), np.nan), 0.1)
    with pytest.raises(ValueError):
        HeightTile("s", "t", np.zeros((4, 4)), 0.0)
    with pytest.raises(ValueError):
        synth_tile(slope_deg=-1)
