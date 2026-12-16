import numpy as np
import pytest

from pace.sim.heightfield import (
    HEADINGS_DEG,
    HeightTile,
    grid_patch,
    oriented,
    refine,
    synth_tile,
)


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


def test_grid_patch_flips_north_up_and_scales_all_three_axes():
    # a 1 m grid as read from a GeoTIFF (row 0 = north) rising 0.1 m per meter northwards
    rows = np.arange(40)[:, None]
    z = 100.0 - 0.1 * rows + 0.0 * np.arange(40)[None, :]
    t = grid_patch(z, 1.0, row=5, col=5, size_m=20.0, scale=0.5, fine_cell_m=0.1)
    assert t.site == "real" and t.size_m == pytest.approx(10.0)
    assert t.z.min() == pytest.approx(0.0)
    assert t.z.max() == pytest.approx(1.0)  # 20 m x 0.1 rise x 0.5 scale
    assert t.height_at(0.0, 5.0) > t.height_at(0.0, -5.0)  # north (+y) is uphill
    slope = (t.height_at(0.0, 2.0) - t.height_at(0.0, -2.0)) / 4.0
    assert slope == pytest.approx(0.1)  # scaling keeps the slope


def test_grid_patch_outside_the_grid_is_rejected():
    with pytest.raises(ValueError):
        grid_patch(np.zeros((10, 10)), 1.0, row=5, col=0, size_m=8.0)


def test_rocks_add_bounded_bumps_and_image_has_one_pixel_per_cell():
    import numpy as np

    from pace.sim.heightfield import HeightTile, add_rocks, terrain_image

    flat = HeightTile("t", "flat", np.zeros((101, 101)), 0.05)
    rocky = add_rocks(flat, per_m2=2.0, max_height_m=0.1, seed=3)
    assert rocky.z.shape == flat.z.shape and 0.0 < rocky.z.max() <= 0.2 and rocky.z.min() >= 0
    assert add_rocks(flat, seed=3).z.tolist() == add_rocks(flat, seed=3).z.tolist()
    img = terrain_image(rocky)
    assert img.shape == (101, 101, 3) and img.dtype == np.uint8


def test_clustered_rocks_gather_and_repeat_with_the_seed():
    import numpy as np

    from pace.sim.heightfield import HeightTile, add_rocks

    flat = HeightTile("t", "flat", np.zeros((41, 41)), 0.5)
    a = add_rocks(flat, per_m2=0.3, max_height_m=0.15, cluster=8, seed=3)
    b = add_rocks(flat, per_m2=0.3, max_height_m=0.15, cluster=8, seed=3)
    even = add_rocks(flat, per_m2=0.3, max_height_m=0.15, seed=3)
    assert np.array_equal(a.z, b.z) and a.z.max() <= 0.3
    bumpy = lambda t: (t.z > 0.02).mean()  # noqa: E731
    assert bumpy(a) < bumpy(even)  # clusters overlap, so less ground is covered
