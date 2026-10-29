import numpy as np
import pytest

from pace.terrain.features import slope_deg


def test_flat_ground_has_zero_slope():
    assert np.allclose(slope_deg(np.zeros((5, 5)), cell_m=1.0), 0.0)


def test_45_degree_ramp():
    z = np.tile(np.arange(6, dtype=float), (6, 1))  # rises 1 m per 1 m cell
    assert np.allclose(slope_deg(z, cell_m=1.0), 45.0)


def test_rejects_1d_input():
    with pytest.raises(ValueError):
        slope_deg(np.zeros(5), cell_m=1.0)
