"""Balance measures: polygon margin, convex hull, capture point (no MuJoCo)."""

import numpy as np
import pytest

from pace.sim.balance import capture_point, convex_hull, polygon_margin

SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


def test_margin_is_positive_inside_and_negative_outside():
    assert polygon_margin([0.5, 0.5], SQUARE) == pytest.approx(0.5)
    assert polygon_margin([0.9, 0.5], SQUARE) == pytest.approx(0.1)
    assert polygon_margin([1.5, 0.5], SQUARE) == pytest.approx(-0.5)
    assert polygon_margin([2.0, 2.0], SQUARE) == pytest.approx(-np.sqrt(2))


def test_margin_does_not_depend_on_winding():
    assert polygon_margin([0.2, 0.5], SQUARE[::-1]) == pytest.approx(0.2)


def test_margin_with_two_or_one_points_is_minus_the_distance():
    assert polygon_margin([0.5, 1.0], SQUARE[:2]) == pytest.approx(-1.0)
    assert polygon_margin([3.0, 4.0], SQUARE[:1]) == pytest.approx(-5.0)


def test_convex_hull_drops_inner_points():
    pts = np.vstack([SQUARE, [[0.5, 0.5], [0.2, 0.8]]])
    hull = convex_hull(pts)
    assert len(hull) == 4
    assert {tuple(p) for p in hull} == {tuple(p) for p in SQUARE}


def test_capture_point_leads_the_com_by_v_over_omega():
    cp, omega = capture_point([0.0, 0.0, 0.981], [1.0, 0.0, 0.0], 0.0)
    assert omega == pytest.approx(np.sqrt(10.0))
    assert cp == pytest.approx([1.0 / np.sqrt(10.0), 0.0])
    still, _ = capture_point([0.3, 0.2, 0.5], [0, 0, 0], 0.0)
    assert still == pytest.approx([0.3, 0.2])
