"""Chaos events, clustering, tracking and the avoiding planner (no MuJoCo)."""

import math

import numpy as np

from pace.sim.chaos import (
    KIND,
    Avoider,
    Track,
    Tracker,
    bubble_m,
    clusters,
    draw_events,
    footprint_m,
    payload_factor,
)


def test_events_follow_the_density_and_stay_on_the_route():
    rng = np.random.default_rng(0)
    ev = draw_events(rng, 1000.0, 1.0)
    assert 80 < len(ev) < 120  # about one per 10 m
    assert all(8.0 <= e.s_m <= 992.0 for e in ev)
    assert draw_events(rng, 1000.0, 0.0) == []
    moving = [e for e in ev if KIND[e.kind].moving]
    assert moving and all(e.speed > 0 for e in moving)


def test_footprints():
    assert footprint_m(KIND["boulder"], 0.5) == 0.5
    assert math.isclose(footprint_m(KIND["cart"], (0.3, 0.4, 0.2)), 0.5)


def test_clusters_split_points_by_gap():
    a = np.array([[0, 0], [0.2, 0], [0.4, 0.1]])
    b = a + [5, 0]
    out = clusters(np.vstack([a, b]))
    assert sorted(len(c) for c in out) == [3, 3]
    assert clusters(np.zeros((0, 2))) == []


def test_tracker_estimates_velocity_of_a_crossing_obstacle():
    tr = Tracker()
    for k in range(20):
        t = 0.1 * k
        centre = np.array([5.0, -2.0 + 1.2 * t])
        pts = centre + np.array([[-0.2, 0], [0, -0.2], [0.2, 0], [0, 0.2]])
        tracks = tr.update(np.column_stack([pts, np.ones(4)]), (0.0, 0.0), t)
    assert len(tracks) == 1
    np.testing.assert_allclose(tracks[0].vel, [0.0, 1.2], atol=0.15)
    assert tracks[0].moving


def test_avoider_goes_straight_when_clear_and_turns_for_an_obstacle_ahead():
    av = Avoider(0.45)
    nominal = np.array([0.8, 0.0, 0.0])
    cmd = av.command((0, 0), 0.0, (3.0, 0.0), [], nominal)
    np.testing.assert_allclose(cmd, nominal)
    rock = Track(0, np.array([2.5, 0.0]), np.zeros(2), 0.4, hits=5)
    cmd = av.command((0, 0), 0.0, (4.0, 0.0), [rock], nominal)
    assert not np.allclose(cmd, nominal)
    assert av.min_clear > 0


def test_prediction_dodges_where_a_crosser_will_be():
    """A walker coming from the left: the predicting planner does not walk into its path."""
    crosser = Track(0, np.array([2.4, 2.4]), np.array([0.0, -1.2]), 0.3, hits=5)
    blind_to_motion = Avoider(0.45, predict=False)
    predicting = Avoider(0.45, predict=True)
    nominal = np.array([0.8, 0.0, 0.0])
    a = blind_to_motion.command((0, 0), 0.0, (3.0, 0.0), [crosser], nominal)
    b = predicting.command((0, 0), 0.0, (3.0, 0.0), [crosser], nominal)
    np.testing.assert_allclose(a, nominal)  # it is 2.4 m to the side right now
    assert not np.allclose(b, nominal)


def test_heavier_load_prices_hits_higher_and_widens_the_bubble():
    assert payload_factor(85.5, 0.0) == 1.0
    assert math.isclose(payload_factor(85.5, 110.0), 195.5 / 85.5)
    assert bubble_m(payload_factor(85.5, 110.0)) > bubble_m(1.0) > 0


def test_ground_price_steers_detours_off_steep_ground():
    steep_left = lambda p: np.where(p[:, 1] > 0.3, 50.0, 0.0)  # noqa: E731
    steep_right = lambda p: np.where(p[:, 1] < -0.3, 50.0, 0.0)  # noqa: E731
    rock = Track(0, np.array([2.5, 0.0]), np.zeros(2), 0.4, hits=5)
    go = np.array([0.8, 0.0, 0.0])
    left = Avoider(0.45, ground_price=steep_left).command((0, 0), 0.0, (4.0, 0.0), [rock], go)
    right = Avoider(0.45, ground_price=steep_right).command((0, 0), 0.0, (4.0, 0.0), [rock], go)
    assert left[2] < 0 < right[2]  # turns away from the steep side


def test_showcase_has_every_kind_in_route_order():
    from pace.sim.chaos import KINDS, showcase_events

    ev = showcase_events()
    assert {e.kind for e in ev} == {k.name for k in KINDS}
    assert [e.s_m for e in ev] == sorted(e.s_m for e in ev)
