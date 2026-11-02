import math

import pytest

from pace.core.geometry import quat_to_rpy, wrap_angle, yaw_of
from pace.play import steer_command


def test_steer_command_sign_and_limit():
    assert steer_command(0.0, 0.0) == 0.0
    assert steer_command(0.2, 0.0) == pytest.approx(0.24)  # target to the left -> s > 0
    assert steer_command(-0.2, 0.0) == pytest.approx(-0.24)
    assert steer_command(math.pi / 2, 0.0) == 0.7  # clipped
    # error wraps the short way round: from +170 deg to -170 deg is a 20 deg left turn
    assert steer_command(math.radians(-170), math.radians(170)) > 0
    assert wrap_angle(3 * math.pi) == pytest.approx(-math.pi)


def test_yaw_and_rpy_of_a_quarter_turn():
    q = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))  # +90 deg about z
    assert yaw_of(q) == pytest.approx(math.pi / 2)
    roll, pitch, yaw = quat_to_rpy(q)
    assert (roll, pitch) == pytest.approx((0.0, 0.0)) and yaw == pytest.approx(math.pi / 2)
