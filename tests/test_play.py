import math

import pytest

from pace.play import steer_command, wrap_angle


def test_steer_command_sign_and_limit():
    assert steer_command(0.0, 0.0) == 0.0
    assert steer_command(0.2, 0.0) == pytest.approx(0.24)  # target to the left -> s > 0
    assert steer_command(-0.2, 0.0) == pytest.approx(-0.24)
    assert steer_command(math.pi / 2, 0.0) == 0.7  # clipped
    # error wraps the short way round: from +170 deg to -170 deg is a 20 deg left turn
    assert steer_command(math.radians(-170), math.radians(170)) > 0
    assert wrap_angle(3 * math.pi) == pytest.approx(-math.pi)


@pytest.mark.sim
def test_steering_scales_hip_strides():
    from pace.play import PlaySession

    s = PlaySession("medium")
    c = s.ctrl
    straight = c.desired_qpos(0.7)
    c.s = 0.3
    turned = c.desired_qpos(0.7)
    from src.controllers.cpg_controller_leaper import J2IDX  # on sys.path after setup

    assert turned[J2IDX["fl_hip"]] == pytest.approx(straight[J2IDX["fl_hip"]] * 0.7)
    assert turned[J2IDX["fr_hip"]] == pytest.approx(straight[J2IDX["fr_hip"]] * 1.3)
    assert turned[J2IDX["fl_knee"]] == pytest.approx(straight[J2IDX["fl_knee"]])
    s.close()


@pytest.mark.sim
def test_session_turns_to_target_and_handles_keys():
    from pace.play import PlaySession, torso_yaw

    s = PlaySession("medium", seed=0)
    for _ in range(3):
        s.handle("turn_left")  # target +90 deg from start
    for _ in range(300):
        s.step()
    assert s.falls == 0
    assert abs(wrap_angle(torso_yaw(s.data) - s.target_yaw)) < math.radians(20)

    mass0 = float(s.model.body_mass[1])
    s.handle("payload")
    assert s.payload_frac == 0.2 and s.model.body_mass[1] > mass0
    s.handle("faster")
    assert s.preset == "fast" and s.ctrl.freq == s.ctrl.PRESETS["fast"]["freq"]
    s.handle("leg_loss")
    s.step()
    assert s.data.ctrl[0:3].tolist() == [0.0, 0.0, 0.0]
    s.handle("pause")
    t = float(s.data.time)
    s.step()
    assert float(s.data.time) == t
    s.close()
