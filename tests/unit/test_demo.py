"""The live demo catalogue and playback controls (no MuJoCo)."""

from pace.demo import DEFAULT_SPEED, DEMOS, SPEEDS, menu, next_speed


def test_every_demo_says_simulation_only_and_fits_the_window():
    for demo in DEMOS.values():
        assert "SIMULATION ONLY" in demo.status
        assert 1 <= len(demo.runs) <= (13 if demo.name == "lineup" else 3)


def test_speed_steps_stop_at_both_ends():
    assert DEFAULT_SPEED in SPEEDS
    assert next_speed(SPEEDS[0], -1) == SPEEDS[0]
    assert next_speed(SPEEDS[-1], 1) == SPEEDS[-1]
    assert next_speed(10, 1) == 20


def test_menu_plays_the_picked_demo_then_quits():
    answers, calls = iter(["99", "2", "q"]), []
    menu("python", lambda _prompt: next(answers), calls.append)
    assert calls == [["python", "-m", "pace", "demo", list(DEMOS)[1]]]
