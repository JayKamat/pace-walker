import pytest

pytestmark = pytest.mark.sim


def test_leaper_steps_with_payload():
    from pace.sim.leaper import make_env

    env, info = make_env(payload_frac=0.4)
    assert info.act_dim == 12
    assert info.payload_kg == pytest.approx(0.4 * info.total_mass_kg)
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    assert obs.shape == (info.obs_dim,)
    env.close()


def test_negative_payload_rejected():
    from pace.sim.leaper import make_env

    with pytest.raises(ValueError):
        make_env(payload_frac=-0.1)
