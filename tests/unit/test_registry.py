import pytest

from pace.registry import PLANNERS, ROBOTS, TERRAINS, WALKERS, Registry


def test_builtins_are_registered():
    assert "leaper" in ROBOTS and "cpg" in WALKERS and "flat" in TERRAINS
    assert PLANNERS.names() == []


def test_unknown_name_lists_what_exists():
    with pytest.raises(KeyError, match="registered: cpg"):
        WALKERS.get("nope")


def test_duplicate_needs_replace():
    reg = Registry("thing")
    reg.register("a")(lambda: 1)
    with pytest.raises(ValueError):
        reg.register("a")(lambda: 2)
    reg.register("a", replace=True)(lambda: 3)
    assert reg.get("a")() == 3


def test_registered_dummy_walker_is_selectable_in_configs():
    from pace.config import GaitCheckConfig, from_dict

    @WALKERS.register("dummy")
    def _dummy(env, setting="x"):
        return None

    try:
        cfg = from_dict(GaitCheckConfig, {"walker": "dummy"})
        assert cfg.walker == "dummy"
    finally:
        WALKERS.unregister("dummy")
    with pytest.raises(ValueError, match="unknown walker"):
        from_dict(GaitCheckConfig, {"walker": "dummy"})
