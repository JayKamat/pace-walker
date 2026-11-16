"""Fine-tune the base SAC walker to carry a load (deck slides 27, 29).

Concept: *fine-tuning with a curriculum*. The base walker learned to walk unloaded. Instead
of training a loaded walker from nothing, we continue from the base weights and raise the
load in stages (10 -> 20 -> 40 % of body mass). In each stage 1 episode in 5 is unloaded, so
the walker does not forget how to walk empty. *Stop rule*: a stage ends once the loaded
reward reaches 90 % of the base walker's unloaded reward, or its step budget runs out.
SAC (Soft Actor-Critic) learns by trial and error, maximising reward plus an entropy bonus
that keeps it exploring. Deck slides 24-27; docs/project/CONCEPTS.md#adapt.
"""

from __future__ import annotations

from pathlib import Path

STOP_FRACTION = 0.9
STAGE_LOADS = (0.1, 0.2, 0.4)
UNLOADED_EVERY = 5


def stop_rule(loaded_reward: float, base_reward: float, frac: float = STOP_FRACTION) -> bool:
    """True once the loaded reward reaches ``frac`` of the base walker's reward (slide 27)."""
    return loaded_reward >= frac * base_reward


def stage_loads(load: float, unloaded_every: int = UNLOADED_EVERY) -> list[float]:
    """Loads an episode is drawn from in one stage: 1 in ``unloaded_every`` is unloaded."""
    return [float(load)] * (unloaded_every - 1) + [0.0]


def base_reward(base_ckpt, robot: str, episodes: int = 5, seed: int = 0) -> float:
    """Mean unloaded evaluation return of the base walker: the stop rule's reference."""
    from pace.train.env import LoadEnv  # needs the sim extra (gymnasium)
    from pace.train.sac import SacWalker, evaluate

    env = LoadEnv(robot, [0.0])
    try:
        walker = SacWalker(env.env, base_ckpt)
        act = lambda obs: walker.act()  # noqa: E731  (the walker reads the env state itself)
        return evaluate(act, env, [0.0], episodes, seed)[0]["eval_return"]
    finally:
        env.close()


def finetune(
    base_ckpt,
    loads=STAGE_LOADS,
    budget: int = 200_000,
    out_dir=None,
    robot: str = "leaper_phys",
    seed: int = 0,
    frac: float = STOP_FRACTION,
    unloaded_every: int = UNLOADED_EVERY,
    **train_kwargs,
):
    """Return (checkpoint path, training log) for a load-aware walker (deck slide 11).

    One stage per entry of ``loads``, each continuing from the stage before and given up to
    ``budget`` env steps. The log is the evaluation rows of every stage with ``stage`` (the
    stage's load), ``base_reward`` and ``stopped`` (true on the row where the stop rule fired).
    ``train_kwargs`` go to ``pace.train.sac.train_sac`` (eval_every, eval_episodes, ...).
    """
    from pace.train.sac import CHECKPOINT, train_sac  # needs the sim extra

    out_dir = Path(out_dir) if out_dir else Path(base_ckpt).parent / "finetune"
    reference = base_reward(base_ckpt, robot, train_kwargs.get("eval_episodes", 5), seed)
    ckpt, log, offset = Path(base_ckpt), [], 0
    for load in loads:
        fired = []

        def stop(rows, load=load, fired=fired):
            loaded = next(r["eval_return"] for r in rows if r["load"] == float(load))
            fired.append(stop_rule(loaded, reference, frac))
            return fired[-1]

        stage_dir = out_dir / f"load_{int(round(100 * load)):02d}"
        rows = train_sac(
            stage_dir, robot=robot, loads=stage_loads(load, unloaded_every),
            eval_loads=sorted({0.0, *map(float, loads)}), seed=seed, steps=budget, init=ckpt,
            stop=stop, step_offset=offset, **train_kwargs,
        )  # fmt: skip
        last = rows[-1]["step"]
        for r in rows:
            r.update(stage=float(load), base_reward=reference,
                     stopped=bool(fired and fired[-1] and r["step"] == last))  # fmt: skip
        log += rows
        offset = last
        ckpt = stage_dir / CHECKPOINT
    return ckpt, log
