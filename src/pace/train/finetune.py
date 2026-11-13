"""Fine-tune the base SAC walker to carry a load (deck slides 27, 29).

Curriculum 10 -> 20 -> 40 % load, 1 in 5 episodes unloaded. Stop rule: loaded reward
reaches 90 % of the base walker's unloaded reward, or the step budget runs out.

TODO (Jay): implement ``finetune`` on top of ARC-RL's agent_sac.py.

Concept: SAC (Soft Actor-Critic) learns a policy by trial and error, maximising reward plus
an entropy bonus that keeps it exploring. Giving the policy the payload as an input lets one
walker adapt to load. This is the learned side of the baseline-vs-learned comparison. Deck
slides 24-27; docs/project/CONCEPTS.md#adapt.
"""

from __future__ import annotations

STOP_FRACTION = 0.9


def stop_rule(loaded_reward: float, base_reward: float, frac: float = STOP_FRACTION) -> bool:
    """True once the loaded reward reaches ``frac`` of the base walker's reward (slide 27)."""
    raise NotImplementedError("pace.train.finetune.stop_rule: Jay")


def finetune(base_ckpt, loads, budget):
    """Return (policy, training_log) for a load-aware walker (deck slide 11).

    First test (slide 11): the stop rule fires at 90 % of the base reward.
    """
    raise NotImplementedError("pace.train.finetune.finetune: Jay")
