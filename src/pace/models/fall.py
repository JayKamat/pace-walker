"""Fall, energy and speed models (deck slides 34-37): logistic baseline vs boosted trees,
calibrated, scored leave-one-site-out.

TODO (Henry): implement with scikit-learn pipelines (slide 34).

Concept: the learned fall-risk model turns walks into P(fall) for (tile, heading, load,
walker). Calibration matters because cost multiplies by the probability; leave-one-site-out
scoring proves it works on ground it never saw. Baseline: the ILLUSTRATIVE slope curve in
``pace.play.illustrative_risk``. Deck slides 34-37; docs/project/CONCEPTS.md#learn.
"""

from __future__ import annotations


def fit(walks, groups):
    """Fit the models on walk rows, grouping folds by site so no site leaks."""
    raise NotImplementedError("pace.models.fall.fit: Henry")


def predict(x):
    """Return p(fall), energy and speed with ranges for each row of ``x`` (deck slide 11).

    First test (slide 11): probabilities stay in [0, 1].
    """
    raise NotImplementedError("pace.models.fall.predict: Henry")
