"""Choosing the initial (batch 0) set of LNPs.

Every strategy for a given seed draws its initial set through `draw_initial_set`
with a fresh RandomState(seed) (or that RandomState as the first draw), so BO,
the random baseline and the LiON arm start from the same LNPs.

Three schemes, all of the same size:

- ``lower_range``   the one used in the main figure: random from the LNPs below
                    min + cutoff/100 x (max - min) of the target. Uses labels.
- ``uniform``       random from the whole library. The top LNPs can land in
                    batch 0; `metrics.batches_to_find` returns 0 when they do.
- ``space_filling`` greedy farthest-point (max-min) in the feature space the GP
                    sees. Uses no labels, so it is what an operator could
                    actually do before running anything.
"""
import numpy as np
from numpy.random import RandomState

from .data import Dataset

INIT_SCHEMES = ("lower_range", "uniform", "space_filling")


def eligible_indices(ds: Dataset, scheme: str, cutoff_pct: float) -> np.ndarray:
    y = ds.y
    if scheme == "lower_range":
        # Note: 75% of the min-max *range* of the target, not the 75th percentile.
        threshold = y.min() + (cutoff_pct / 100) * (y.max() - y.min())
        return ds.df[y <= threshold].index
    if scheme in ("uniform", "space_filling"):
        return ds.df.index
    raise ValueError(f"Unknown init scheme {scheme!r}; expected one of {INIT_SCHEMES}")


def farthest_point_order(X: np.ndarray, size: int, rng: RandomState) -> np.ndarray:
    """Greedy max-min: each point added is the one furthest from those chosen.

    The seed only picks the starting point; the rest is deterministic, which is
    what makes this a space-filling design rather than a random draw.
    """
    chosen = [int(rng.randint(len(X)))]
    distance = np.linalg.norm(X - X[chosen[0]], axis=1)
    for _ in range(size - 1):
        nxt = int(np.argmax(distance))
        chosen.append(nxt)
        distance = np.minimum(distance, np.linalg.norm(X - X[nxt], axis=1))
    return np.array(chosen)


def draw_initial_set(ds: Dataset, settings: dict, rng: RandomState) -> np.ndarray:
    """df indices of the initial set, in draw order."""
    scheme = settings["init_scheme"]
    candidates = eligible_indices(ds, scheme, settings["init_cutoff_pct"])
    if scheme == "space_filling":
        X = ds.df.loc[candidates, ds.columns].to_numpy(dtype=float)
        positions = farthest_point_order(X, settings["initial_size"], rng)
        return np.asarray(candidates)[positions]
    return rng.choice(candidates, size=settings["initial_size"], replace=False)
