"""Metrics computed from saved campaign results (df indices per batch)."""
import numpy as np

# np.trapz was removed in NumPy 2.0 and np.trapezoid does not exist before 1.22.
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def evaluated_values(run: dict, y) -> list[np.ndarray]:
    """Target values of everything evaluated up to and including each batch.

    Element 0 is the initial set; element j adds batches 1..j.
    """
    picked = list(run["initial"])
    out = [y.loc[picked].to_numpy()]
    for batch in run["batches"]:
        picked = picked + list(batch)
        out.append(y.loc[picked].to_numpy())
    return out


def top_n_mean_curve(run: dict, y, n: int = 5) -> np.ndarray:
    """Mean of the n best values found so far, per batch (the Figure 2 metric)."""
    return np.array([np.mean(np.partition(v, -n)[-n:]) for v in evaluated_values(run, y)])


def cumulative_best_curve(run: dict, y) -> np.ndarray:
    return np.array([np.max(v) for v in evaluated_values(run, y)])


def batches_to_find(run: dict, target_indices) -> float:
    """First batch at which every index in target_indices has been evaluated.

    0 = all already in the initial set; np.inf = not found within the budget.
    """
    remaining = set(int(i) for i in target_indices) - set(run["initial"])
    if not remaining:
        return 0
    for j, batch in enumerate(run["batches"], start=1):
        remaining -= set(batch)
        if not remaining:
            return j
    return np.inf


def repeat_picks(run: dict) -> int:
    """Number of picks that repeat an LNP already evaluated in this run."""
    picked = list(run["initial"]) + [i for b in run["batches"] for i in b]
    return len(picked) - len(set(picked))


def auc_of_median(curves) -> float:
    """Area under the median trajectory (trapezoid rule, unit batch spacing).

    This is the pre-specified selection score used for the kappa x alpha sweep.
    """
    curves = np.asarray(curves, dtype=float)
    return float(_trapezoid(np.median(curves, axis=0)))


def median_line_batch(curves, ceiling: float, frac: float = 1.0):
    """First batch from which the median trajectory stays at >= frac x ceiling.

    Returns None if it never does within the budget.
    """
    median = np.median(np.asarray(curves, dtype=float), axis=0)
    hit = median >= frac * ceiling - 1e-9
    return next((j for j in range(len(median)) if hit[j:].all()), None)


def summarize(curves) -> dict:
    """Across-seed summaries of an (n_seeds, n_batches + 1) array of curves."""
    curves = np.asarray(curves, dtype=float)
    return {
        "mean": curves.mean(axis=0),
        "std": curves.std(axis=0),  # population SD (ddof=0), as in the original notebooks
        "median": np.median(curves, axis=0),
        "p5": np.percentile(curves, 5, axis=0),
        "p95": np.percentile(curves, 95, axis=0),
        "n_seeds": curves.shape[0],
    }
