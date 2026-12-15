"""Kriging Believer batch construction for the GP-BO stack.

Split out of ``gp_bo.py``. The orchestration entry point ``select_batch``
plus ``predict`` / ``score_acquisition`` / ``_estimate_lipschitz`` remain in
``gp_bo``; this module reaches back into ``gp_bo`` for them at call time (and
for ``fit_gp``) so that monkeypatching e.g. ``gp_bo.fit_gp`` stays effective.

torch/botorch/gpytorch are optional dependencies loaded lazily by the parent
package; importing this module implies they are available.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import gpytorch
import numpy as np
import torch
from botorch.models import SingleTaskVariationalGP

from ._gp_device import _to_tensor

if TYPE_CHECKING:
    from .gp_bo import GPModel


def _batch_kb(
    model: GPModel,
    X_pool: np.ndarray,
    pool_indices: np.ndarray,
    batch_size: int,
    acq_type: str,
    y_best: float,
    kappa: float,
    xi: float,
) -> list[int]:
    """Kriging Believer batch selection.

    Sequentially selects points by scoring the pool, picking the best, then
    updating the model via condition_on_observations (rank-1 Cholesky update)
    with the posterior mean as the fantasized observation.

    References
    ----------
    Ginsbourger, D., Le Riche, R., & Carraro, L.
        "Kriging Is Well-Suited to Parallelize Optimization."
        Computational Intelligence in Expensive Optimization Problems,
        Springer, 2010, pp. 131-162.
    """
    from . import gp_bo

    if isinstance(model, SingleTaskVariationalGP):
        raise NotImplementedError(
            "Kriging Believer requires condition_on_observations, which a "
            "variational GP does not support. Fit an exact GP (use_sparse=False)."
        )

    device = next(model.parameters()).device
    selected = []
    available_mask = np.ones(len(X_pool), dtype=bool)
    current_model = model

    def _greedy_fill_remaining():
        """Fill remaining batch slots from the base model's posterior mean.

        Used when iterative fantasy-conditioning degenerates (NaN/non-PD
        Cholesky as fantasy points accumulate on ill-conditioned kernels).
        The base ``model`` fit fine, so a greedy posterior-mean top-up over the
        still-available pool completes the batch rather than aborting the run.
        """
        try:
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                mu = model.posterior(_to_tensor(X_pool, device)).mean.squeeze(-1).cpu().numpy()
            order = np.where(available_mask)[0][np.argsort(-mu[available_mask])]
        except (RuntimeError, ValueError):
            order = np.where(available_mask)[0]
        for gi in order[: batch_size - len(selected)]:
            selected.append(int(pool_indices[int(gi)]))
            available_mask[int(gi)] = False

    for i in range(batch_size):
        try:
            scores = gp_bo.score_acquisition(
                current_model,
                X_pool[available_mask],
                acq_type,
                y_best,
                kappa,
                xi,
            )
            local_best = int(np.argmax(scores))
            global_idx = np.where(available_mask)[0][local_best]

            selected.append(int(pool_indices[global_idx]))
            available_mask[global_idx] = False

            if i < batch_size - 1:
                x_new = _to_tensor(X_pool[global_idx].reshape(1, -1), device)

                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    y_fantasy = current_model.posterior(x_new).mean  # type: ignore[union-attr]

                cond_kwargs = {}
                likelihood = getattr(current_model, "likelihood", None)
                if isinstance(likelihood, gpytorch.likelihoods.FixedNoiseGaussianLikelihood):
                    # Fixed-noise (per-point train_Yvar) models require an explicit
                    # observation noise for the Kriging-Believer fantasy point;
                    # without it BoTorch's get_fantasy_model raises. Use the mean of
                    # the model's current per-point noise as a representative scale.
                    fantasy_noise = likelihood.noise.mean().detach()
                    cond_kwargs["noise"] = fantasy_noise.expand(y_fantasy.shape).to(y_fantasy)

                with warnings.catch_warnings():
                    # Fantasy conditioning re-triggers BoTorch input-data checks
                    # and GPyTorch numerical (jitter/Cholesky) warnings on every
                    # rank-1 update; scope the suppression to those categories.
                    from botorch.exceptions.warnings import InputDataWarning
                    from gpytorch.utils.warnings import NumericalWarning

                    warnings.filterwarnings("ignore", category=InputDataWarning)
                    warnings.filterwarnings("ignore", category=NumericalWarning)
                    current_model = current_model.condition_on_observations(
                        x_new,
                        y_fantasy,
                        **cond_kwargs,
                    )

                y_best = max(y_best, y_fantasy.item())
        except (RuntimeError, ValueError) as e:
            # Scoring or fantasy-conditioning hit a NaN / non-PD Cholesky (the
            # KB updates degenerate on ill-conditioned kernels mid-batch). Stop
            # conditioning and greedily fill the rest so the round completes
            # instead of aborting the whole run to a truncated trajectory.
            warnings.warn(
                f"KB step failed at slot {i} ({type(e).__name__}); greedy-filling "
                f"remaining {batch_size - len(selected)} of {batch_size}",
                stacklevel=2,
            )
            _greedy_fill_remaining()
            break

    return selected
