"""GPyTorch + BoTorch GP Bayesian Optimization with direct discrete pool scoring.

Replaces the sklearn GP + continuous optimization + nearest-neighbor pipeline.
Key speedups:
  - GPU/MPS-accelerated kernel computations via GPyTorch
  - Direct pool scoring (no continuous optimization + projection + NN matching)
  - condition_on_observations for Kriging Believer (rank-1 update, not O(N^3) refit)
  - LOVE-accelerated variance via fast_pred_var
  - Optional SVGP for large N (O(NM^2) instead of O(N^3))

This module is the public surface. The implementation is decomposed into
cohesive private modules (imported back here so the public names are unchanged):
  - ``_gp_device``: compute-device selection + NumPy->Tensor conversion.
  - ``_gp_fit``: GP-fit backends (exact and sparse Matern GPs).
  - ``_gp_batch``: the Kriging Believer batch strategy.

torch/botorch/gpytorch are optional dependencies; this module is loaded lazily
via ``__getattr__`` in ``optimization/__init__.py`` only when those names are
requested, so the heavy imports here run only when GP-BO is actually used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import gpytorch
import numpy as np
import torch
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from botorch.models.model import Model
from scipy.stats import norm

from ._gp_batch import _batch_kb
from ._gp_device import _to_tensor, get_device
from ._gp_fit import fit_gp

# Re-exported names kept importable from this module for backwards-stable
# import paths (tests + optimizer.py import several of these from here, and
# tests monkeypatch ``gp_bo.fit_gp`` — which the batch module resolves through
# this module's namespace at call time, so the patch stays effective).
__all__ = [
    "_to_tensor",
    "fit_gp",
    "get_device",
    "predict",
    "score_acquisition",
    "select_batch",
]

if TYPE_CHECKING:

    # Type alias: covers SingleTaskGP, SingleTaskVariationalGP, and
    # BatchedMultiOutputGPyTorchModel (returned by condition_on_observations).
    GPModel = SingleTaskGP | SingleTaskVariationalGP | Model


def predict(
    model: GPModel,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and std over points X.

    Uses LOVE (Lanczos Variance Estimates) for fast variance computation.

    Parameters
    ----------
    model : Fitted GP model (exact or variational).
    X : (M, D) test points.

    Returns
    -------
    mean : (M,) posterior mean.
    std : (M,) posterior standard deviation.
    """
    device = next(model.parameters()).device
    X_t = _to_tensor(X, device)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        posterior = model.posterior(X_t)
        mean = posterior.mean.squeeze(-1).cpu().numpy()  # type: ignore[union-attr]
        std = posterior.variance.squeeze(-1).sqrt().cpu().numpy()  # type: ignore[union-attr]

    return mean, std


def score_acquisition(
    model: GPModel,
    X_pool: np.ndarray,
    acq_type: str,
    y_best: float,
    kappa: float = 5.0,
    xi: float = 0.01,
) -> np.ndarray:
    """Score pool points under an acquisition function.

    Parameters
    ----------
    model : Fitted GP model.
    X_pool : (M, D) candidate pool.
    acq_type : One of "UCB" or "EI".
    y_best : Best observed value (incumbent).
    kappa : UCB exploration parameter (default: 5.0).
    xi : EI improvement jitter.

    Returns
    -------
    scores : (M,) acquisition values (higher = more desirable).
    """
    mean, std = predict(model, X_pool)
    std = np.maximum(std, 1e-10)

    if acq_type == "UCB":
        return mean + kappa * std
    elif acq_type == "EI":
        z = (mean - y_best - xi) / std
        return std * (z * norm.cdf(z) + norm.pdf(z))
    else:
        raise ValueError(f"Unknown acq_type '{acq_type}'. Choose from: UCB, EI")


def _estimate_lipschitz(model: GPModel) -> float:
    """Estimate Lipschitz constant L from kernel hyperparameters.

    For Matern/RBF: L = sqrt(outputscale) / min(lengthscale), a conservative
    upper bound on ||d mu / dx||.

    For kernels without lengthscale (e.g. Tanimoto): returns 1.0 as a
    reasonable default. LP penalization still works but the exclusion
    radius is not calibrated to the kernel geometry. For Tanimoto
    kernels, prefer TS-Batch over LP for more reliable batch diversity.
    """
    kernel = getattr(model, "covar_module", None)
    if kernel is None:
        # SingleTaskVariationalGP wraps the kernel
        inner = getattr(model, "model", None)
        kernel = getattr(inner, "covar_module", None) if inner is not None else None
    if kernel is None:
        return 1.0

    base = getattr(kernel, "base_kernel", None)
    if base is not None and getattr(base, "lengthscale", None) is not None:
        outputscale = kernel.outputscale.detach().cpu().item()  # type: ignore[union-attr]
        lengthscale = base.lengthscale.detach().cpu().numpy().ravel()  # type: ignore[union-attr]
        return float(np.sqrt(outputscale) / np.min(lengthscale))

    ls = getattr(kernel, "lengthscale", None)
    if ls is not None:
        lengthscale = ls.detach().cpu().numpy().ravel()
        return float(1.0 / np.min(lengthscale))

    return 1.0


def select_batch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pool: np.ndarray,
    pool_indices: np.ndarray | list,
    batch_size: int,
    acq_type: str,
    batch_strategy: str,
    kappa: float = 5.0,
    xi: float = 0.01,
    seed: int = 42,
    use_sparse: bool = False,
    n_inducing: int = 512,
    train_Yvar: np.ndarray | None = None,
) -> list[int]:
    """Select a batch of points from a discrete candidate pool.

    Parameters
    ----------
    X_train : (N, D) training features.
    y_train : (N,) training targets.
    X_pool : (M, D) candidate pool features.
    pool_indices : Original dataframe indices for pool rows.
    batch_size : Number of points to select.
    acq_type : Acquisition function ("UCB" or "EI").
    batch_strategy : Batch construction method. Only "kb", Kriging Believer
        (Ginsbourger et al., 2010), is supported.
    kappa : UCB exploration parameter.
    xi : EI improvement jitter.
    seed : Random seed.
    use_sparse : Use variational GP for large training sets.
    n_inducing : Number of inducing points for sparse GP.

    Returns
    -------
    List of selected pool_indices (length batch_size or fewer if pool exhausted).
    """
    pool_indices = np.asarray(pool_indices)
    batch_size = min(batch_size, len(X_pool))

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    model = fit_gp(
        X_train,
        y_train,
        use_sparse=use_sparse,
        n_inducing=n_inducing,
        _rng=rng,
        train_Yvar=train_Yvar,
    )
    y_best = float(y_train.max())

    strategy = batch_strategy.lower()
    # Robust Cholesky jitter for the entire acquisition step. Near-duplicate
    # fingerprint rows yield a posterior covariance that fails gpytorch's
    # default 1e-3 double-precision jitter cap; raising the cap here keeps the
    # posterior positive-definite instead of crashing and truncating the run.
    # The GP is float64, so double_value is the binding one.
    with (
        gpytorch.settings.cholesky_jitter(float_value=1e-2, double_value=1e-2),
        gpytorch.settings.cholesky_max_tries(6),
    ):
        if strategy == "kb":
            return _batch_kb(
                model,
                X_pool,
                pool_indices,
                batch_size,
                acq_type,
                y_best,
                kappa,
                xi,
            )
        else:
            raise ValueError(f"Unknown batch_strategy '{batch_strategy}'. Only 'kb' is supported.")
