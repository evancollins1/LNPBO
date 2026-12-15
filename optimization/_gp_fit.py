"""GP-fit backends for the GP-BO stack (exact and sparse Matern GPs).

Split out of ``gp_bo.py``. torch/botorch/gpytorch are optional dependencies
loaded lazily by the parent package; importing this module implies they are
available.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from gpytorch.mlls import ExactMarginalLogLikelihood, VariationalELBO

from ._gp_device import _to_tensor, get_device


def fit_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_sparse: bool = False,
    n_inducing: int = 512,
    device: torch.device | None = None,
    _rng: np.random.RandomState | None = None,
    train_Yvar: np.ndarray | None = None,
) -> SingleTaskGP | SingleTaskVariationalGP:
    """Fit a GP surrogate model with a Matern 5/2 kernel.

    For N <= ~1000 (or use_sparse=False), fits an exact GP via SingleTaskGP.
    For larger N with use_sparse=True, uses SingleTaskVariationalGP with
    inducing points, reducing cost from O(N^3) to O(NM^2).

    Parameters
    ----------
    X_train : (N, D) feature matrix.
    y_train : (N,) target vector.
    use_sparse : Use variational GP with inducing points.
    n_inducing : Number of inducing points for sparse GP.
    device : Torch device. Defaults to CPU.
    train_Yvar : (N,) per-point observation variance, optional.
        When provided, the GP fits with FixedNoiseGP rather than the
        default GaussianLikelihood. Each point's noise is treated as
        a known constant rather than a learned hyperparameter; this
        is the channel for downstream callers to propagate calibrated
        uncertainty (e.g. ensemble std + conformal half-width) into
        the surrogate posterior. Variances must be
        positive; values <= 0 are clipped to 1e-4. Ignored when
        ``use_sparse=True`` (variational GP has no FixedNoise variant).

    Returns
    -------
    Fitted GP model in eval mode.
    """

    if device is None:
        device = get_device()

    if device.type == "cuda":
        try:
            return _fit_gp_on_device(
                X_train, y_train, device,
                use_sparse=use_sparse, n_inducing=n_inducing,
                _rng=_rng,
                train_Yvar=train_Yvar,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()
            print(f"[GP] CUDA OOM in fit_gp; retrying on CPU ({type(e).__name__})", flush=True)
            device = torch.device("cpu")

    return _fit_gp_on_device(
        X_train, y_train, device,
        use_sparse=use_sparse, n_inducing=n_inducing,
        _rng=_rng,
        train_Yvar=train_Yvar,
    )


def _fit_gp_on_device(
    X_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    *,
    use_sparse: bool,
    n_inducing: int,
    _rng: np.random.RandomState | None,
    train_Yvar: np.ndarray | None = None,
) -> SingleTaskGP | SingleTaskVariationalGP:
    """Body of fit_gp once device has been chosen. See fit_gp() docstring."""
    X = _to_tensor(X_train, device)
    y = _to_tensor(y_train.ravel(), device).unsqueeze(-1)
    Yvar = None
    if train_Yvar is not None:
        # Clip non-positive variances so the GaussianLikelihood does not
        # collapse to a delta function; matches the floor convention used
        # when composing per-point variances.
        clipped = np.where(np.asarray(train_Yvar) > 0, train_Yvar, 1e-4)
        Yvar = _to_tensor(clipped.ravel(), device).unsqueeze(-1)

    covar_module = None

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)

        if use_sparse:
            n_ind = min(n_inducing, len(X_train))
            _rng_local = _rng if _rng is not None else np.random.RandomState()
            idx = _rng_local.choice(len(X_train), n_ind, replace=False)
            inducing = X[idx].clone()
            model = SingleTaskVariationalGP(
                X,
                y,
                inducing_points=inducing,
                covar_module=covar_module,
            )
            model.to(device)

            # Manual training loop for variational GP.
            # fit_gpytorch_mll uses L-BFGS-B which is inappropriate for
            # variational parameters - use Adam with VariationalELBO instead.
            mll = VariationalELBO(
                model.likelihood,
                model.model,
                num_data=len(X_train),
            )
            model.train()
            model.likelihood.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            n_epochs = min(500, max(100, len(X_train)))
            prev_loss = float("inf")
            patience, no_improve = 20, 0
            for _ in range(n_epochs):
                optimizer.zero_grad()
                output = model.model(X)
                loss = -mll(output, y.squeeze(-1))  # type: ignore[operator]
                loss.backward()
                optimizer.step()
                curr_loss = loss.item()
                if prev_loss - curr_loss < 1e-6:
                    no_improve += 1
                    if no_improve >= patience:
                        break
                else:
                    no_improve = 0
                prev_loss = curr_loss
        else:
            # SingleTaskGP accepts train_Yvar directly in modern botorch
            # (>=0.10). When train_Yvar is None it falls through to a
            # learned GaussianLikelihood; when present, BoTorch wires a
            # FixedNoiseGaussianLikelihood internally and treats each
            # point's variance as a known constant.
            model = SingleTaskGP(X, y, train_Yvar=Yvar, covar_module=covar_module)
            model.to(device)
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            try:
                fit_gpytorch_mll(mll)
            except (ModelFittingError, RuntimeError, ValueError) as e:
                # Some kernels (e.g. Tanimoto on near-degenerate fingerprint
                # blocks) can fail every MLL retry. Aborting would truncate the
                # whole BO run to the seed round (results below random); instead
                # fall back to the model's default/prior hyperparameters so the
                # round still produces a usable posterior and the run continues.
                warnings.warn(
                    f"GP MLL fit failed ({type(e).__name__}); using default "
                    f"hyperparameters for this round",
                    stacklevel=2,
                )

    model.eval()
    return model
