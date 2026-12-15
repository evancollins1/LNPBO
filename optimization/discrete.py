"""Discrete pool scoring for the RF and XGBoost surrogates.

XGB-UCB uses MAPIE conformal prediction for uncertainty quantification:
    Barber, R.F. et al. (2021). "Predictive Inference with the Jackknife+."
    Ann. Statist. 49(1), 486-507. doi:10.1214/20-AOS1965.
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def _scale_features(X_train, X_pool):
    """MinMaxScale train and pool features."""
    scaler = MinMaxScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_pool)


def score_candidate_pool(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pool: np.ndarray,
    surrogate: str = "xgb",
    batch_size: int = 12,
    kappa: float = 5.0,
    random_seed: int = 42,
    surrogate_kwargs: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score a discrete candidate pool and return top-K indices.

    Fits a surrogate model on training data, predicts scores for all pool
    candidates, and returns the top batch_size indices ranked by score.

    Parameters
    ----------
    X_train : array of shape (n_train, n_features)
    y_train : array of shape (n_train,)
    X_pool : array of shape (n_pool, n_features)
    surrogate : str
        "xgb" (greedy mean), "xgb_ucb" (XGB + MAPIE conformal UCB),
        or "rf_ucb" (per-tree mean + kappa*std).
    batch_size : int
        Number of top candidates to return.
    kappa : float
        Exploration weight for UCB-based surrogates.
    random_seed : int
    surrogate_kwargs : dict or None
        Extra keyword arguments forwarded to the surrogate model constructor
        (e.g., ``{"n_estimators": 500, "max_depth": 10}``). Overrides defaults.

    Returns
    -------
    top_indices : array of shape (batch_size,)
        Indices into X_pool of the top-scoring candidates.
    scores : array of shape (n_pool,)
        Full score array for all pool candidates.
    """
    if surrogate_kwargs is None:
        surrogate_kwargs = {}
    n_jobs = surrogate_kwargs.pop("n_jobs", -1)
    X_train_s, X_pool_s = _scale_features(X_train, X_pool)

    if surrogate == "xgb":
        from xgboost import XGBRegressor

        xgb_kw = {"n_estimators": 200, "random_state": random_seed, "n_jobs": n_jobs, "verbosity": 0}
        xgb_kw.update(surrogate_kwargs)
        model = XGBRegressor(**xgb_kw)
        model.fit(X_train_s, y_train)
        scores = model.predict(X_pool_s)

    elif surrogate == "xgb_ucb":
        from mapie.regression import CrossConformalRegressor
        from xgboost import XGBRegressor

        xgb_kw = {"n_estimators": 200, "random_state": random_seed, "n_jobs": n_jobs, "verbosity": 0}
        xgb_kw.update(surrogate_kwargs)
        base = XGBRegressor(**xgb_kw)
        # confidence_level=0.68 gives ~1-sigma equivalent intervals
        # method="plus" uses CV+ for tighter bounds (Barber et al., AoS 2021)
        n_cv = max(2, min(5, len(X_train_s)))
        mapie = CrossConformalRegressor(
            base,
            method="plus",
            cv=n_cv,
            confidence_level=0.68,
            random_state=random_seed,
            n_jobs=-1,
        )
        mapie.fit_conformalize(X_train_s, y_train)
        y_pred, y_intervals = mapie.predict_interval(X_pool_s)
        # y_intervals shape: (n_samples, 2, 1) for single confidence level
        half_width = (y_intervals[:, 1, 0] - y_intervals[:, 0, 0]) / 2
        scores = y_pred + kappa * half_width

    elif surrogate == "rf_ucb":
        from sklearn.ensemble import RandomForestRegressor

        rf_kw = {"n_estimators": 200, "random_state": random_seed, "n_jobs": n_jobs}
        rf_kw.update(surrogate_kwargs)
        rf = RandomForestRegressor(**rf_kw)
        rf.fit(X_train_s, y_train)
        tree_preds = np.array([t.predict(X_pool_s) for t in rf.estimators_])
        mu = tree_preds.mean(axis=0)
        sigma = tree_preds.std(axis=0)
        scores = mu + kappa * sigma

    else:
        raise ValueError(
            f"Unknown surrogate: {surrogate!r}. Use 'xgb', 'xgb_ucb' or 'rf_ucb'."
        )

    top_indices = np.argsort(scores)[-batch_size:][::-1]
    return top_indices, scores
