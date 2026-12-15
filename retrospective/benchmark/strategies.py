"""Selection strategies for the retrospective benchmark.

Each strategy runs one campaign for one seed and returns a dict::

    {"dataset", "strategy", "seed", "params",
     "initial": [df indices of batch 0],
     "batches": [[df indices picked in batch 1], [...], ...]}

Metrics are computed afterwards from these indices (see metrics.py).

Arms
----
``random``   uniform draws from the remaining pool (the baseline).
``ucb``      GP-UCB: sklearn Matern(nu=5/2) GP through bayes_opt, Kriging
             Believer batches. kappa is the UCB weight, gp_alpha the kernel
             diagonal term, both from the settings. The GP's own
             hyperparameters (length scales, signal variance) are fit by
             maximizing the log marginal likelihood at every batch with
             `gp_n_restarts` restarts.
``rf``       random forest surrogate. `greedy=False` is RF-UCB (UCB on the
             spread of the per-tree predictions, Kriging Believer batches);
             `greedy=True` is the LiON arm's selection rule with a forest in
             place of the MPNN: fit once per batch, take the highest
             predictions, no uncertainty term.
``xgb``      bootstrap ensemble of XGBoost regressors, otherwise RF-UCB's loop.

The greedy chemprop/LiON arm itself lives in ``retrospective/lion``: it shells
out to chemprop and needs its own environment.
"""
import warnings
from copy import deepcopy

import numpy as np
from bayes_opt import BayesianOptimization, acquisition
from numpy.random import RandomState
from sklearn.ensemble import RandomForestRegressor

from ._paths import ensure_lnpbo_importable
from .data import Dataset
from .initialization import draw_initial_set

ensure_lnpbo_importable()

from LNPBO.optimization.acquisition import KrigingBeliever


def _result(ds, strategy, seed, params, initial, batches):
    return {
        "dataset": ds.name,
        "strategy": strategy,
        "seed": int(seed),
        "params": params,
        "initial": [int(i) for i in initial],
        "batches": [[int(i) for i in b] for b in batches],
    }


def run_random(ds: Dataset, seed: int, settings: dict) -> dict:
    """Random batches from the remaining pool."""
    rng = RandomState(seed)
    initial = draw_initial_set(ds, settings, rng)

    # Pool kept in df order, as in the original notebooks (this fixes which LNP
    # each random draw lands on).
    pool = ds.df.index[~ds.df.index.isin(initial)].to_numpy()

    batches = []
    for _ in range(settings["num_batches"]):
        picks = rng.choice(len(pool), size=settings["batch_size"], replace=False)
        batches.append(pool[picks])
        pool = np.delete(pool, picks)
    return _result(ds, "random", seed, {}, initial, batches)


def run_ucb(ds: Dataset, seed: int, settings: dict, kappa: float | None = None) -> dict:
    """GP-UCB with Kriging Believer batches, selecting from the remaining pool."""
    kappa = settings["kappa"] if kappa is None else kappa
    base = acquisition.UpperConfidenceBound(kappa=kappa)
    return _run_gp_kriging_believer(ds, seed, settings, base, "ucb", {"kappa": kappa})


def run_ei(ds: Dataset, seed: int, settings: dict, xi: float | None = None) -> dict:
    """GP with expected improvement instead of UCB (reported as a sensitivity arm)."""
    xi = settings.get("xi", 0.0) if xi is None else xi
    base = acquisition.ExpectedImprovement(xi=xi)
    return _run_gp_kriging_believer(ds, seed, settings, base, "ei", {"xi": xi})


def _run_gp_kriging_believer(ds, seed, settings, base_acquisition, strategy, params):
    df, target, columns = ds.df, ds.target, ds.columns

    initial = draw_initial_set(ds, settings, RandomState(seed))
    train_indices = df.loc[initial].sample(frac=1, random_state=seed).index
    test_indices = df.loc[~df.index.isin(initial)].sample(frac=1, random_state=seed + 1).index.to_numpy()

    X_train, y_train = df.loc[train_indices, columns].values, df.loc[train_indices, target].values
    X_test, y_test = df.loc[test_indices, columns].values, df.loc[test_indices, target].values

    acq = KrigingBeliever(base_acquisition)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer = BayesianOptimization(
            f=None,
            pbounds=ds.pbounds,
            acquisition_function=acq,
            verbose=0,
            random_state=seed,
            allow_duplicate_points=settings["allow_duplicate_points"],
        )
        optimizer.set_gp_params(alpha=settings["gp_alpha"], n_restarts_optimizer=settings["gp_n_restarts"])
        for point, value in zip(X_train, y_train):
            optimizer.register(point, value)

        # Copy of the GP that is refit on real + believed points within a batch.
        dummy_gp = deepcopy(optimizer._gp)

        batches = []
        for _ in range(settings["num_batches"]):
            acq.clear_dummies()
            acq.base_acquisition.y_max = np.max(y_train)  # used by EI/PI; ignored by UCB
            batch_idxs = []
            for j in range(settings["batch_size"]):
                if len(X_test) == 0:
                    break
                # The real GP is refit once per batch (j == 0); the dummy GP is refit
                # every step with the believed values of the points picked so far.
                dummy_space = acq._create_dummy_target_space(optimizer._gp, optimizer._space, fit_gp=(j == 0))
                acq._fit_gp(dummy_gp, dummy_space)
                mean, std = dummy_gp.predict(X_test, return_std=True)
                acq_values = acq.base_acq(mean, std)
                # Points already in this batch stay in X_test until the batch ends, so
                # they are masked out here. The believer update shrinks their std to ~0
                # but does not always push their acquisition value below the rest (it
                # happens with the YZ_2022 space-filling start), and re-picking an LNP
                # already in the batch would waste one of its evaluations. The RF arm
                # already excludes them the same way. Inert when no repeat would occur.
                acq_values = np.asarray(acq_values, dtype=float).copy()
                acq_values[batch_idxs] = -np.inf
                idx_max = int(np.argmax(acq_values))
                batch_idxs.append(idx_max)
                acq.dummies.append(X_test[idx_max])

            for idx in batch_idxs:
                optimizer.register(optimizer.space.array_to_params(X_test[idx]), y_test[idx])

            batches.append(test_indices[batch_idxs])
            y_train = np.concatenate([y_train, y_test[batch_idxs]])
            X_test = np.delete(X_test, batch_idxs, axis=0)
            y_test = np.delete(y_test, batch_idxs, axis=0)
            test_indices = np.delete(test_indices, batch_idxs, axis=0)

    return _result(ds, strategy, seed, params, train_indices, batches)


def _rf_fit(X, y, settings, seed):
    model = RandomForestRegressor(
        n_estimators=settings["rf_n_estimators"],
        min_samples_leaf=settings["rf_min_samples_leaf"],
        random_state=seed,
        n_jobs=1,
    )
    return model.fit(X, y)


def _rf_predict(model, X):
    """Mean and spread of the per-tree predictions."""
    per_tree = np.stack([tree.predict(X) for tree in model.estimators_])
    return per_tree.mean(axis=0), per_tree.std(axis=0)


def run_rf(ds: Dataset, seed: int, settings: dict, kappa: float | None = None,
           greedy: bool = False) -> dict:
    """Random forest surrogate in place of the GP.

    `greedy=False` is run_ucb with the GP swapped out: UCB on the spread of the
    per-tree predictions, with Kriging Believer batches, so the forest is refit
    on real plus believed labels for every pick. `greedy=True` is the LiON arm's
    rule: fit once per batch and take the batch_size highest predictions, with
    no uncertainty term.

    As in the GP arm, a point already chosen in the current batch is masked out:
    a forest refit on a believed label does not drive its own spread to zero, so
    it would otherwise be picked again.
    """
    kappa = 0.0 if greedy else (settings["kappa"] if kappa is None else kappa)
    df, target, columns = ds.df, ds.target, ds.columns

    initial = draw_initial_set(ds, settings, RandomState(seed))
    train_indices = df.loc[initial].sample(frac=1, random_state=seed).index
    test_indices = df.loc[~df.index.isin(initial)].sample(frac=1, random_state=seed + 1).index.to_numpy()

    X_train, y_train = df.loc[train_indices, columns].values, df.loc[train_indices, target].values
    X_test, y_test = df.loc[test_indices, columns].values, df.loc[test_indices, target].values

    batches = []
    for _ in range(settings["num_batches"]):
        if len(X_test) == 0:
            break
        model = _rf_fit(X_train, y_train, settings, seed)
        mean, std = _rf_predict(model, X_test)

        if greedy:
            batch_idxs = list(np.argsort(-mean, kind="stable")[: settings["batch_size"]])
        else:
            batch_idxs, believed_X, believed_y = [], [], []
            for j in range(min(settings["batch_size"], len(X_test))):
                if j > 0:
                    # Kriging Believer: the forest sees the picks made so far in
                    # this batch, labeled with its own prediction for them.
                    model = _rf_fit(np.vstack([X_train, believed_X]),
                                    np.concatenate([y_train, believed_y]), settings, seed)
                    mean, std = _rf_predict(model, X_test)
                scores = mean + kappa * std
                scores[batch_idxs] = -np.inf
                idx_max = int(np.argmax(scores))
                batch_idxs.append(idx_max)
                believed_X.append(X_test[idx_max])
                believed_y.append(mean[idx_max])

        batches.append(test_indices[batch_idxs])
        X_train = np.vstack([X_train, X_test[batch_idxs]])
        y_train = np.concatenate([y_train, y_test[batch_idxs]])
        X_test = np.delete(X_test, batch_idxs, axis=0)
        y_test = np.delete(y_test, batch_idxs, axis=0)
        test_indices = np.delete(test_indices, batch_idxs, axis=0)

    params = {"greedy": True} if greedy else {"kappa": kappa}
    return _result(ds, "rf", seed, params, train_indices, batches)


XGB_DEFAULTS = {"xgb_n_members": 10, "xgb_n_estimators": 300, "xgb_max_depth": 6,
                "xgb_learning_rate": 0.1}


def _xgb_fit(X, y, settings, seed):
    """Bootstrap ensemble of XGBoost regressors (a list of fitted models).

    XGBoost has no uncertainty of its own, so each member is fit on a bootstrap
    resample of the labeled set and the spread across members plays the role of
    the forest's per-tree spread. The resamples depend only on the seed and the
    member number, so a refit on the same data gives the same ensemble.
    """
    from xgboost import XGBRegressor  # imported here so the other arms do not need xgboost

    s = {**XGB_DEFAULTS, **settings}
    members = []
    for m in range(s["xgb_n_members"]):
        rows = RandomState(seed * 1000 + m).randint(0, len(X), len(X))
        model = XGBRegressor(n_estimators=s["xgb_n_estimators"], max_depth=s["xgb_max_depth"],
                             learning_rate=s["xgb_learning_rate"], random_state=seed * 1000 + m,
                             n_jobs=1, tree_method="hist")
        members.append(model.fit(X[rows], y[rows]))
    return members


def _xgb_predict(members, X):
    """Mean and spread of the ensemble members' predictions."""
    per_member = np.stack([m.predict(X) for m in members]).astype(float)
    return per_member.mean(axis=0), per_member.std(axis=0)


def run_xgb(ds: Dataset, seed: int, settings: dict, kappa: float | None = None) -> dict:
    """XGBoost bootstrap ensemble in place of the GP: run_rf's loop with the
    forest swapped out (UCB on the ensemble spread, Kriging Believer batches,
    points already chosen in the current batch masked out)."""
    kappa = settings["kappa"] if kappa is None else kappa
    df, target, columns = ds.df, ds.target, ds.columns

    initial = draw_initial_set(ds, settings, RandomState(seed))
    train_indices = df.loc[initial].sample(frac=1, random_state=seed).index
    test_indices = df.loc[~df.index.isin(initial)].sample(frac=1, random_state=seed + 1).index.to_numpy()

    X_train, y_train = df.loc[train_indices, columns].values, df.loc[train_indices, target].values
    X_test, y_test = df.loc[test_indices, columns].values, df.loc[test_indices, target].values

    batches = []
    for _ in range(settings["num_batches"]):
        if len(X_test) == 0:
            break
        model = _xgb_fit(X_train, y_train, settings, seed)
        mean, std = _xgb_predict(model, X_test)
        batch_idxs, believed_X, believed_y = [], [], []
        for j in range(min(settings["batch_size"], len(X_test))):
            if j > 0:
                model = _xgb_fit(np.vstack([X_train, believed_X]),
                                 np.concatenate([y_train, believed_y]), settings, seed)
                mean, std = _xgb_predict(model, X_test)
            scores = mean + kappa * std
            scores[batch_idxs] = -np.inf
            idx_max = int(np.argmax(scores))
            batch_idxs.append(idx_max)
            believed_X.append(X_test[idx_max])
            believed_y.append(mean[idx_max])

        batches.append(test_indices[batch_idxs])
        X_train = np.vstack([X_train, X_test[batch_idxs]])
        y_train = np.concatenate([y_train, y_test[batch_idxs]])
        X_test = np.delete(X_test, batch_idxs, axis=0)
        y_test = np.delete(y_test, batch_idxs, axis=0)
        test_indices = np.delete(test_indices, batch_idxs, axis=0)

    s = {**XGB_DEFAULTS, **settings}
    params = {"kappa": kappa, **{k: s[k] for k in XGB_DEFAULTS}}
    return _result(ds, "xgb", seed, params, train_indices, batches)


STRATEGIES = {
    "random": run_random,
    "ucb": run_ucb,
    "ei": run_ei,
    "rf": run_rf,
    "xgb": run_xgb,
}
