"""Round-by-round optimization of a live formulation campaign.

One round: fit a GP to every formulation measured so far, then draw a batch of
`batch_size` new formulations with UCB and Kriging Believer batching, and map
each suggestion back to lipid identities and molar ratios that can actually be
made.

Unlike the discrete-pool workflow in :mod:`LNPBO.optimization.discrete`, the
molar ratios here are continuous, so the optimizer proposes formulations that
are in no existing pool; only the component (lipid) choices are snapped back to
the library. This is the loop used for the prospective LEAP campaign; the
retrospective counterpart, which scores a fixed pool of already-measured LNPs,
is in ``retrospective/``.

    from LNPBO.optimization.campaign import load_config, load_measured, propose_next_round

    config = load_config("my_campaign.yaml")          # search space and fixed ratios
    measured = load_measured("rounds_so_far.csv", config)
    batch = propose_next_round(measured, config, round_number=0, batch_size=23)
    batch.to_csv("round1.csv", index=False)

``round_number`` is the last round that has results, as in the campaign
notebooks; it enters the random state, so re-running a round reproduces it.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from bayes_opt import BayesianOptimization, acquisition
from sklearn.preprocessing import MinMaxScaler

from ..space.parameters import ComponentParameter, DiscreteParameter, MixtureRatiosParameter
from .acquisition import KrigingBeliever

# Tolerance for matching a suggested feature vector back to a library component.
ROUND_DECIMALS = 5

# The LEAP campaign's own settings, as its rounds were run.
DEFAULT_KAPPA = 5.0
DEFAULT_GP_ALPHA = 0.01
DEFAULT_GP_RESTARTS = 20
DEFAULT_BATCH_SIZE = 23


def load_config(path) -> dict:
    """Read a campaign config (YAML) and remember where it came from."""
    path = Path(path)
    with open(path) as f:
        config = yaml.safe_load(f)
    config["config_file"] = str(path)
    return config


def load_measured(path, config: dict, require_target: bool = True) -> pd.DataFrame:
    """Read the measured formulations, dropping rows whose target is still blank."""
    df = pd.read_csv(path)
    if require_target:
        df = df[df[config["target"]].notna()].reset_index(drop=True)
    return df


def scaled_columns(config: dict) -> list:
    """Feature columns that are min-max scaled (everything but the mixture ratios)."""
    columns = []
    for parameter in config["parameters"]:
        if parameter["type"] != "MixtureRatiosParameter":
            columns.extend(parameter["columns"])
    return columns


def _ordered_columns(config: dict, pbounds: dict) -> list:
    """Feature columns in the order the optimizer reads them (pbounds is name-sorted)."""
    columns = []
    for name in sorted(pbounds):
        for parameter in config["parameters"]:
            if parameter["name"] == name:
                columns.extend(parameter["columns"])
    return columns


def build_search_space(config: dict, df: pd.DataFrame):
    """Return ``(pbounds, columns)`` for an already-scaled dataframe.

    ComponentParameter options are the distinct component feature vectors present
    in the data, so a suggestion can only use a lipid the library contains.
    MixtureRatiosParameter is continuous: its bounds are the observed per-column
    range and it sums to ``1 - fixed_molratios`` (the PEG ratio is usually held
    fixed and excluded from the simplex).
    """
    fixed_total = float(sum((config.get("fixed_molratios") or {}).values()))
    pbounds = {}
    for parameter in config["parameters"]:
        name, columns = parameter["name"], parameter["columns"]
        if parameter["type"] == "ComponentParameter":
            stringified = df[columns].astype(str).agg("_".join, axis=1)
            encoded = pd.get_dummies(stringified)
            valid_options = np.stack(
                encoded.columns.str.split("_").to_series().apply(lambda x: [float(i) for i in x]).values
            )
            domain = np.stack([valid_options.min(axis=0), valid_options.max(axis=0)], axis=1)
            pbounds[name] = ComponentParameter(name, domain, valid_options)
        elif parameter["type"] == "DiscreteParameter":
            if len(columns) > 1:
                raise ValueError("DiscreteParameter with more than one column is not supported")
            pbounds[name] = DiscreteParameter(name, np.unique(df[columns[0]]))
        elif parameter["type"] == "MixtureRatiosParameter":
            bounds = np.array([[df[c].min(), df[c].max()] for c in columns])
            pbounds[name] = MixtureRatiosParameter(name, len(columns), bounds=bounds,
                                                   sum_to=1.0 - fixed_total)
        else:
            raise ValueError(f"Unknown parameter type {parameter['type']}")
    pbounds = dict(sorted(pbounds.items(), key=lambda kv: kv[0]))
    return pbounds, _ordered_columns(config, pbounds)


def fit_surrogate(measured: pd.DataFrame, config: dict, round_number: int = 0,
                  kappa: float = DEFAULT_KAPPA, gp_alpha: float = DEFAULT_GP_ALPHA,
                  gp_n_restarts: int = DEFAULT_GP_RESTARTS, random_state_seed: int = 1,
                  fit_gp: bool = True):
    """Fit the GP on every measured formulation.

    Returns ``(optimizer, scaler, columns)``. The GP's length scales and signal
    variance are fit by maximizing the log marginal likelihood with
    `gp_n_restarts` restarts; `gp_alpha` is the kernel-diagonal term, acting as
    both the observation noise and the jitter that keeps the kernel matrix
    positive definite.

    `fit_gp=False` registers the observations without fitting, which is what
    `propose_next_round` wants: the first `suggest()` fits the GP itself, and
    fitting beforehand would draw from the same RNG and shift the batch.
    """
    df = measured.copy()
    to_scale = scaled_columns(config)
    scaler = MinMaxScaler()
    df[to_scale] = scaler.fit_transform(df[to_scale])

    pbounds, columns = build_search_space(config, df)
    X, y = df[columns].values, df[config["target"]].values

    batch_seed = random_state_seed + round_number
    acq = KrigingBeliever(
        acquisition.UpperConfidenceBound(kappa=kappa, random_state=batch_seed),
        random_state=batch_seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer = BayesianOptimization(
            f=None,
            pbounds=pbounds,
            acquisition_function=acq,
            verbose=0,
            random_state=batch_seed,
            allow_duplicate_points=False,
        )
        optimizer.set_gp_params(alpha=gp_alpha, n_restarts_optimizer=gp_n_restarts)
        for point, value in zip(X, y):
            optimizer.register(point, value)
        if fit_gp:
            acq._fit_gp(optimizer._gp, optimizer._space)
    return optimizer, scaler, columns


def _component_lookup(measured: pd.DataFrame, parameter: dict):
    """``(id column, {rounded feature tuple: component id})`` for one ComponentParameter.

    The id column comes from the parameter's ``id_column``, or from its column
    prefix (``helperlipid_mfp_pc1`` -> ``helperlipid_id``).
    """
    id_column = parameter.get("id_column")
    if not id_column:
        prefix = parameter["columns"][0].split("_")[0]
        id_column = f"{prefix}_id"
    if id_column not in measured.columns:
        return None, None
    table = (measured[[*parameter["columns"], id_column]]
             .round(ROUND_DECIMALS)
             .drop_duplicates(subset=parameter["columns"]))
    return id_column, table.set_index(parameter["columns"])[id_column].to_dict()


def propose_next_round(measured: pd.DataFrame, config: dict, round_number: int,
                       batch_size: int = DEFAULT_BATCH_SIZE, kappa: float = DEFAULT_KAPPA,
                       gp_alpha: float = DEFAULT_GP_ALPHA,
                       gp_n_restarts: int = DEFAULT_GP_RESTARTS,
                       random_state_seed: int = 1, progress: bool = True) -> pd.DataFrame:
    """Suggest `batch_size` formulations for the round after `round_number`.

    Returns one row per suggestion in the original (unscaled) units, with any
    fixed molar ratios filled in and the component ids resolved back to library
    names.
    """
    optimizer, scaler, columns = fit_surrogate(
        measured, config, round_number, kappa, gp_alpha, gp_n_restarts, random_state_seed,
        fit_gp=False)

    iterator = range(batch_size)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Selecting LNP formulations")
        except ImportError:
            pass

    suggestions = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in iterator:
            # KrigingBeliever keeps the picks made so far in this round as
            # hallucinated observations, so the batch spreads out instead of
            # collapsing onto one acquisition maximum.
            point = optimizer.suggest()
            suggestions.append(dict(zip(columns, optimizer.space.params_to_array(point))))

    batch = pd.DataFrame(suggestions)
    to_scale = scaled_columns(config)
    batch[to_scale] = scaler.inverse_transform(batch[to_scale])
    for column, value in (config.get("fixed_molratios") or {}).items():
        batch[column] = value

    id_columns = []
    for parameter in config["parameters"]:
        if parameter["type"] != "ComponentParameter":
            continue
        id_column, mapping = _component_lookup(measured, parameter)
        if mapping is None:
            continue
        keys = batch[parameter["columns"]].round(ROUND_DECIMALS)
        batch[id_column] = [mapping.get(tuple(row)) for row in keys.to_numpy()]
        id_columns.append(id_column)
        if batch[id_column].isna().any():
            n = int(batch[id_column].isna().sum())
            warnings.warn(f"{n} suggestion(s) did not match a known {id_column}; "
                          "check that the component features were not rescaled between rounds",
                          stacklevel=2)

    batch.insert(0, "round", round_number + 1)
    ordered = ["round", *id_columns] + [c for c in batch.columns if c not in ("round", *id_columns)]
    return batch[ordered]


def predict(optimizer, points: pd.DataFrame, columns, scaler=None, to_scale=None):
    """Posterior mean and standard deviation of a fitted GP at given formulations.

    Pass `scaler` and `to_scale` when `points` is in original units.
    """
    points = points.copy()
    if scaler is not None and to_scale:
        points[to_scale] = scaler.transform(points[to_scale])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optimizer._gp.predict(points[columns].to_numpy(dtype=float), return_std=True)
