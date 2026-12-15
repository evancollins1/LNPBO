"""Dataset configs, feature scaling, and the BO search space for the benchmark.

A dataset config lists the parameters the optimizer sees. A ComponentParameter
may give its feature columns either explicitly::

    - name: ionizablelipid_structure_pca
      type: ComponentParameter
      columns: [lion_fp_PC1, lion_fp_PC2, lion_fp_PC3]

or as one or more *families* of numbered columns, which is what makes the number
of fingerprint features a run-time knob::

    - name: ionizablelipid_structure_pca
      type: ComponentParameter
      families:
        - {prefix: lion_fp_PC, n: 20}

Either form can then be truncated from the command line with
``--features lion_fp_PC=6`` (see ``apply_feature_overrides``).
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MinMaxScaler

from ._paths import CONFIG_DIR, RETROSPECTIVE_ROOT, ensure_lnpbo_importable

ensure_lnpbo_importable()

from LNPBO.space.parameters import (
    ComponentParameter,
    DiscreteParameter,
    MixtureRatiosParameter,
)

_TRAILING_NUMBER = re.compile(r"^(?P<prefix>.*?)(?P<number>\d+)$")


def _resolve(path) -> Path:
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (RETROSPECTIVE_ROOT / path).resolve()


def load_settings(dataset_config: dict, overrides: dict | None = None) -> dict:
    """Benchmark defaults, then the dataset's `benchmark:` block, then overrides."""
    with open(CONFIG_DIR / "benchmark.yaml") as f:
        settings = yaml.safe_load(f)
    settings.update(dataset_config.get("benchmark", {}))
    settings.update(overrides or {})
    return settings


def _expand_families(parameter: dict) -> dict:
    """Turn a `families:` block into an explicit `columns:` list."""
    if "columns" in parameter:
        return parameter
    families = parameter.get("families")
    if not families:
        raise ValueError(f"Parameter {parameter.get('name')!r} has neither columns nor families")
    columns = []
    for family in families:
        start = int(family.get("start", 1))
        columns.extend(f"{family['prefix']}{i}" for i in range(start, start + int(family["n"])))
    parameter = dict(parameter)
    parameter["columns"] = columns
    return parameter


def apply_feature_overrides(config: dict, overrides: dict | None) -> dict:
    """Keep only the first N columns of each named feature family.

    `overrides` maps a column prefix to a count, e.g. ``{"lion_fp_PC": 6}`` or
    ``{"helperlipid_mfp_pc": 2, "helperlipid_mordred_pc": 2}``. A prefix is
    matched against each column name with its trailing number stripped, so this
    works whether the config spelled the columns out or used `families:`.
    Columns that no family matches are left alone. Setting a count of 0 drops
    the family; dropping every column of a parameter drops the parameter.
    """
    if not overrides:
        return config
    unseen = set(overrides)
    parameters = []
    for parameter in config["parameters"]:
        kept, counts = [], {}
        for column in parameter["columns"]:
            match = _TRAILING_NUMBER.match(column)
            prefix = match.group("prefix") if match else column
            if prefix not in overrides:
                kept.append(column)
                continue
            unseen.discard(prefix)
            counts[prefix] = counts.get(prefix, 0) + 1
            if counts[prefix] <= int(overrides[prefix]):
                kept.append(column)
        for prefix, limit in overrides.items():
            have = counts.get(prefix)
            if have is not None and have < int(limit):
                raise ValueError(
                    f"--features {prefix}={limit} but {parameter['name']} only has {have} such columns"
                )
        if kept:
            parameters.append({**parameter, "columns": kept})
    if unseen:
        raise ValueError(f"No feature columns match {sorted(unseen)}")
    config = dict(config)
    config["parameters"] = parameters
    config["feature_overrides"] = {k: int(v) for k, v in sorted(overrides.items())}
    return config


def load_config(name_or_path, feature_overrides: dict | None = None) -> dict:
    """Load a dataset config by name (e.g. "KW_2014") or path.

    The config's data `path` is resolved relative to the config file.
    """
    candidate = CONFIG_DIR / "datasets" / f"{name_or_path}.yaml"
    path = candidate if candidate.exists() else _resolve(name_or_path)
    with open(path) as f:
        config = yaml.safe_load(f)
    data_path = Path(config["path"])
    if not data_path.is_absolute():
        data_path = (path.parent / data_path).resolve()
    config["path"] = str(data_path)
    config["config_file"] = str(path)
    config["parameters"] = [_expand_families(p) for p in config["parameters"]]
    return apply_feature_overrides(config, feature_overrides)


def load_dataframe(config: dict) -> pd.DataFrame:
    """Read the dataset and min-max scale every non-mixture parameter column."""
    df = pd.read_csv(config["path"])
    missing = [c for p in config["parameters"] for c in p["columns"] if c not in df.columns]
    if missing:
        raise KeyError(f"{Path(config['path']).name} is missing feature columns: {missing}")
    to_scale = []
    for parameter in config["parameters"]:
        if parameter["type"] != "MixtureRatiosParameter":
            to_scale.extend(parameter["columns"])
    df[to_scale] = MinMaxScaler().fit_transform(df[to_scale])
    return df


def build_search_space(config: dict, df: pd.DataFrame):
    """Return (pbounds, columns).

    pbounds is sorted by parameter name, because the optimizer sorts its
    parameters internally; columns lists the feature columns in that order.
    """
    pbounds = {}
    for parameter in config["parameters"]:
        if parameter["type"] == "ComponentParameter":
            p_stringified = df[parameter["columns"]].astype(str).agg("_".join, axis=1)
            encoded = pd.get_dummies(p_stringified)
            valid_options = np.stack(
                encoded.columns.str.split("_").to_series().apply(lambda x: [float(i) for i in x]).values
            )
            domain = np.stack([valid_options.min(axis=0), valid_options.max(axis=0)], axis=1)
            pbounds[parameter["name"]] = ComponentParameter(parameter["name"], domain, valid_options)
        elif parameter["type"] == "DiscreteParameter":
            if len(parameter["columns"]) > 1:
                raise ValueError("DiscreteParameter with more than one column is not supported")
            pbounds[parameter["name"]] = DiscreteParameter(
                parameter["name"], np.unique(df[parameter["columns"][0]])
            )
        elif parameter["type"] == "MixtureRatiosParameter":
            pbounds[parameter["name"]] = MixtureRatiosParameter(parameter["name"], len(parameter["columns"]))
        else:
            raise ValueError(f"Unknown parameter type {parameter['type']}")

    pbounds = dict(sorted(pbounds.items(), key=lambda x: x[0]))
    columns = []
    for name in pbounds:
        for p in config["parameters"]:
            if p["name"] == name:
                columns.extend(p["columns"])
    return pbounds, columns


@dataclass
class Dataset:
    config: dict
    df: pd.DataFrame
    pbounds: dict
    columns: list

    @property
    def name(self) -> str:
        return self.config["name"]

    @property
    def target(self) -> str:
        return self.config["target"]

    @property
    def y(self) -> pd.Series:
        return self.df[self.target]

    def top_n_indices(self, n: int) -> np.ndarray:
        """df indices of the n best LNPs in the whole dataset."""
        return self.y.nlargest(n).index.to_numpy()


def load_dataset(name_or_path, feature_overrides: dict | None = None) -> Dataset:
    config = load_config(name_or_path, feature_overrides)
    df = load_dataframe(config)
    pbounds, columns = build_search_space(config, df)
    return Dataset(config, df, pbounds, columns)
