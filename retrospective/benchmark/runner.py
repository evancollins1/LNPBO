"""Running a strategy over many seeds and saving/loading the results."""
import json
from pathlib import Path

from joblib import Parallel, delayed

from ._paths import RESULTS_DIR
from .data import load_dataset, load_settings
from .strategies import STRATEGIES

__all__ = ["RESULTS_DIR", "load_results", "run_label", "run_seeds"]


def run_label(strategy: str, params: dict) -> str:
    """Folder name for one strategy + parameter setting, e.g. "ucb_kappa=5"."""
    return "_".join([strategy] + [f"{k}={v}" for k, v in sorted(params.items())])


def _run_one(dataset_name, strategy, seed, settings, params, feature_overrides):
    ds = load_dataset(dataset_name, feature_overrides)  # each worker loads its own copy
    return STRATEGIES[strategy](ds, seed, settings, **params)


def run_seeds(dataset_name: str, strategy: str, seeds, settings_overrides=None,
              params=None, n_jobs: int = 1, out_dir=None, overwrite=False,
              feature_overrides=None) -> list[dict]:
    """Run `strategy` for each seed, saving one JSON per seed.

    Results go to results/<dataset>/<label>/seed_<NNN>.json, where label is the
    strategy plus its parameters, any overridden settings and any feature-count
    override (e.g. "ucb_gp_alpha=0.3_kappa=1", "ucb_kappa=1_nlion_fp_PC=6").
    Seeds whose file already exists are loaded rather than rerun unless
    overwrite=True.
    """
    params = dict(params or {})
    settings_overrides = dict(settings_overrides or {})
    feature_overrides = dict(feature_overrides or {})
    ds = load_dataset(dataset_name, feature_overrides)
    settings = load_settings(ds.config, settings_overrides)
    if strategy in ("ucb", "xgb") or (strategy == "rf" and not params.get("greedy")):
        params.setdefault("kappa", settings["kappa"])
    # Overridden settings and feature counts go in the folder name so different
    # setups never mix.
    feature_label = {f"n{prefix}": n for prefix, n in feature_overrides.items()}
    label = run_label(strategy, {**params, **settings_overrides, **feature_label})
    out_dir = Path(out_dir) if out_dir else RESULTS_DIR / dataset_name / label
    out_dir.mkdir(parents=True, exist_ok=True)

    def path(seed):
        return out_dir / f"seed_{seed:03d}.json"

    todo = [s for s in seeds if overwrite or not path(s).exists()]
    new = Parallel(n_jobs=n_jobs)(
        delayed(_run_one)(dataset_name, strategy, s, settings, params, feature_overrides) for s in todo
    )
    for run in new:
        run["settings"] = settings
        run["columns"] = list(ds.columns)
        with open(path(run["seed"]), "w") as f:
            json.dump(run, f)
    return load_results(out_dir, seeds)


def load_results(out_dir, seeds=None) -> list[dict]:
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob("seed_*.json"))
    runs = []
    for f in files:
        with open(f) as handle:
            runs.append(json.load(handle))
    if seeds is not None:
        wanted = set(seeds)
        runs = [r for r in runs if r["seed"] in wanted]
    return sorted(runs, key=lambda r: r["seed"])
