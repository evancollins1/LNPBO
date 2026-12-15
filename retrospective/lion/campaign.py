"""Greedy active learning with a LiON-style chemprop MPNN.

One campaign mirrors the random and BO arms of the retrospective benchmark:
start from the same initial set of LNPs for a given seed, then at each batch
train a chemprop model on everything labeled so far, predict the remaining
pool, and take the BATCH_SIZE highest predicted LNPs.

Needs chemprop 1.7.0, so run this in the `lnp_ml` conda env (Python 3.8).
Only pandas, numpy and pyyaml are imported here, so this module does not
depend on the `benchmark` package or on bayes_opt.
"""
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RETROSPECTIVE_ROOT = Path(__file__).resolve().parents[1]

# KW_2014 varies only the ionizable lipid: every formulation column (molar
# ratios, helper lipid, dose, cell line, cargo) is constant across the 1182
# rows, so there are no useful extra features and chemprop is trained on
# SMILES alone. write_chemprop_inputs can still write an extra_x file for
# datasets where that is not true.
DEFAULT_SMILES_COLUMN = "IL_SMILES"


def load_settings(path=None) -> dict:
    path = Path(path) if path else RETROSPECTIVE_ROOT / "configs" / "lion.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(settings: dict) -> pd.DataFrame:
    """Read the processed CSV with its default RangeIndex, as the BO code does."""
    data_path = Path(settings["data_path"])
    if not data_path.is_absolute():
        data_path = (RETROSPECTIVE_ROOT / data_path).resolve()
    return pd.read_csv(data_path)


def draw_initial_set(y: pd.Series, seed: int, settings: dict) -> np.ndarray:
    """The same batch-0 LNPs the random and BO arms get for this seed.

    Eligible LNPs are those with y <= min + cutoff/100 * (max - min): 75% of the
    target's *range*, not its 75th percentile. Matches
    benchmark.initialization.draw_initial_set with init_scheme="lower_range".
    """
    threshold = y.min() + (settings["init_cutoff_pct"] / 100) * (y.max() - y.min())
    eligible = y.index[y <= threshold]
    return np.random.RandomState(seed).choice(eligible, size=settings["initial_size"], replace=False)


def write_chemprop_inputs(out_dir: Path, df: pd.DataFrame, indices, target: str,
                          extra_x_columns=None, prefix="train",
                          smiles_column: str = DEFAULT_SMILES_COLUMN) -> dict:
    """Write the chemprop input files for a set of rows, LNPDB style."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = df.loc[indices]
    paths = {"data": out_dir / f"{prefix}.csv", "weights": out_dir / f"{prefix}_weights.csv"}

    rows[[smiles_column, target]].to_csv(paths["data"], index=False)
    # Every measurement counts equally here; the column exists so the files
    # match the LNPDB layout.
    pd.DataFrame({"Sample_weight": np.ones(len(rows), dtype=int)}).to_csv(paths["weights"], index=False)

    if extra_x_columns:
        paths["extra_x"] = out_dir / f"{prefix}_extra_x.csv"
        rows[extra_x_columns].to_csv(paths["extra_x"], index=False)
    return paths


def _run(cmd, log_path: Path):
    with open(log_path, "w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        with open(log_path) as log:
            tail = "".join(log.readlines()[-25:])
        raise RuntimeError(f"{cmd[0]} failed (exit {completed.returncode}):\n{tail}")


def train_model(work_dir: Path, train_paths: dict, val_paths: dict, target: str,
                settings: dict, seed: int) -> Path:
    """Train one chemprop model; returns the checkpoint directory."""
    save_dir = work_dir / "trained_model_checkpoints"
    cmd = [
        settings.get("chemprop_train", "chemprop_train"),
        "--dataset_type", "regression",
        "--data_path", str(train_paths["data"]),
        "--data_weights_path", str(train_paths["weights"]),
        # chemprop always needs a validation and a test path; see VAL_MODE in
        # the notebook for what these point at.
        "--separate_val_path", str(val_paths["data"]),
        "--separate_test_path", str(val_paths["data"]),
        "--save_dir", str(save_dir),
        "--smiles_columns", settings.get("smiles_column", DEFAULT_SMILES_COLUMN),
        "--target_columns", target,
        "--epochs", str(settings["epochs"]),
        "--ensemble_size", str(settings["ensemble_size"]),
        "--seed", str(seed),
        "--pytorch_seed", str(seed),
        "--num_workers", "0",
        "--quiet",
    ]
    if "extra_x" in train_paths:
        cmd += ["--features_path", str(train_paths["extra_x"]),
                "--separate_val_features_path", str(val_paths["extra_x"]),
                "--separate_test_features_path", str(val_paths["extra_x"])]
    if settings.get("config_path"):
        cmd += ["--config_path", str(settings["config_path"])]
    if settings.get("extra_train_args"):
        cmd += list(settings["extra_train_args"])
    _run(cmd, work_dir / "train.log")
    return save_dir


def predict(work_dir: Path, checkpoint_dir: Path, pool_paths: dict, target: str,
            settings: dict) -> np.ndarray:
    """Predicted target for every row of the pool file, in file order."""
    preds_path = work_dir / "preds.csv"
    cmd = [
        settings.get("chemprop_predict", "chemprop_predict"),
        "--checkpoint_dir", str(checkpoint_dir),
        "--test_path", str(pool_paths["data"]),
        "--preds_path", str(preds_path),
        "--smiles_columns", settings.get("smiles_column", DEFAULT_SMILES_COLUMN),
        "--num_workers", "0",
    ]
    if "extra_x" in pool_paths:
        cmd += ["--features_path", str(pool_paths["extra_x"])]
    _run(cmd, work_dir / "predict.log")
    preds = pd.read_csv(preds_path)
    return preds[target].to_numpy(dtype=float)


def run_campaign(df: pd.DataFrame, seed: int, settings: dict, work_root=None,
                 keep_work=False, verbose=True) -> dict:
    """One greedy LiON campaign. Returns the picked df indices per batch."""
    target = settings["target"]
    extra_x_columns = settings.get("extra_x_columns") or None
    smiles_column = settings.get("smiles_column", DEFAULT_SMILES_COLUMN)
    y = df[target]

    initial = draw_initial_set(y, seed, settings)
    labeled = list(initial)
    pool = df.index[~df.index.isin(labeled)].to_numpy()

    work_root = Path(work_root) if work_root else Path(tempfile.mkdtemp(prefix=f"lion_seed{seed}_"))
    batches, timings = [], []

    for batch_idx in range(1, settings["num_batches"] + 1):
        started = time.time()
        work_dir = work_root / f"batch_{batch_idx:02d}"
        work_dir.mkdir(parents=True, exist_ok=True)

        if settings["val_mode"] == "all":
            # Train on every labeled LNP; validation points at the same file, so
            # chemprop's epoch selection is in-sample (effectively a fixed budget).
            train_idx, val_idx = labeled, labeled
        elif settings["val_mode"] == "holdout":
            # Random val split, redrawn each batch, for honest early stopping.
            rng = np.random.RandomState(seed * 1000 + batch_idx)
            shuffled = rng.permutation(labeled)
            n_val = max(2, round(settings["val_fraction"] * len(shuffled)))
            val_idx, train_idx = list(shuffled[:n_val]), list(shuffled[n_val:])
        else:
            raise ValueError(f"Unknown val_mode {settings['val_mode']!r}")

        train_paths = write_chemprop_inputs(work_dir, df, train_idx, target, extra_x_columns, "train", smiles_column)
        val_paths = (train_paths if val_idx is train_idx
                     else write_chemprop_inputs(work_dir, df, val_idx, target, extra_x_columns, "val", smiles_column))
        pool_paths = write_chemprop_inputs(work_dir, df, pool, target, extra_x_columns, "pool", smiles_column)

        checkpoint_dir = train_model(work_dir, train_paths, val_paths, target, settings, seed)
        preds = predict(work_dir, checkpoint_dir, pool_paths, target, settings)

        # Greedy: the highest predicted LNPs, no uncertainty term.
        order = np.argsort(-preds, kind="stable")[: settings["batch_size"]]
        picks = pool[order]

        batches.append([int(i) for i in picks])
        labeled = labeled + list(picks)
        pool = np.setdiff1d(pool, picks, assume_unique=True)
        timings.append(round(time.time() - started, 1))
        if verbose:
            best = y.loc[labeled].max()
            print(f"  seed {seed} batch {batch_idx:2d}: {timings[-1]:6.1f}s  "
                  f"picked max {y.loc[picks].max():.3f}  best so far {best:.3f}", flush=True)
        if not keep_work:
            shutil.rmtree(work_dir, ignore_errors=True)

    if not keep_work:
        shutil.rmtree(work_root, ignore_errors=True)

    return {
        "dataset": settings.get("name", "KW_2014"),
        "strategy": "lion_greedy",
        "seed": int(seed),
        "params": {k: settings[k] for k in ("val_mode", "epochs", "ensemble_size")},
        "initial": [int(i) for i in initial],
        "batches": batches,
        "seconds_per_batch": timings,
        "settings": {k: v for k, v in settings.items() if k != "extra_x_columns"},
    }


def run_seeds(df: pd.DataFrame, seeds, settings: dict, out_dir, overwrite=False, verbose=True) -> list:
    """Run one campaign per seed, saving results/<...>/seed_NNN.json as it goes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        path = out_dir / f"seed_{seed:03d}.json"
        if path.exists() and not overwrite:
            with open(path) as f:
                runs.append(json.load(f))
            continue
        if verbose:
            print(f"seed {seed}", flush=True)
        run = run_campaign(df, seed, settings, verbose=verbose)
        with open(path, "w") as f:
            json.dump(run, f)
        runs.append(run)
    return sorted(runs, key=lambda r: r["seed"])


def top_n_mean_curve(run: dict, y: pd.Series, n: int) -> np.ndarray:
    """Mean of the n best values found so far, per batch (the Figure 2 metric)."""
    labeled = list(run["initial"])
    curve = [np.mean(np.sort(y.loc[labeled].to_numpy())[-n:])]
    for batch in run["batches"]:
        labeled = labeled + list(batch)
        curve.append(np.mean(np.sort(y.loc[labeled].to_numpy())[-n:]))
    return np.array(curve)


def cumulative_best_curve(run: dict, y: pd.Series) -> np.ndarray:
    labeled = list(run["initial"])
    curve = [y.loc[labeled].max()]
    for batch in run["batches"]:
        labeled = labeled + list(batch)
        curve.append(y.loc[labeled].max())
    return np.array(curve)
