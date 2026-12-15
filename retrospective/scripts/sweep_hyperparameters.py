"""kappa x alpha sweep on one dataset, then transfer of the selected cell to another.

Tune GP-UCB's exploration weight kappa and the GP's kernel-diagonal term alpha on
one dataset, pick the best cell by a rule fixed in advance, then run that cell
unchanged on a dataset the sweep never saw.

    tune:     YZ_2022, 5 kappas x 8 alphas, seeds 1-10
    transfer: KW_2014, the selected cell and the reference default, seeds 1-30

Selection rule, fixed before any result is looked at:
  1. largest area under the median (over seeds) top-5-mean curve, batches 0-15
     (trapezoid rule, unit spacing);
  2. ties: more seeds that find all five top LNPs within the budget;
  3. then the smaller median batch at which those seeds found them;
  4. then the cell nearest the reference default in log10 distance.
The area rewards finding good LNPs early, which the final value alone cannot
separate (many settings reach the ceiling by the last batch).

The GP's own hyperparameters are not swept: the Matern 5/2 length scales and the
signal variance are fit by maximizing the log marginal likelihood at every batch.
kappa parameterizes the decision policy and so has no marginal-likelihood
estimate; alpha doubles as the numerical jitter and is held on the grid so that
every arm compared sees the same regularization floor.

    python scripts/sweep_hyperparameters.py --stage all --n-jobs 8

Each seed is saved as soon as it finishes, so an interrupted run resumes where it
stopped. Results go to results/<dataset>/ucb_gp_alpha=<a>_kappa=<k>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import load_dataset, load_settings, metrics
from benchmark.runner import RESULTS_DIR, load_results, run_label
from benchmark.strategies import STRATEGIES

KAPPAS = [0.01, 1, 5, 10, 30]
ALPHAS = [1e-8, 1e-6, 1e-4, 0.01, 0.1, 0.2, 0.3, 0.5]
TUNE_DATASET, TUNE_SEEDS = "YZ_2022", range(1, 11)
TEST_DATASET, TEST_SEEDS = "KW_2014", range(1, 31)
# Reference cell the selected one is compared against (and the last tie-break).
DEFAULT = (1, 1e-6)
TOP_N = 5
# np.trapz was removed in NumPy 2.0 and np.trapezoid does not exist before 1.22.
TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def folder(dataset, kappa, alpha) -> Path:
    return RESULTS_DIR / dataset / run_label("ucb", {"kappa": kappa, "gp_alpha": alpha})


def _run_and_save(dataset, kappa, alpha, seed):
    out = folder(dataset, kappa, alpha)
    path = out / f"seed_{seed:03d}.json"
    if path.exists():
        return
    ds = load_dataset(dataset)
    settings = load_settings(ds.config, {"gp_alpha": alpha})
    run = STRATEGIES["ucb"](ds, seed, settings, kappa=kappa)
    run["settings"] = settings
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run))
    tmp.rename(path)
    print(time.strftime("%T"), dataset, f"kappa={kappa} alpha={alpha} seed {seed} saved", flush=True)


def run_jobs(dataset, pairs, seeds, n_jobs=8):
    from joblib import Parallel, delayed
    for kappa, alpha in pairs:
        folder(dataset, kappa, alpha).mkdir(parents=True, exist_ok=True)
    jobs = [(k, a, s) for k, a in pairs for s in seeds]
    Parallel(n_jobs=n_jobs)(delayed(_run_and_save)(dataset, k, a, s) for k, a, s in jobs)


def curves(dataset, kappa, alpha, seeds, top_n=TOP_N):
    """(top-n mean, cumulative best, batches to find the top n), one row per seed."""
    ds = load_dataset(dataset)
    runs = load_results(folder(dataset, kappa, alpha), seeds)
    missing = sorted(set(seeds) - {r["seed"] for r in runs})
    if missing:
        raise FileNotFoundError(f"{dataset} kappa={kappa} alpha={alpha}: missing seeds {missing}")
    top = ds.top_n_indices(top_n)
    return (np.array([metrics.top_n_mean_curve(r, ds.y, top_n) for r in runs]),
            np.array([metrics.cumulative_best_curve(r, ds.y) for r in runs]),
            np.array([metrics.batches_to_find(r, top) for r in runs], dtype=float))


def score_grid(dataset=TUNE_DATASET, seeds=TUNE_SEEDS, kappas=KAPPAS, alphas=ALPHAS):
    """{(kappa, alpha): {"auc", "final_median", "n_found", "median_batch", ...}}."""
    table = {}
    for kappa in kappas:
        for alpha in alphas:
            top5, best, found = curves(dataset, kappa, alpha, seeds)
            hit = found[np.isfinite(found)]
            table[(kappa, alpha)] = {
                "auc": float(TRAPEZOID(np.median(top5, axis=0))),
                "final_median": float(np.median(top5[:, -1])),
                "n_found": len(hit),
                "median_batch": float(np.median(hit)) if len(hit) else np.inf,
                "top5": top5, "best": best, "batches_to_top5": found,
            }
    return table


def _log_distance(cell, default=DEFAULT):
    return float(np.hypot(np.log10(cell[0] / default[0]), np.log10(cell[1] / default[1])))


def ranking(table, default=DEFAULT):
    """Grid cells ordered by the pre-specified rule, best first."""
    return sorted(table, key=lambda c: (-round(table[c]["auc"], 8), -table[c]["n_found"],
                                        table[c]["median_batch"], _log_distance(c, default)))


def grid_summary_rows(table, order=None):
    order = order or ranking(table)
    return [{"rank": i + 1, "kappa": k, "alpha": a, "auc_of_median": round(table[(k, a)]["auc"], 4),
             "final_median": round(table[(k, a)]["final_median"], 4),
             "seeds_found_all": table[(k, a)]["n_found"],
             "median_batch_to_find": table[(k, a)]["median_batch"]}
            for i, (k, a) in enumerate(order)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["tune", "transfer", "report", "all"], default="all")
    p.add_argument("--n-jobs", type=int, default=8)
    args = p.parse_args()

    if args.stage in ("tune", "all"):
        print(time.strftime("%T"), "TUNE start", TUNE_DATASET, flush=True)
        run_jobs(TUNE_DATASET, [(k, a) for k in KAPPAS for a in ALPHAS], TUNE_SEEDS, args.n_jobs)

    table = score_grid()
    order = ranking(table)
    selected = order[0]
    print(time.strftime("%T"), "selected kappa, alpha =", selected,
          f"| default {DEFAULT} ranks {order.index(DEFAULT) + 1} of {len(order)}", flush=True)

    if args.stage in ("transfer", "all"):
        print(time.strftime("%T"), "TRANSFER start", TEST_DATASET, flush=True)
        run_jobs(TEST_DATASET, list(dict.fromkeys([selected, DEFAULT])), TEST_SEEDS, args.n_jobs)

    import csv
    out = RESULTS_DIR / f"grid_summary_{TUNE_DATASET}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = grid_summary_rows(table, order)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(time.strftime("%T"), "wrote", out, flush=True)


if __name__ == "__main__":
    main()
