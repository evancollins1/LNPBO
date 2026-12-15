"""Run one strategy on one dataset over a range of seeds.

Examples (from retrospective/):

    # Figure 2: GP-UCB with the selected hyperparameters, against random
    python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb --seeds 1 30 --n-jobs 8
    python scripts/run_benchmark.py --dataset YZ_2022 --strategy random --seeds 1 30

    # Supplementary Fig. 1 arms on KW_2014
    python scripts/run_benchmark.py --dataset KW_2014 --strategy ucb --seeds 1 30 --n-jobs 8
    python scripts/run_benchmark.py --dataset KW_2014_mfp_mordred --strategy ucb --seeds 1 30 --n-jobs 8
    python scripts/run_benchmark.py --dataset KW_2014 --strategy rf  --seeds 1 30 --n-jobs 8
    python scripts/run_benchmark.py --dataset KW_2014 --strategy rf  --greedy --seeds 1 30 --n-jobs 8

    # Fewer fingerprint features: 6 of the 20 LiON PCs, or 2+2 helper-lipid PCs
    python scripts/run_benchmark.py --dataset KW_2014 --strategy ucb --features lion_fp_PC=6 --seeds 1 30
    python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb \
        --features helperlipid_mfp_pc=2 helperlipid_mordred_pc=2 --seeds 1 30

    # A different hyperparameter cell, or a different batch-0 scheme
    python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb --kappa 0.01 --set gp_alpha=1e-8
    python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb --set init_scheme=space_filling

Results: results/<dataset>/<strategy>[_param=...]/seed_<NNN>.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import STRATEGIES, run_seeds
from benchmark._paths import CONFIG_DIR


def _cast(value: str):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="config name in configs/datasets, e.g. KW_2014")
    p.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    p.add_argument("--seeds", nargs=2, type=int, metavar=("FIRST", "LAST"), default=None,
                   help="inclusive seed range (default: `seeds` in configs/benchmark.yaml)")
    p.add_argument("--kappa", type=float, default=None, help="UCB weight (default from config)")
    p.add_argument("--xi", type=float, default=None, help="ei only: improvement margin")
    p.add_argument("--greedy", action="store_true",
                   help="rf only: take the highest predictions, with no uncertainty term")
    p.add_argument("--features", nargs="*", default=[], metavar="PREFIX=N",
                   help="keep only the first N columns of a feature family, "
                        "e.g. lion_fp_PC=6 or helperlipid_mfp_pc=2")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--overwrite", action="store_true", help="rerun seeds that already have results")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override settings, e.g. --set gp_alpha=1e-8 init_scheme=uniform num_batches=10")
    args = p.parse_args()

    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = _cast(value)

    feature_overrides = {}
    for item in args.features:
        prefix, count = item.split("=", 1)
        feature_overrides[prefix] = int(count)

    params = {}
    if args.kappa is not None and args.strategy in ("ucb", "rf", "xgb"):
        params["kappa"] = int(args.kappa) if args.kappa.is_integer() else args.kappa
    if args.xi is not None and args.strategy == "ei":
        params["xi"] = args.xi
    if args.greedy:
        if args.strategy != "rf":
            p.error("--greedy applies to --strategy rf")
        params["greedy"] = True

    if args.seeds:
        seeds = range(args.seeds[0], args.seeds[1] + 1)
    else:
        import yaml
        with open(CONFIG_DIR / "benchmark.yaml") as f:
            first, last = yaml.safe_load(f)["seeds"]
        seeds = range(first, last + 1)

    runs = run_seeds(args.dataset, args.strategy, seeds, overrides, params,
                     n_jobs=args.n_jobs, overwrite=args.overwrite,
                     feature_overrides=feature_overrides)
    print(f"{len(runs)} runs saved for {args.dataset} / {args.strategy} {params} {feature_overrides}")


if __name__ == "__main__":
    main()
