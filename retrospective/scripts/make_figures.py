"""Regenerate the retrospective figures and the arm-comparison table from saved runs.

Reads results/ only; nothing is rerun. Arms with no saved results are skipped
with a note, so this is useful well before every arm has finished.

    python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb --seeds 1 30 --n-jobs 8
    python scripts/run_benchmark.py --dataset YZ_2022 --strategy random --seeds 1 30
    python scripts/make_figures.py --datasets YZ_2022 --out figures/regenerated

Figures go to figures/regenerated/ by default, so the manuscript SVGs in
figures/ are not overwritten.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import load_dataset, metrics, plotting
from benchmark._paths import FIGURES_DIR, RESULTS_DIR, RETROSPECTIVE_ROOT
from benchmark.runner import load_results

# label -> (dataset config, results folder)
ARMS = {
    "YZ_2022": {
        "GP-UCB": ("YZ_2022", "ucb_kappa=1"),
        "RF-UCB": ("YZ_2022", "rf_kappa=1"),
        "RF (greedy)": ("YZ_2022", "rf_greedy=True"),
        "Random": ("YZ_2022", "random"),
    },
    "KW_2014": {
        "GP-UCB, LiON FPs": ("KW_2014", "ucb_kappa=1"),
        "GP-UCB, Morgan+Mordred FPs": ("KW_2014_mfp_mordred", "ucb_kappa=1"),
        "RF-UCB": ("KW_2014", "rf_kappa=1"),
        "RF (greedy)": ("KW_2014", "rf_greedy=True"),
        "LiON (greedy)": ("KW_2014", "lion_greedy_val=all_epochs=30"),
        "Random": ("KW_2014", "random"),
    },
}
YTICKS = {"YZ_2022": (2.5, 3, 3.5, 4)}


def collect(dataset: str, seeds, top_n: int = 5):
    """{label: {"curves", "batches_to_find"}} for every arm with saved results."""
    ds = load_dataset(dataset)
    top = ds.top_n_indices(top_n)
    found = {}
    for label, (config_name, folder) in ARMS[dataset].items():
        runs = load_results(RESULTS_DIR / config_name / folder, seeds)
        if not runs:
            print(f"  skipping {label}: no runs in results/{config_name}/{folder}")
            continue
        if len(runs) < len(list(seeds)):
            print(f"  {label}: only {len(runs)} of {len(list(seeds))} seeds")
        found[label] = {
            "seeds": [r["seed"] for r in runs],
            "initial": [sorted(r["initial"]) for r in runs],
            "curves": np.array([metrics.top_n_mean_curve(r, ds.y, top_n) for r in runs]),
            "batches_to_find": np.array([metrics.batches_to_find(r, top) for r in runs], dtype=float),
        }
    return ds, found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="*", default=sorted(ARMS))
    p.add_argument("--seeds", nargs=2, type=int, default=[1, 30], metavar=("FIRST", "LAST"))
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--out", default=None, help="output directory (default figures/regenerated)")
    args = p.parse_args()

    seeds = range(args.seeds[0], args.seeds[1] + 1)
    out_dir = Path(args.out) if args.out else FIGURES_DIR / "regenerated"
    if not out_dir.is_absolute():
        out_dir = RETROSPECTIVE_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset in args.datasets:
        print(dataset)
        ds, arms = collect(dataset, seeds, args.top_n)
        if not arms:
            continue
        ceiling = float(np.sort(ds.y.to_numpy())[-args.top_n:].mean())

        starts = {label: repr(d["initial"]) for label, d in arms.items()}
        if len(set(starts.values())) > 1:
            print("  note: arms do not all share the same batch 0 "
                  "(expected when they differ in seeds, initial size or init scheme)")

        summaries = {label: metrics.summarize(d["curves"]) for label, d in arms.items()}
        fig, _ = plotting.plot_median_band(
            summaries, ceiling, yticks=YTICKS.get(dataset),
            legend_fs=12 if len(summaries) > 3 else 18, top_first=True,
            save_path=out_dir / f"{dataset}_top{args.top_n}_mean_{len(seeds)}seeds.svg")
        fig.clf()

        fig, _ = plotting.plot_found_fraction(
            {label: d["batches_to_find"] for label, d in arms.items()},
            num_batches=arms[next(iter(arms))]["curves"].shape[1] - 1,
            save_path=out_dir / f"{dataset}_found_all{args.top_n}_{len(seeds)}seeds.svg")
        fig.clf()

        for label, d in arms.items():
            hit = d["batches_to_find"][np.isfinite(d["batches_to_find"])]
            rows.append({
                "dataset": dataset,
                "arm": label,
                "seeds": len(d["seeds"]),
                "auc_of_median": round(metrics.auc_of_median(d["curves"]), 2),
                f"seeds_found_all_top{args.top_n}": f"{len(hit)}/{len(d['batches_to_find'])}",
                "batch_median_reaches_ceiling": metrics.median_line_batch(d["curves"], ceiling),
                "batch_median_within_1pct": metrics.median_line_batch(d["curves"], ceiling, 0.99),
                "median_batch_to_find": float(np.median(hit)) if len(hit) else None,
            })

    if rows:
        table = out_dir / "arm_comparison.csv"
        with open(table, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", table)
    print("figures in", out_dir)


if __name__ == "__main__":
    main()
