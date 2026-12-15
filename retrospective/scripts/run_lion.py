"""Run the greedy LiON (chemprop MPNN) arm over a range of seeds.

chemprop 1.7.0 needs Python 3.8, so run this in its own environment (the
`lnp_ml` env in the paper's runs), not the one used for the other arms.

    python scripts/run_lion.py --seeds 1 30

One seed takes roughly 15 minutes, so 30 seeds is about 7 hours on one core.
Each seed is saved as soon as it finishes and seeds that already have a file are
skipped, so this is safe to interrupt, and several copies can share one results
folder. To use four cores, split the range and cap the threads per process:

    for r in "1 8" "9 15" "16 23" "24 30"; do
        OMP_NUM_THREADS=1 python scripts/run_lion.py --seeds $r &
    done; wait

Results: results/KW_2014/lion_greedy_val=<mode>_epochs=<n>/seed_<NNN>.json
"""
import argparse
import sys
from pathlib import Path

RETROSPECTIVE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RETROSPECTIVE_ROOT))

from lion import load_data, load_settings, run_seeds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"),
                   help="inclusive seed range")
    p.add_argument("--val-mode", choices=["all", "holdout"], default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--num-batches", type=int, default=None)
    p.add_argument("--threads", type=int, default=None,
                   help="torch threads per process; use 1 when running several copies")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    settings = load_settings()
    for key, value in [("val_mode", args.val_mode), ("epochs", args.epochs),
                       ("num_batches", args.num_batches)]:
        if value is not None:
            settings[key] = value

    label = f"lion_greedy_val={settings['val_mode']}_epochs={settings['epochs']}"
    out_dir = RETROSPECTIVE_ROOT / "results" / settings["name"] / label

    df = load_data(settings)
    runs = run_seeds(df, range(args.seeds[0], args.seeds[1] + 1), settings, out_dir,
                     overwrite=args.overwrite)
    print(f"{len(runs)} seeds in {out_dir}")


if __name__ == "__main__":
    main()
