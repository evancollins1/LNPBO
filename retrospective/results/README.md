# Results

One JSON per seed, written by `scripts/run_benchmark.py`, `scripts/run_lion.py`
and `scripts/sweep_hyperparameters.py`:

```
results/<dataset config>/<strategy and parameters>/seed_<NNN>.json
```

for example `results/KW_2014/ucb_kappa=1/seed_007.json`. The folder name carries
the strategy, its parameters, any setting overridden with `--set` and any feature
count from `--features`, so runs with different setups never mix.

Each file records what the campaign picked, not what it scored:

| Key | Meaning |
|---|---|
| `initial` | row indices of batch 0, in draw order |
| `batches` | row indices picked in each later batch, in pick order |
| `seed`, `strategy`, `params`, `settings`, `columns` | how the run was configured |

Every curve and statistic is recomputed from those indices by
`benchmark/metrics.py`, so the analysis can change without rerunning anything.
Seeds already on disk are loaded instead of rerun, which makes a long run
resumable; `--overwrite` forces a rerun.

These files are not tracked in git. Reproduce them with the commands in
[../README.md](../README.md#running-it).
