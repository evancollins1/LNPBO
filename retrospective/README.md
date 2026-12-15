# Retrospective benchmark

Can batched Bayesian optimization recover the best LNPs in a published library
while measuring only a fraction of it? Each arm replays a library as if it had
been screened one batch at a time: a batch-0 set of ~10% of the library is drawn
(118 LNPs for KW_2014, 108 for YZ_2022), the arm picks the next 24 LNPs, their
already-published values are revealed, and the loop repeats for 15 batches. Because the values are known, every arm can be scored against the
library's true top five.

Two published datasets:

| Dataset | Config | LNPs | What varies | Readout |
|---|---|---|---|---|
| Kauffman et al. 2014 | `KW_2014` | 1182 | ionizable lipid only | FLuc RLU z-score |
| Zhu et al. 2022 (pDNA) | `YZ_2022` | 1080 | helper lipid, N:P ratio, molar ratios | log transfection z-score |
| Zhu et al. 2022 (mRNA) | `YZ_2022_mrna` | 1080 | as above | log transfection z-score |

The arms use the same optimizer code as a prospective campaign: the parameter
types come from `LNPBO.space.parameters` and the batch acquisition from
`LNPBO.optimization.acquisition.KrigingBeliever`. The difference between this
folder and the prospective loop in `LNPBO.optimization.campaign` is the search
space, not the optimizer — here a fixed pool of measured LNPs is scored, there
the mixture ratios are continuous and the suggestions are new formulations.

---

## Arms

| Arm | How to run it | What it does |
|---|---|---|
| **GP-UCB** | `--strategy ucb` | Matérn 5/2 GP, UCB acquisition, Kriging Believer batches. The main-figure arm. |
| **RF-UCB** | `--strategy rf` | Random forest (300 trees) in place of the GP; uncertainty is the spread across trees, same UCB rule and Kriging Believer batches. |
| **RF greedy** | `--strategy rf --greedy` | The LiON arm's selection rule with a forest: fit once per batch, take the 24 highest predictions, no uncertainty term. |
| **LiON greedy** | `scripts/run_lion.py` | chemprop MPNN trained on the ionizable-lipid SMILES, greedy on its predictions. Needs its own environment (see below). |
| **XGB-UCB** | `--strategy xgb` | Bootstrap ensemble of XGBoost regressors; spread across members plays the role of the forest's per-tree spread. |
| **GP-EI** | `--strategy ei` | Expected improvement instead of UCB (sensitivity arm). |
| **Random** | `--strategy random` | Uniform draws from the remaining pool — the baseline every arm is measured against. |

Every arm for a given seed starts from the same batch-0 LNPs, so the arms in one
figure are paired seed by seed.

### Molecular features

Which columns the surrogate sees is a property of the dataset config, so
comparing representations means comparing configs:

| Config | Features |
|---|---|
| `KW_2014` | the 20 LiON fingerprint PCs (`lion_fp_PC1..20`) |
| `KW_2014_mfp_mordred` | 3 Morgan-fingerprint PCs + 3 Mordred PCs for the ionizable lipid |
| `YZ_2022` | 3 Morgan + 3 Mordred helper-lipid PCs, N:P ratio, 4 molar ratios |

**The number of features is a command-line knob.** Each config declares its
feature columns as numbered families, and `--features PREFIX=N` keeps only the
first N of a family:

```bash
# 6 of the 20 LiON PCs
python scripts/run_benchmark.py --dataset KW_2014 --strategy ucb --features lion_fp_PC=6 --seeds 1 30

# 2 Morgan + 2 Mordred helper-lipid PCs instead of 3 + 3
python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb \
    --features helperlipid_mfp_pc=2 helperlipid_mordred_pc=2 --seeds 1 30

# no helper-lipid structure at all (ratios only)
python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb \
    --features helperlipid_mfp_pc=0 helperlipid_mordred_pc=0 --seeds 1 30
```

The count lands in the results folder name (`ucb_kappa=1_nlion_fp_PC=6`), so runs
with different feature counts never mix.

### Batch 0

Batch 0 is 10% of the library by default (108 LNPs for `YZ_2022`, 118 for
`KW_2014`); `initial_size` changes it. `init_scheme` chooses how those LNPs are
drawn, at whatever size:

- `lower_range` (default) — random among LNPs below `min + 75% × (max − min)` of
  the target. Uses measured values; stands in for a screen that starts from
  unremarkable formulations.
- `uniform` — uniform draw from the whole library. The top LNPs can land in batch 0.
- `space_filling` — greedy farthest-point selection in the surrogate's feature
  space. Uses no labels, so it is what an operator could actually do first.

```bash
python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb --set init_scheme=space_filling
python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb --set initial_size=54   # 5% instead of 10%
```

---

## Running it

```bash
cd retrospective

# Figure 2: GP-UCB against random, both datasets, 30 seeds
python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb    --seeds 1 30 --n-jobs 8
python scripts/run_benchmark.py --dataset YZ_2022 --strategy random --seeds 1 30
python scripts/run_benchmark.py --dataset KW_2014 --strategy ucb    --seeds 1 30 --n-jobs 8
python scripts/run_benchmark.py --dataset KW_2014 --strategy random --seeds 1 30

# Supplementary Fig. 1: surrogates and representations on KW_2014
python scripts/run_benchmark.py --dataset KW_2014_mfp_mordred --strategy ucb --seeds 1 30 --n-jobs 8
python scripts/run_benchmark.py --dataset KW_2014 --strategy rf --seeds 1 30 --n-jobs 8

# Figures and the arm-comparison table from whatever has been run
python scripts/make_figures.py
```

One seed of GP-UCB is seconds to a couple of minutes depending on the dataset;
one seed per core is the useful parallelism (`--n-jobs`). Each seed is written as
soon as it finishes to `results/<dataset>/<label>/seed_NNN.json` and existing
seeds are loaded rather than rerun, so a run can be interrupted and resumed, and
`--overwrite` forces a rerun.

A result file records only the picked row indices per batch; every curve and
statistic is computed from those afterwards by `benchmark/metrics.py`, so the
analysis can change without rerunning anything.

### The LiON greedy arm

chemprop 1.7.0 requires Python 3.8, so this arm runs in its own environment and
shells out to `chemprop_train` / `chemprop_predict`:

```bash
conda create -n lnp_ml python=3.8 && conda activate lnp_ml && pip install chemprop==1.7.0
python scripts/run_lion.py --seeds 1 30
```

About 15 minutes per seed. `configs/lion.yaml` holds its settings; `val_mode: all`
trains on every labeled LNP with in-sample epoch selection (a fixed epoch
budget), `holdout` redraws a validation split each round.

---

## Hyperparameters

Only two quantities are chosen by search. The GP's own hyperparameters — the
Matérn 5/2 length scales and the signal variance — are fit by maximizing the log
marginal likelihood, re-optimized at every batch with 20 restarts from randomized
initializations. κ parameterizes the decision policy, does not enter the marginal
likelihood, and so has no maximum-likelihood estimate even in principle; α is the
kernel-diagonal term, serving at once as observation noise and as the jitter that
keeps the kernel matrix positive definite, and is held on a grid so that every
arm compared sees the same regularization floor.

```bash
python scripts/sweep_hyperparameters.py --stage all --n-jobs 8
```

κ ∈ {0.01, 1, 5, 10, 30} × α ∈ {1e-8, 1e-6, 1e-4, 0.01, 0.1, 0.2, 0.3, 0.5},
log-spaced, 10 seeds per cell, tuned on `YZ_2022` only. The selection rule is
fixed before any result is read: largest area under the median top-5-mean
trajectory, ties broken by the number of seeds recovering all five top LNPs, then
the median batch of recovery, then proximity to the reference cell. The selected
cell (**κ = 1, α = 0.3**, the defaults in `configs/benchmark.yaml`) is then
applied unchanged to `KW_2014`, which was never tuned and so serves as held-out
data.

---

## Layout

```
benchmark/         the package: data.py (configs, scaling, search space),
                   initialization.py (batch 0), strategies.py (the arms),
                   metrics.py, plotting.py, runner.py (seeds, saving, loading)
lion/              the greedy chemprop arm (separate environment)
configs/           benchmark.yaml (defaults), datasets/*.yaml, lion.yaml
data/              the two published libraries, processed  (see data/README.md)
scripts/           run_benchmark.py, run_lion.py, sweep_hyperparameters.py,
                   make_figures.py
notebooks/         retrospective_figures.ipynb — the manuscript panels
figures/           the manuscript SVGs; make_figures.py writes to figures/regenerated/
results/           per-seed JSON, created by the run scripts (not in git)
```

## Metrics

- **Top-5 mean** — mean of the five best values found so far, per batch. The
  main-figure metric; the dashed line is the library's true top-5 mean.
- **Cumulative best** — best value found so far.
- **Batches to find the top 5** — first batch by which all five of the library's
  best LNPs have been measured; `inf` if never within the budget.
- **AUC of the median trajectory** — area under the median top-5-mean curve
  (trapezoid rule, unit batch spacing). Rewards finding good LNPs early, which
  the final value cannot separate once most arms reach the ceiling.

Curves are summarized across seeds as the median with a 5th–95th percentile band:
the spread of individual campaigns, not a confidence interval of the median.
