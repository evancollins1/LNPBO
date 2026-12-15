# Surrogate Model Reference

The `Optimizer` supports five surrogate models through a unified API: the
Gaussian Process on either backend, and the three tree/ensemble pool scorers.
These are the arms reported in the LEAP manuscript.

## Quick reference

| `surrogate_type` | Family | UQ method | Key strength |
|---|---|---|---|
| `"gp"` | GP (BoTorch) | Posterior | Exact posterior; the manuscript's GP-UCB and GP-EI arms |
| `"gp_sklearn"` | GP (sklearn) | Posterior | Continuous acquisition optimization (no pool needed) |
| `"xgb"` | Tree | None | Fast greedy baseline |
| `"xgb_ucb"` | Tree | Conformal | Conformal prediction intervals for exploration |
| `"rf_ucb"` | Tree | Tree variance | Per-tree disagreement as uncertainty; greedy at `kappa=0` |

## GP-based surrogates

### `"gp"` - Gaussian Process (default)

The default surrogate. Fits a BoTorch `SingleTaskGP` (or
`SingleTaskVariationalGP` for N > 1000) with a Matern 5/2 kernel and ARD
lengthscales, and selects batches by scoring a discrete candidate pool.

The kernel's lengthscales and signal variance are fit by maximizing the log
marginal likelihood each round. `kappa` (UCB) and `xi` (EI) are the only
quantities the manuscript grid-searched.

```python
optimizer = Optimizer(
    space=space,
    candidate_pool=encoded.df,
    surrogate_type="gp",
    acquisition_type="UCB",
    kappa=1.0,
    batch_size=24,
)
```

- **LOVE-accelerated variance** for fast uncertainty estimation
- **Condition-on-observations** for Kriging Believer batches (rank-1 updates
  instead of refitting)
- **Optional SVGP** for large datasets (O(NM^2) instead of O(N^3))

### `"gp_sklearn"` - sklearn GP

The same GP through scikit-learn's `GaussianProcessRegressor`, optimizing the
acquisition continuously with L-BFGS-B rather than scoring a pool. This is the
backend the live campaign used, and it needs no `candidate_pool`: it proposes
formulations that are in no existing pool. See
`LNPBO.optimization.campaign.propose_next_round` for the round-by-round wrapper.

## Tree/ensemble surrogates

All tree-based surrogates score a discrete candidate pool and take the top K.
They fit quickly and scale well to large pools.

### `"xgb"` - XGBoost greedy

Predicted mean only (no exploration). Fast baseline.

### `"xgb_ucb"` - XGBoost + Conformal UCB

Uses MAPIE's `CrossConformalRegressor` (CV+ method) for uncertainty
quantification. Score = mean + kappa * conformal_half_width.

*Barber, R.F. et al. (2021). "Predictive Inference with the Jackknife+."
Ann. Statist. 49(1).*

### `"rf_ucb"` - Random Forest UCB

Score = mean + kappa * per-tree standard deviation, the spread across the
forest's trees. `kappa=0` gives the manuscript's RF greedy arm.

## Choosing one

The manuscript's comparison is in [`retrospective/`](https://github.com/evancollins1/LNPBO/tree/main/retrospective),
which replays two published libraries and scores each arm against the library's
true top five. On both libraries GP-UCB on LiON fingerprints found all five
top formulations in every seed; see that folder's figures for the rest.
