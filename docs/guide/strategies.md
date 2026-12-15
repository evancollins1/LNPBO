# Optimization Strategies

LNPBO provides the optimization strategies reported in the LEAP manuscript: a Gaussian Process on either backend, and three tree/ensemble pool scorers. Each strategy combines a surrogate model with an acquisition function and a batch selection mechanism.

---

## Strategy Overview

| Family | `surrogate_type` | Uncertainty | Batch Strategy |
|--------|------------------|-------------|----------------|
| GP (BoTorch) | `gp` | Posterior variance | Kriging Believer |
| GP (sklearn) | `gp_sklearn` | Posterior variance | Kriging Believer |
| XGBoost Greedy | `xgb` | None | Greedy (top-K) |
| XGBoost UCB | `xgb_ucb` | MAPIE conformal | Greedy (top-K) |
| Random Forest UCB | `rf_ucb` | Tree variance | Greedy (top-K) |

The random baseline and the LiON-greedy arm score a fixed library rather than a formulation space; they live in `retrospective/`.

---

## Gaussian Process (GP)

GP surrogates model the unknown objective function as a draw from a Gaussian process, providing both predictions and calibrated uncertainty estimates. LNPBO provides two GP backends.

### BoTorch/GPyTorch GP (`surrogate_type="gp"`)

The default and recommended GP backend. Uses BoTorch's `SingleTaskGP` with GPyTorch for GPU/MPS-accelerated kernel computations. Operates by direct discrete pool scoring -- candidates are scored directly without continuous relaxation and nearest-neighbor projection.

```python
optimizer = Optimizer(
    space=space,
    candidate_pool=encoded.df,
    surrogate_type="gp",
    acquisition_type="UCB",
    batch_strategy="kb",
    kappa=5.0,
    batch_size=24,
)
```

Key features:

- **Matern 5/2 kernel** with ARD lengthscales, refit by maximizing the log marginal likelihood each round
- **LOVE-accelerated variance** for fast uncertainty estimation
- **Condition-on-observations** for efficient Kriging Believer batch construction (rank-1 updates instead of refitting)
- **Optional SVGP** for large datasets (O(NM^2) instead of O(N^3))

### sklearn GP (`surrogate_type="gp_sklearn"`)

The scikit-learn GP backend, using `GaussianProcessRegressor`. Uses continuous acquisition optimization with L-BFGS-B, requiring continuous relaxation of discrete variables.

```python
optimizer = Optimizer(
    space=space,
    surrogate_type="gp_sklearn",
    acquisition_type="UCB",
    kappa=5.0,
    batch_size=24,
)
```

!!! note
    The sklearn GP backend does not require a `candidate_pool` as it optimizes acquisition functions over the continuous parameter space directly. This is appropriate for ratio-only optimization where the search space is inherently continuous.

### Acquisition Functions

| Function | Parameter | Description |
|----------|-----------|-------------|
| `UCB` | `kappa` (default 5.0) | Upper Confidence Bound: mu + kappa * sigma. Higher kappa favors exploration. |
| `EI` | `xi` (default 0.01) | Expected Improvement over current best. |

### Batch Strategies (GP)

| Strategy | Key | Description |
|----------|-----|-------------|
| Kriging Believer | `kb` | Hallucinate selected points with the posterior mean, recompute the acquisition. Sequential and deterministic. This is what the manuscript used. |
| Greedy | `greedy` | Top-K by score. The tree surrogates' batching; `kb` is treated as `greedy` for them. |

---

## XGBoost

XGBoost surrogates train a gradient-boosted tree ensemble on observed data and score candidates via predicted mean or uncertainty-augmented acquisition.

### XGBoost Greedy (`surrogate_type="xgb"`)

Selects the top-K candidates by predicted mean. No uncertainty quantification -- pure exploitation.

```python
optimizer = Optimizer(
    space=space,
    candidate_pool=encoded.df,
    surrogate_type="xgb",
    batch_size=24,
)
```

### XGBoost UCB (`surrogate_type="xgb_ucb"`)

Combines XGBoost predictions with MAPIE conformal prediction intervals for UCB-style acquisition.

```python
optimizer = Optimizer(
    space=space,
    candidate_pool=encoded.df,
    surrogate_type="xgb_ucb",
    kappa=5.0,
    batch_size=24,
)
```

---

## Random Forest

Random Forest surrogates use tree-level predictions for natural uncertainty quantification.

### RF UCB (`surrogate_type="rf_ucb"`)

UCB acquisition using inter-tree variance as the uncertainty estimate.

```python
optimizer = Optimizer(
    space=space,
    candidate_pool=encoded.df,
    surrogate_type="rf_ucb",
    kappa=5.0,
    batch_size=24,
)
```

### RF greedy (`surrogate_type="rf_ucb"`, `kappa=0.0`)

Setting `kappa=0` drops the uncertainty term, so the forest's predicted mean
alone ranks the pool. This is the manuscript's RF greedy arm.

---

## Where the comparison lives

`retrospective/` replays two published LNP libraries one batch at a time and
scores every arm against the library's true top five, with LiON or
Morgan + Mordred fingerprints, any number of fingerprint PCs, and three
batch-0 schemes. See that folder's README for how to reproduce each panel.
