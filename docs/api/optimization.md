# Optimization API

The optimization module provides the core Bayesian optimization pipeline: the high-level `Optimizer` class, the BoTorch/GPyTorch GP engine, the round-by-round campaign loop, and the acquisition functions.

---

## Optimizer

The main entry point for LNP formulation optimization. Supports multiple surrogate models, acquisition functions, and batch strategies through a unified API.

::: LNPBO.optimization.optimizer.Optimizer
    options:
      members:
        - __init__
        - suggest

---

## GP Bayesian Optimization (BoTorch)

The `gp_bo` module implements the BoTorch/GPyTorch GP pipeline with direct discrete pool scoring. This replaces the older sklearn GP + continuous optimization + nearest-neighbor pipeline.

### fit_gp

::: LNPBO.optimization.gp_bo.fit_gp

### predict

::: LNPBO.optimization.gp_bo.predict

### score_acquisition

::: LNPBO.optimization.gp_bo.score_acquisition

### select_batch

::: LNPBO.optimization.gp_bo.select_batch

---

## Live Campaign

The `campaign` module runs a prospective campaign round by round: it fits a GP to every
formulation measured so far, draws a batch with UCB and Kriging Believer batching over
continuous molar ratios, and maps each suggestion back to a component the library contains.
This is the prospective counterpart to the pool-scoring benchmark in `retrospective/`.

### propose_next_round

::: LNPBO.optimization.campaign.propose_next_round

### fit_surrogate

::: LNPBO.optimization.campaign.fit_surrogate

### build_search_space

::: LNPBO.optimization.campaign.build_search_space

---

## Constants

::: LNPBO.optimization.optimizer.SURROGATE_TYPES

::: LNPBO.optimization.optimizer.ACQUISITION_TYPES

::: LNPBO.optimization.optimizer.BATCH_STRATEGIES

::: LNPBO.optimization.optimizer.DISCRETE_BATCH_STRATEGIES
