"""Bayesian optimizer for LNP formulation design.

Supports multiple surrogate models, acquisition functions, and batch
strategies through a unified API. See ``docs/surrogates.md`` for a
comprehensive reference with citations and usage guidance.

Surrogate types
---------------

**GP-based** (Matern 5/2 kernel, support both acquisition types):

    ``"gp"``            Gaussian Process via BoTorch (default), scoring a
                        discrete candidate pool directly.
    ``"gp_sklearn"``    Alias for ``gp`` with ``gp_engine="sklearn"``
                        (continuous acquisition optimization, as used for
                        the live campaign).

**Tree/ensemble** (discrete pool scoring, built-in acquisition):

    ``"xgb"``           XGBoost greedy (predicted mean, no exploration).
    ``"xgb_ucb"``       XGBoost + MAPIE conformal UCB (Barber et al. 2021).
    ``"rf_ucb"``        Random Forest tree-variance UCB. ``kappa=0`` gives
                        the greedy Random Forest arm.

Acquisition types (for GP-based surrogates)
-------------------------------------------
    ``"UCB"``   Upper Confidence Bound (mu + kappa * sigma)
    ``"EI"``    Expected Improvement

Batch strategies
----------------
    ``"kb"``      Kriging Believer, for GP surrogates (hallucinate with
                  the posterior mean)
    ``"greedy"``  Top-K by score, for the tree/ensemble surrogates

Example::

    from LNPBO.data.dataset import Dataset
    from LNPBO.space.formulation import FormulationSpace
    from LNPBO.optimization.optimizer import Optimizer

    dataset = Dataset.from_lnpdb_csv("my_screen.csv")
    encoded = dataset.encode_dataset(feature_type="lion")
    space = FormulationSpace.from_dataset(encoded)

    # GP-UCB (default):
    optimizer = Optimizer(space=space, candidate_pool=encoded.df)

    # RF-UCB:
    optimizer = Optimizer(
        space=space,
        surrogate_type="rf_ucb",
        candidate_pool=encoded.df,
    )

    suggestions = optimizer.suggest(output_csv="round1.csv")
"""


import numpy as np
import pandas as pd

from ..data.dataset import _ENC_PREFIXES
from ..space.formulation import FormulationSpace
from ._logging import logger
from .bayesopt import perform_bayesian_optimization
from .doe import mixture_doe

ENC_PREFIXES = [p + "pc" for p in _ENC_PREFIXES]
CTX_PREFIX = "ctx_"

# ---------------------------------------------------------------------------
# Surrogate registry - capabilities are defined per family, not per surrogate
# ---------------------------------------------------------------------------

_FAMILY_CAPS = {
    "gp_botorch": {"needs_pool": True, "supports_acq": True, "supports_batch": True},
    "gp_sklearn": {"needs_pool": False, "supports_acq": True, "supports_batch": False},
    "discrete": {"needs_pool": True, "supports_acq": False, "supports_batch": True},
}

SURROGATE_TYPES = {
    # --- GP-based surrogates ---
    "gp": "gp_botorch",
    "gp_sklearn": "gp_sklearn",
    # --- Discrete pool-scoring surrogates ---
    "xgb": "discrete",
    "xgb_ucb": "discrete",
    "rf_ucb": "discrete",
}

ACQUISITION_TYPES = {"UCB", "EI"}

BATCH_STRATEGIES = {"kb"}
DISCRETE_BATCH_STRATEGIES = {"greedy"}
ALL_BATCH_STRATEGIES = BATCH_STRATEGIES | DISCRETE_BATCH_STRATEGIES

# Compound acquisition type mapping for the sklearn GP pipeline
_SKLEARN_ACQ_MAP = {
    ("UCB", "kb"): "UCB",
    ("EI", "kb"): "EI",
}


class Optimizer:
    """Bayesian optimizer for LNP formulation design.

    Iteratively suggests batches of new formulations to test, using a
    surrogate model to predict which candidates are most promising.

    Parameters
    ----------
    space : FormulationSpace
        Defines the lipid components, molar ratio bounds, and current
        dataset of evaluated formulations.

    surrogate_type : str
        The surrogate model to use for predicting formulation performance.
        Default ``"gp"`` uses a Gaussian Process (backend selected by
        ``gp_engine``). See module docstring for all options.

    gp_engine : str
        GP backend when ``surrogate_type="gp"``: ``"botorch"`` (default,
        BoTorch/GPyTorch exact GP with discrete pool scoring) or
        ``"sklearn"`` (sklearn GP with continuous acquisition optimization).
        Ignored for non-GP surrogates. ``surrogate_type="gp_sklearn"``
        is equivalent to ``surrogate_type="gp", gp_engine="sklearn"``.
        Note: ``gp_engine="sklearn"`` is not supported by
        ``suggest_indices()`` (it requires a ``FormulationSpace``).

    acquisition_type : str
        Acquisition function for GP-based surrogates: ``"UCB"`` (default)
        or ``"EI"``. Ignored for tree-based surrogates which have built-in
        acquisition (e.g., ``"xgb_ucb"`` always uses UCB).

    batch_strategy : str
        How to select a batch of candidates. GP surrogates use ``"kb"``
        (Kriging Believer, the default); discrete surrogates use
        ``"greedy"`` (top-K).

    kappa : float
        Exploration weight for UCB-based acquisition (default 5.0).
        Higher values favor exploration over exploitation.

    xi : float
        Exploration parameter for EI acquisition (default 0.01).

    batch_size : int
        Number of formulations to suggest per round (default 24).

    random_seed : int
        Random seed for reproducibility (default 1).

    candidate_pool : DataFrame, optional
        Pre-encoded candidate formulations to score. Required for all
        surrogate types except ``"gp_sklearn"``.

    normalize : str
        Target normalization: ``"copula"`` (default, rank-based),
        ``"zscore"``, or ``"none"``.

    context_features : bool
        If True, include one-hot experimental context features
        (cell type, target, route of administration).
    """

    def __init__(
        self,
        space: FormulationSpace | None = None,
        surrogate_type: str = "gp",
        gp_engine: str = "botorch",
        acquisition_type: str = "UCB",
        batch_strategy: str = "kb",
        kappa: float = 5.0,
        xi: float = 0.01,
        batch_size: int = 24,
        random_seed: int = 1,
        candidate_pool: pd.DataFrame | None = None,
        normalize: str = "copula",
        context_features: bool = False,
        # gp_sklearn-specific
        alpha: float = 1e-6,
        # kernel / surrogate configuration
        surrogate_kwargs: dict | None = None,
    ):
        """Initialize Optimizer with the given configuration."""
        self.space = space
        self.surrogate_type = surrogate_type
        self.gp_engine = gp_engine
        self.acquisition_type = acquisition_type
        self.batch_strategy = batch_strategy
        self.kappa = kappa
        self.xi = xi
        self.batch_size = batch_size
        self.random_seed = random_seed
        self.candidate_pool = candidate_pool
        self.normalize = normalize
        self.context_features = context_features
        self.alpha = alpha
        self.surrogate_kwargs = surrogate_kwargs

        # Resolve surrogate_type="gp_sklearn" as gp + sklearn engine
        if self.surrogate_type == "gp_sklearn":
            self.surrogate_type = "gp"
            self.gp_engine = "sklearn"

        self._validate_config()

    @property
    def _family(self):
        """Effective surrogate family, accounting for gp_engine."""
        if self.surrogate_type == "gp" and self.gp_engine == "sklearn":
            return "gp_sklearn"
        return SURROGATE_TYPES[self.surrogate_type]

    @property
    def has_unrepresented_runtime_state(self) -> bool:
        """Whether this optimizer maintains cross-round state not captured by a
        round-level checkpoint.

        Every supported surrogate is refit from scratch each round, so a
        round-level checkpoint is always sufficient.
        """
        return False

    def _validate_config(self):
        """Validate surrogate, acquisition, and batch strategy compatibility."""
        if self.surrogate_type not in SURROGATE_TYPES:
            raise ValueError(
                f"Unknown surrogate_type={self.surrogate_type!r}. Valid options: {sorted(SURROGATE_TYPES)}"
            )

        if self.gp_engine not in ("botorch", "sklearn"):
            raise ValueError(f"Unknown gp_engine={self.gp_engine!r}. Valid options: 'botorch', 'sklearn'")

        family = self._family
        caps = _FAMILY_CAPS[family]

        if self.acquisition_type not in ACQUISITION_TYPES:
            raise ValueError(
                f"Unknown acquisition_type={self.acquisition_type!r}. Valid options: {sorted(ACQUISITION_TYPES)}"
            )

        if not caps["supports_acq"] and self.acquisition_type != "UCB":
            raise ValueError(
                f"surrogate_type={self.surrogate_type!r} does not support "
                f"acquisition_type={self.acquisition_type!r}. "
                f"Tree-based surrogates use their built-in acquisition. "
                f"For UCB exploration, use surrogate_type='xgb_ucb' or 'rf_ucb'."
            )

        if family == "gp_botorch":
            if self.batch_strategy not in BATCH_STRATEGIES:
                raise ValueError(
                    f"Unknown batch_strategy={self.batch_strategy!r} for GP surrogate. "
                    f"Valid options: {sorted(BATCH_STRATEGIES)}"
                )
        elif family == "gp_sklearn":
            pass  # sklearn GP handles batch strategy via _SKLEARN_ACQ_MAP
        # "kb" is the default; for discrete surrogates, treat it as "greedy"
        elif (
            family == "discrete"
            and self.batch_strategy not in DISCRETE_BATCH_STRATEGIES
            and self.batch_strategy != "kb"
        ):
            raise ValueError(
                f"batch_strategy={self.batch_strategy!r} is only supported with "
                f"surrogate_type='gp'. Discrete surrogates support "
                f"batch_strategy='greedy' (top-K)."
            )

        if self.normalize not in ("copula", "zscore", "none"):
            raise ValueError(f"Unknown normalize={self.normalize!r}. Valid options: 'copula', 'zscore', 'none'")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def suggest(self, output_csv: str | None = None) -> pd.DataFrame:
        """Suggest the next batch of formulations to test.

        Returns a DataFrame of all previous formulations plus the new
        suggested batch (with ``Experiment_value=NaN``).
        """
        if self.space is None:
            raise ValueError("space is required for suggest(). Pass space= at construction or use suggest_indices().")
        family = self._family
        if family == "gp_sklearn":
            return self._suggest_gp_sklearn(output_csv)
        elif family in ("gp_botorch", "discrete"):
            return self._suggest_pool_based(output_csv)
        else:
            raise ValueError(f"Unknown family: {family!r}")

    # ------------------------------------------------------------------
    # Low-level batch selection on pre-split indices
    # ------------------------------------------------------------------

    def suggest_indices(
        self,
        df,
        feature_cols,
        training_idx,
        pool_idx,
        round_num=0,
        encoded_dataset=None,
        batch_size=None,
        train_Yvar=None,
    ):
        """Select batch indices from a pre-split pool.

        Low-level batch-selection API. Operates on a
        DataFrame with pre-computed feature columns and explicit
        training/pool index splits, without requiring a
        ``FormulationSpace`` or ``candidate_pool``.

        Not supported for ``gp_engine="sklearn"``.

        Returns a list of selected indices from *pool_idx*.
        """
        family = self._family
        if family == "gp_sklearn":
            raise ValueError(
                "suggest_indices() does not support gp_engine='sklearn'. "
                "Use suggest() with a FormulationSpace instead."
            )

        bs = batch_size if batch_size is not None else self.batch_size
        seed = self.random_seed + round_num

        # Prospective PLS refit
        if encoded_dataset is not None and getattr(encoded_dataset, "raw_fingerprints", None):
            encoded_dataset.refit_pls(training_idx, external_df=df)

        X_train, y_train, X_pool, pool_arr, valid_train, _valid_pool = self._prepare_indices_data(
            df, feature_cols, training_idx, pool_idx,
        )
        if train_Yvar is not None:
            train_Yvar = np.asarray(train_Yvar)[valid_train]
        if len(X_train) == 0:
            logger.warning("No training data available - returning empty batch")
            return []
        if len(X_train) < 5:
            logger.warning("Small training set (N=%d) - surrogate may be unreliable", len(X_train))
        if len(X_pool) < bs:
            logger.warning("Pool exhausted (%d < batch_size=%d) - returning remaining candidates", len(X_pool), bs)
            return list(range(len(X_pool))) if len(X_pool) > 0 else []

        # For reproducibility, force single-threaded surrogates
        sk = dict(self.surrogate_kwargs or {})
        sk.setdefault("n_jobs", 1)

        return self._run_batch_selection(
            X_train, y_train, X_pool, pool_arr,
            batch_size=bs, seed=seed, surrogate_kwargs=sk,
            train_Yvar=train_Yvar,
        )

    # ------------------------------------------------------------------
    # Shared data preparation and batch selection
    # ------------------------------------------------------------------

    def _prepare_indices_data(self, df, feature_cols, training_idx, pool_idx):
        """Extract and clean train/pool arrays from *df*, applying normalization and NaN/inf filtering.

        Also returns the boolean ``valid_train``/``valid_pool`` masks (in
        ``training_idx``/``pool_idx`` order) so callers can subset auxiliary
        per-row arrays (IL names, study labels, per-point Yvar) to stay aligned.
        """
        from ._normalize import normalize_values

        X_train = df.loc[training_idx, feature_cols].values.astype(np.float64)
        raw_y_train = df.loc[training_idx, "Experiment_value"].values.astype(np.float64)
        y_train = normalize_values(raw_y_train, self.normalize)
        X_pool = df.loc[pool_idx, feature_cols].values.astype(np.float64)
        pool_arr = np.array(pool_idx)

        # Drop NaN/inf training rows
        valid_train = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
        X_train = X_train[valid_train]
        y_train = y_train[valid_train]
        raw_y_train = raw_y_train[valid_train]

        # Drop NaN/inf pool rows
        valid_pool = np.isfinite(X_pool).all(axis=1)
        X_pool = X_pool[valid_pool]
        pool_arr = pool_arr[valid_pool]

        return X_train, y_train, X_pool, pool_arr, valid_train, valid_pool

    def _run_batch_selection(
        self, X_train, y_train, X_pool, pool_indices, *,
        batch_size, seed, surrogate_kwargs=None, train_Yvar=None,
    ):
        """Dispatch batch selection to the appropriate surrogate family.

        Single entry point for all batch selection logic, called by both
        ``suggest()`` and ``suggest_indices()``. Returns a list of
        selected values from *pool_indices*.
        """
        family = self._family
        sk = surrogate_kwargs if surrogate_kwargs is not None else self.surrogate_kwargs

        if family == "gp_botorch":
            from .gp_bo import select_batch

            use_sparse = len(X_train) > 1000
            selected = select_batch(
                X_train, y_train, X_pool, pool_indices,
                batch_size=batch_size,
                acq_type=self.acquisition_type,
                batch_strategy=self.batch_strategy,
                kappa=self.kappa, xi=self.xi, seed=seed,
                use_sparse=use_sparse,
                train_Yvar=train_Yvar,
            )
            return list(selected)

        if family == "discrete":
            from .discrete import score_candidate_pool

            # Discrete surrogates score the pool and take the top K. "kb" (the
            # default) is treated as greedy, because Kriging Believer needs the
            # GP fantasization that these surrogates do not provide.
            top_k, _ = score_candidate_pool(
                X_train, y_train, X_pool,
                surrogate=self.surrogate_type,
                batch_size=batch_size,
                kappa=self.kappa,
                random_seed=seed,
                surrogate_kwargs=sk,
            )
            return [pool_indices[i] for i in top_k]

        raise ValueError(f"_run_batch_selection does not support family={family!r}")

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _get_feature_cols(self, df):
        """Identify feature columns from encoding prefixes and variable ratios."""
        feature_cols = []
        for role in ["IL", "HL", "CHL", "PEG"]:
            for prefix in ENC_PREFIXES:
                role_cols = [c for c in df.columns if c.startswith(f"{role}_{prefix}")]
                feature_cols.extend(sorted(role_cols))
        for role in ["IL", "HL", "CHL", "PEG"]:
            col = f"{role}_molratio"
            if col in df.columns and df[col].nunique() > 1:
                feature_cols.append(col)
        if "IL_to_nucleicacid_massratio" in df.columns and df["IL_to_nucleicacid_massratio"].nunique() > 1:
            feature_cols.append("IL_to_nucleicacid_massratio")
        return feature_cols

    def _prepare_pool(self, dataset, feature_cols):
        """Prepare training and pool data from *dataset* + ``candidate_pool``.

        Excludes evaluated formulations, deduplicates by composition,
        drops NaN/inf rows, and optionally adds context features.
        Returns ``(train_df, pool_df, feature_cols)``.
        """
        if self.candidate_pool is None:
            raise ValueError(
                f"candidate_pool is required for surrogate_type={self.surrogate_type!r}. "
                f"Pass candidate_pool=encoded.df to use the dataset itself as the pool."
            )

        ctx_levels = None
        train_source = dataset.df
        if self.context_features:
            from ..data.context import encode_context

            train_source, ctx_cols, ctx_levels = encode_context(dataset.df.copy())
            feature_cols = [*feature_cols, *ctx_cols]

        # Exclude already-evaluated formulations from pool.
        # When candidate_pool is a superset of training data (typical),
        # this removes the training rows. When candidate_pool IS the
        # training data (e.g., notebooks passing encoded.df as pool),
        # we still need candidates, so we only exclude formulations
        # that have been evaluated AND were selected by BO (Round > 0).
        if "Formulation_ID" in train_source.columns:
            evaluated_mask = train_source["Experiment_value"].notna()
            evaluated_ids = set(train_source.loc[evaluated_mask, "Formulation_ID"].dropna().astype(int))
            pool_df = self.candidate_pool[~self.candidate_pool["Formulation_ID"].isin(evaluated_ids)].copy()

            # If pool is empty, the candidate_pool likely IS the training data.
            # Fall back: only exclude BO-selected formulations (Round > 0).
            if pool_df.empty and "Round" in train_source.columns:
                bo_mask = train_source["Round"].fillna(0).astype(int) > 0
                bo_ids = set(train_source.loc[bo_mask, "Formulation_ID"].dropna().astype(int))
                pool_df = self.candidate_pool[~self.candidate_pool["Formulation_ID"].isin(bo_ids)].copy()
        else:
            pool_df = self.candidate_pool.copy()

        if pool_df.empty:
            raise ValueError("No candidates remaining in pool after excluding evaluated formulations.")

        if self.context_features and ctx_levels is not None:
            from ..data.context import encode_context

            pool_df, _, _ = encode_context(pool_df, levels=ctx_levels)

        missing = [c for c in feature_cols if c not in pool_df.columns]
        if missing:
            raise ValueError(f"Candidate pool missing feature columns: {missing}")

        # Clean training data (NaN or inf in features)
        train_features = train_source[feature_cols]
        train_mask = train_features.notna().all(axis=1) & np.isfinite(train_features.values).all(axis=1)
        if not train_mask.all():
            n_drop = int((~train_mask).sum())
            logger.info("Dropped %d training rows with missing/inf features", n_drop)
        train_df = train_source.loc[train_mask].copy()

        # Deduplicate pool
        composition_cols = [
            c
            for c in [
                "IL_name",
                "HL_name",
                "CHL_name",
                "PEG_name",
                "IL_molratio",
                "HL_molratio",
                "CHL_molratio",
                "PEG_molratio",
                "IL_to_nucleicacid_massratio",
            ]
            if c in pool_df.columns
        ]
        if composition_cols:
            n_before = len(pool_df)
            pool_df = pool_df.drop_duplicates(subset=composition_cols).reset_index(drop=True)
            n_deduped = n_before - len(pool_df)
            if n_deduped > 0:
                logger.info("Deduplicated pool: %s -> %s (%s duplicates removed)", f"{n_before:,}", f"{len(pool_df):,}", f"{n_deduped:,}")  # noqa: E501

        # Clean pool (NaN or inf in features)
        pool_features = pool_df[feature_cols]
        pool_mask = pool_features.notna().all(axis=1) & np.isfinite(pool_features.values).all(axis=1)
        if not pool_mask.all():
            n_drop = int((~pool_mask).sum())
            logger.info("Dropped %d pool rows with missing/inf features", n_drop)
            pool_df = pool_df.loc[pool_mask].copy()

        if pool_df.empty or train_df.empty:
            raise ValueError("No valid rows available after dropping missing features.")

        return train_df, pool_df, feature_cols

    def _build_result(self, dataset, selected_df, output_csv):
        """Combine existing data with new suggestions, assign IDs/Round, optionally write CSV."""
        round_number = dataset.max_round() + 1
        df_old = dataset.df.copy()

        if "Formulation_ID" not in df_old.columns:
            df_old["Formulation_ID"] = np.nan
        start_id = int(df_old["Formulation_ID"].max()) if df_old["Formulation_ID"].notna().any() else 0

        selected_df = selected_df.copy()
        selected_df["Formulation_ID"] = np.arange(start_id + 1, start_id + 1 + len(selected_df))
        selected_df["Round"] = round_number
        selected_df["Experiment_value"] = np.nan

        all_cols = sorted(set(df_old.columns) | set(selected_df.columns))
        df_old = df_old.reindex(columns=all_cols)
        selected_df = selected_df.reindex(columns=all_cols)
        df_final = pd.concat([df_old, selected_df], ignore_index=True)
        df_final = self._order_columns(df_final)

        if output_csv is not None:
            df_final.to_csv(output_csv, index=False)
            logger.info("Suggested formulations written to %s", output_csv)

        return df_final

    # ------------------------------------------------------------------
    # BoTorch/GPyTorch GP path (new pipeline)
    # ------------------------------------------------------------------

    def _suggest_pool_based(self, output_csv):
        """Suggest a batch using a pool-based surrogate (GP or discrete)."""
        from ._normalize import normalize_values

        dataset = self.space._dataset
        assert dataset is not None
        family = self._family

        feature_cols = self._get_feature_cols(dataset.df)
        train_df, pool_df, feature_cols = self._prepare_pool(dataset, feature_cols)

        # Prospective PLS refit (GP paths only)
        if family == "gp_botorch" and getattr(dataset, "raw_fingerprints", None):
            training_idx = train_df.index.tolist()
            dataset.refit_pls(training_idx, external_df=train_df)

        X_train = train_df[feature_cols].values.astype(np.float64)
        y_train = normalize_values(train_df["Experiment_value"].values.astype(np.float64), self.normalize)
        X_pool = pool_df[feature_cols].values.astype(np.float64)
        pool_indices = np.arange(len(pool_df))

        selected_pool_idx = self._run_batch_selection(
            X_train, y_train, X_pool, pool_indices,
            batch_size=self.batch_size, seed=self.random_seed,
        )

        selected = pool_df.iloc[selected_pool_idx].copy()
        return self._build_result(dataset, selected, output_csv)

    # ------------------------------------------------------------------
    # sklearn GP path
    # ------------------------------------------------------------------

    def _suggest_gp_sklearn(self, output_csv):
        """Suggest a batch using the sklearn GP pipeline.

        Uses continuous acquisition optimization with L-BFGS-B, then
        decodes optimized feature vectors back to named components via
        nearest-neighbor matching. Falls back to mixture DoE if no
        variable components or ratios are detected.
        """
        dataset = self.space._dataset
        assert dataset is not None

        round_number = dataset.max_round() + 1

        meta = dataset.metadata
        any_components = any(meta["variable_components"].values())
        variable_ratios = sum(meta["variable_molratios"].values())

        if not any_components and variable_ratios < 2:
            logger.warning("No BO variables detected -> falling back to DoE")
            df_batch = pd.DataFrame(
                mixture_doe(
                    n_samples=self.batch_size,
                    components=["IL", "HL", "CHL", "PEG"],
                    bounds=self.space.molratio_bounds,
                    seed=self.random_seed,
                )
            )
        else:
            compound_acq = _SKLEARN_ACQ_MAP.get(
                (self.acquisition_type, self.batch_strategy),
                self.acquisition_type,
            )

            df_batch = perform_bayesian_optimization(
                data=dataset.df,
                formulation_space=self.space,
                round_number=round_number,
                acq_type=compound_acq,
                BATCH_SIZE=self.batch_size,
                RANDOM_STATE_SEED=self.random_seed,
                KAPPA=self.kappa,
                XI=self.xi,
                ALPHA=self.alpha,
            )

        df_old = dataset.df.copy()

        def decode_component(df_new, role, space):
            """Match each row's feature vector to the nearest known component for *role*."""
            configs = space.get_configs()
            comp_params = [p for p in configs["parameters"] if p["type"] == "ComponentParameter" and p["name"] == role]
            name_col = f"{role}_name"
            smiles_col = f"{role}_SMILES"

            if not comp_params:
                df_new[name_col] = dataset.df[name_col].iloc[0]
                if smiles_col in dataset.df.columns:
                    df_new[smiles_col] = dataset.df[smiles_col].iloc[0]
                return df_new

            p = comp_params[0]
            feat_cols = p["columns"]

            ref_cols = [*feat_cols, name_col]
            if smiles_col in dataset.df.columns:
                ref_cols.append(smiles_col)

            ref = dataset.df[ref_cols].dropna().drop_duplicates(subset=feat_cols).reset_index(drop=True)

            X_ref = ref[feat_cols].to_numpy()
            names = ref[f"{role}_name"].tolist()
            smiles = ref[smiles_col].tolist() if smiles_col in ref.columns else None

            from sklearn.metrics import pairwise_distances  # deferred: heavy, decode-path only

            def decode_row(row):
                x = row[feat_cols].to_numpy().reshape(1, -1)
                idx = pairwise_distances(x, X_ref).argmin()
                if smiles is not None:
                    return names[idx], smiles[idx]
                return names[idx], np.nan

            decoded = df_new.apply(decode_row, axis=1, result_type="expand")
            df_new[name_col] = decoded.iloc[:, 0]
            df_new[smiles_col] = decoded.iloc[:, 1]
            return df_new

        for role in ["IL", "HL", "CHL", "PEG"]:
            df_batch = decode_component(df_batch, role, self.space)

        if not df_old.empty:
            ratio_cols = [c for c in df_batch.columns if c.endswith("_molratio")]
            ratio_cols.append("IL_to_nucleicacid_massratio")
            for col in ratio_cols:
                if col in df_old.columns:
                    reference_value = df_old[col].iloc[0]
                    if col in df_batch.columns:
                        df_batch[col] = df_batch[col].fillna(reference_value)
                    else:
                        df_batch[col] = reference_value

        return self._build_result(dataset, df_batch, output_csv)

    # ------------------------------------------------------------------
    # Column ordering
    # ------------------------------------------------------------------

    @staticmethod
    def _order_columns(df_final: pd.DataFrame) -> pd.DataFrame:
        """Reorder DataFrame columns into canonical display order."""

        def role_block(role: str):
            return [
                f"{role}_name",
                f"{role}_SMILES",
                f"{role}_molratio",
            ]

        ordered_cols = []
        ordered_cols += ["Formulation_ID", "Round"]
        ordered_cols += [
            "IL_name",
            "IL_SMILES",
            "IL_molratio",
            "IL_to_nucleicacid_massratio",
        ]
        for role in ["HL", "CHL", "PEG"]:
            ordered_cols += role_block(role)
        ordered_cols += ["Experiment_value"]

        for role in ["IL", "HL", "CHL", "PEG"]:
            enc_cols = [c for c in df_final.columns if any(c.startswith(f"{role}_{p}") for p in _ENC_PREFIXES)]
            ordered_cols += sorted(enc_cols)

        remaining = [c for c in df_final.columns if c not in ordered_cols]
        ordered_cols += remaining

        ordered_cols = [c for c in ordered_cols if c in df_final.columns]
        return df_final[ordered_cols]
