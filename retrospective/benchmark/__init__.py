"""Retrospective BO benchmark on published LNP datasets (LEAP Figure 2 / Supplementary Figs. 1-5).

The parameter types and the Kriging Believer batch acquisition come from the
LNPBO package itself (``LNPBO.space.parameters`` and
``LNPBO.optimization.acquisition``), so the arms benchmarked here run the same
optimizer code as a prospective campaign.
"""
from ._paths import REPO_ROOT, ensure_lnpbo_importable

ensure_lnpbo_importable()

from . import metrics, plotting
from .data import (
    Dataset,
    apply_feature_overrides,
    load_config,
    load_dataframe,
    load_dataset,
    load_settings,
)
from .initialization import INIT_SCHEMES, draw_initial_set
from .runner import load_results, run_label, run_seeds
from .strategies import STRATEGIES

__all__ = [
    "INIT_SCHEMES",
    "REPO_ROOT",
    "STRATEGIES",
    "Dataset",
    "apply_feature_overrides",
    "draw_initial_set",
    "load_config",
    "load_dataframe",
    "load_dataset",
    "load_results",
    "load_settings",
    "metrics",
    "plotting",
    "run_label",
    "run_seeds",
]
