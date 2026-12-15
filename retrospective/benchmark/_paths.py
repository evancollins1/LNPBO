"""Locate the repository and make the LNPBO package importable without installing it."""
import sys
from pathlib import Path

# retrospective/benchmark/_paths.py -> retrospective/ -> <repo root, named LNPBO>
RETROSPECTIVE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = RETROSPECTIVE_ROOT.parent
CONFIG_DIR = RETROSPECTIVE_ROOT / "configs"
DATA_DIR = RETROSPECTIVE_ROOT / "data"
RESULTS_DIR = RETROSPECTIVE_ROOT / "results"
FIGURES_DIR = RETROSPECTIVE_ROOT / "figures"


def ensure_lnpbo_importable() -> None:
    """Import LNPBO from an installed wheel if there is one, else from this checkout.

    The package is laid out with ``package-dir = {LNPBO = "."}``, so the checkout
    is importable as ``LNPBO`` when its *parent* directory is on sys.path.
    """
    try:
        import LNPBO
        return
    except ImportError:
        pass
    parent = str(REPO_ROOT.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import LNPBO  # noqa: F401
