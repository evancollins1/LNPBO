# LNPBO

**Bayesian Optimization for Lipid Nanoparticle Formulation Design**

LNPBO is an open-source Python package for data-driven optimization of lipid nanoparticle (LNP) formulations. It implements Bayesian optimization with multiple surrogate models, acquisition functions, and molecular encodings, enabling researchers to efficiently navigate the combinatorial LNP design space.

---

## Key Features

- **Surrogate models** -- Gaussian Process (BoTorch/GPyTorch or scikit-learn), XGBoost, Random Forest
- **Acquisition functions** -- UCB and EI, batched with Kriging Believer for the GP and top-K for the tree surrogates
- **Molecular encodings** -- LiON, Morgan fingerprints, Mordred descriptors, and Morgan + Mordred together
- **Discrete pool scoring** -- Direct scoring of candidate formulations without continuous relaxation
- **Continuous campaigns** -- Round-by-round proposals over continuous molar ratios, as the live campaign ran

---

## Installation

```bash
git clone https://github.com/evancollins1/LNPBO.git
cd LNPBO
uv sync
```

For GP support (BoTorch/GPyTorch):

```bash
uv sync --extra gp
```

For all optional dependencies:

```bash
uv sync --extra all
```

### LNPDB Setup

Working with the full [LNPDB](https://github.com/evancollins1/LNPDB) dataset (e.g., generating Uni-Mol or LiON embeddings) requires cloning it as a sibling directory and creating the expected symlink:

```bash
git clone https://github.com/evancollins1/LNPDB.git   # sibling to LNPBO/
cd LNPBO
ln -s ../LNPDB data/LNPDB_repo
```

### Development Installation

```bash
git clone https://github.com/evancollins1/LNPBO.git
cd LNPBO
uv venv && source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Quick Start

```python
from LNPBO.data.dataset import Dataset
from LNPBO.space.formulation import FormulationSpace
from LNPBO.optimization.optimizer import Optimizer

# Load your LNP screen data
dataset = Dataset.from_lnpdb_csv("my_screen.csv")

# Encode molecular features (LANTERN = count MFP + RDKit, PCA to 5 PCs)
encoded = dataset.encode_dataset(feature_type="mfp_mordred")

# Build the formulation space
space = FormulationSpace.from_dataset(encoded)

# Initialize optimizer and suggest next batch
optimizer = Optimizer(
    space=space,
    surrogate_type="gp",
    candidate_pool=encoded.df,
    acquisition_type="UCB",
    kappa=5.0,
    batch_size=24,
)
suggestions = optimizer.suggest(output_csv="round1.csv")
```

See the [Getting Started](guide/quickstart.md) guide for detailed examples.

---

## Choosing a Strategy

Suggested starting points:

| Scenario | Recommended Strategy |
|----------|---------------------|
| Default / general use | `NGBoost-UCB` or `RF-TS` |
| Screening diverse IL libraries | Tree-based surrogates (RF, XGBoost, NGBoost) |
| Ratio-only optimization | `CASMOPolitan` or GP-based methods |
| Limited compute budget | `XGBoost-Greedy` (no uncertainty quantification) |

See [Optimization Strategies](guide/strategies.md) for details on each strategy family.

---

## CLI

LNPBO provides a command-line interface with five subcommands:

```bash
# Encode raw formulation CSV into numeric features
lnpbo encode --input data.csv --output encoded.csv \
    --IL-n-pcs-lion 5 --HL-n-pcs-morgan 3 --HL-n-pcs-mordred 3

# Suggest next batch of formulations
lnpbo suggest --dataset data.csv --output round1.csv --surrogate-type xgb_ucb --batch-size 12

# Register experimental results back into dataset
lnpbo register --dataset round1.csv --results results.csv --output updated.csv

# Propose new ionizable lipids with uncertainty-aware scoring

# Save surrogate model checkpoint
lnpbo checkpoint save --model model.joblib --surrogate-type gp \
    --columns cols.joblib --output-dir checkpoint_dir
```

---

## License

LNPBO is released under the [MIT License](https://github.com/evancollins1/LNPBO/blob/main/LICENSE).
