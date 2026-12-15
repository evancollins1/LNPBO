# LNPBO: Bayesian Optimization for Lipid Nanoparticle Design

<p align="center">
  <img src="LNPBO.png" alt="LNPBO overview" width="600px" align="middle"/>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Data-driven optimization of lipid nanoparticle (LNP) formulations.

---

## Table of Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Examples](#examples)
- [Retrospective Benchmark](#retrospective-benchmark)
- [Strategies](#strategies)
- [Molecular Encodings](#molecular-encodings)
- [License](#license)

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

Optional extras:

```bash
uv sync --extra bench      # NGBoost
uv sync --extra mordred    # Mordred descriptors
uv sync --extra all        # All optional dependencies
```

### LNPDB Setup

Working with the full [LNPDB](https://github.com/evancollins1/LNPDB) dataset requires cloning it as a sibling directory and creating the expected symlink:

```bash
git clone https://github.com/evancollins1/LNPDB.git   # sibling to LNPBO/
cd LNPBO
ln -s ../LNPDB data/LNPDB_repo
```

### Development Installation

```bash
git clone https://github.com/evancollins1/LNPBO.git
cd LNPBO
uv sync --extra dev
```

Requires Python >= 3.10.

---

## Quickstart

Given a CSV of tested LNP formulations (see [input format](#input-format)), suggest the next batch to synthesize:

```python
from LNPBO.data.dataset import Dataset
from LNPBO.space.formulation import FormulationSpace
from LNPBO.optimization.optimizer import Optimizer

# Load and encode
dataset = Dataset.from_lnpdb_csv("my_lnps.csv")
encoded = dataset.encode_dataset(feature_type="mfp_mordred")
space = FormulationSpace.from_dataset(encoded)

# Optimize
optimizer = Optimizer(space=space, surrogate_type="gp", candidate_pool=encoded.df, acquisition_type="UCB", kappa=5.0, batch_size=12)
suggestions = optimizer.suggest(output_csv="round1.csv")
```

The output CSV appends the suggested formulations (with blank `Experiment_value`) to your original data. Test them in lab, fill in results, and re-run for the next round.

---

## Examples

The `examples/` folder contains Jupyter notebooks for the three synthetic use cases below; Example 4 runs the same workflow on real LNPDB data.

LNPBO supports two BO modes:

- **Discrete pool BO (retrospective or prospective)** - A surrogate model scores a fixed candidate pool and selects the most promising batch. Best for library screening where lipid identities vary. *(Examples 2, 3, 4)*
- **Continuous BO (prospective, real-time)** - A GP optimizes over continuous ratio bounds to suggest new formulations not in any existing pool. Best for ratio-only optimization with fixed lipid identities. *(Example 1)*

Examples 1–3 use synthetic data to illustrate the input format; Example 4 uses real LNPDB data.

<details>
<summary><b>Example 1: Ratio optimization (continuous BO, real-time)</b> &mdash; fixed lipid identities, varying molar ratios</summary>

A scientist has chosen lipid identities (cKK-E12, DOPE, Cholesterol, DMG-PEG2000) and wants to optimize IL, HL, and CHL molar ratios plus the IL:mRNA mass ratio.

```python
from LNPBO.data.dataset import Dataset
from LNPBO.space.formulation import FormulationSpace
from LNPBO.optimization.optimizer import Optimizer

dataset = Dataset.from_lnpdb_csv("examples/example1/example1.csv")
encoded = dataset.encode_dataset(encoding_csv_path="example1_enc.csv")
space = FormulationSpace.from_dataset(encoded)

optimizer = Optimizer(space=space, surrogate_type="gp", gp_engine="sklearn", acquisition_type="UCB", kappa=5.0, batch_size=24)
suggestions = optimizer.suggest(output_csv="example1_round1.csv")
```

Since no lipid identities vary, SMILES columns are optional and no molecular encoding is needed. The sklearn GP engine is used here for fast, continuous optimization over ratio bounds.

See: [`examples/example1/example1.ipynb`](examples/example1/example1.ipynb)

</details>

<details>
<summary><b>Example 2: Ratio + helper lipid optimization (discrete pool BO, retrospective or prospective)</b> &mdash; varying HL identity and molar ratios</summary>

A scientist fixes the IL identity but wants to explore alternative helper lipids while optimizing ratios. This requires molecular encoding to featurize HL structure.

```python
dataset = Dataset.from_lnpdb_csv("examples/example2/example2.csv")
encoded = dataset.encode_dataset(feature_type="mfp", encoding_csv_path="example2_enc.csv")
space = FormulationSpace.from_dataset(encoded)

optimizer = Optimizer(space=space, surrogate_type="gp", candidate_pool=encoded.df, acquisition_type="UCB", kappa=5.0, batch_size=24)
suggestions = optimizer.suggest(output_csv="example2_round1.csv")
```

**Multi-round optimization:** When round 1 results come back from the lab, reload and re-run:

```python
dataset = Dataset.from_lnpdb_csv("example2_round1_w_results.csv")
encoded = dataset.encode_dataset(feature_type="mfp", encoding_csv_path="example2_enc_r2.csv")
space = FormulationSpace.from_dataset(encoded)
optimizer = Optimizer(space=space, surrogate_type="gp", candidate_pool=encoded.df, acquisition_type="UCB", kappa=5.0, batch_size=24)
suggestions = optimizer.suggest(output_csv="example2_round2.csv")
```

See: [`examples/example2/example2.ipynb`](examples/example2/example2.ipynb)

</details>

<details>
<summary><b>Example 3: Full library screening (discrete pool BO, retrospective or prospective &mdash; tree surrogate)</b> &mdash; varying IL, HL identities and molar ratios</summary>

A scientist wants to screen a combinatorial library of ionizable lipids and helper lipids while co-optimizing molar ratios. This is the most complex scenario.

```python
dataset = Dataset.from_lnpdb_csv("examples/example3/example3.csv")
encoded = dataset.encode_dataset(feature_type="mfp_mordred", encoding_csv_path="example3_enc.csv")
space = FormulationSpace.from_dataset(encoded)

optimizer = Optimizer(space=space, surrogate_type="rf_ucb", candidate_pool=encoded.df, batch_size=24)
suggestions = optimizer.suggest(output_csv="example3_round1.csv")
```

Alternative encodings:

```python
# Morgan fingerprints (fast, 2048-bit)
encoded = dataset.encode_dataset(feature_type="mfp")

# Mordred descriptors (requires: uv sync --extra mordred)
encoded = dataset.encode_dataset(feature_type="mordred")

# Both together, as in the manuscript's Morgan + Mordred arm
encoded = dataset.encode_dataset(feature_type="mfp_mordred")
```

See: [`examples/example3/example3.ipynb`](examples/example3/example3.ipynb)

</details>

<details>
<summary><b>Example 4: Real LNPDB data (discrete pool BO)</b> &mdash; screening real formulations from the LNPDB database</summary>

With the [LNPDB Setup](#lnpdb-setup) symlink in place, point `from_lnpdb_csv` at an LNPDB-format CSV of real formulations (e.g., a study exported from `data/LNPDB_repo`) and run the same discrete pool BO workflow as Examples 2&ndash;3 on real data:

```python
from LNPBO.data.dataset import Dataset
from LNPBO.space.formulation import FormulationSpace
from LNPBO.optimization.optimizer import Optimizer

dataset = Dataset.from_lnpdb_csv("my_lnpdb_study.csv")
encoded = dataset.encode_dataset(feature_type="mfp_mordred")
space = FormulationSpace.from_dataset(encoded)

optimizer = Optimizer(space=space, surrogate_type="rf_ucb", candidate_pool=encoded.df, batch_size=24)
suggestions = optimizer.suggest(output_csv="lnpdb_round1.csv")
```

</details>

### Input format

Each row is one LNP formulation. Required columns:

| Column | Description |
|--------|-------------|
| `IL_name` | Ionizable lipid name |
| `IL_SMILES` | Ionizable lipid SMILES (optional if IL identity is fixed) |
| `IL_molratio` | IL molar ratio |
| `IL_to_nucleicacid_massratio` | IL:nucleic acid mass ratio |
| `HL_name`, `HL_SMILES`, `HL_molratio` | Helper lipid |
| `CHL_name`, `CHL_SMILES`, `CHL_molratio` | Cholesterol |
| `PEG_name`, `PEG_SMILES`, `PEG_molratio` | PEG lipid |
| `Experiment_value` | Functional readout (e.g., transfection) |

---

## Retrospective Benchmark

[`retrospective/`](retrospective) holds the benchmarking reported in the LEAP
manuscript, runnable as it was run, driving the same optimizer code as the
examples above — the parameter types in `space/parameters.py` and the Kriging
Believer batch acquisition in `optimization/acquisition.py`.

Replays two published LNP libraries as if each had been screened one batch at a
time, and scores each arm against the library's true top five:

| Dataset | LNPs | What varies | Batch 0 |
|---|---|---|---|
| `KW_2014` (Kauffman et al. 2014) | 1182 | ionizable lipid only | 118 LNPs (~10%) |
| `YZ_2022` (Zhu et al. 2022) | 1080 | helper lipid, N:P ratio, molar ratios | 108 LNPs (~10%) |

Batch 0 is that ~10% of the library, drawn from the lower range of the measured
values; the 15 batches after it are 24 LNPs each, so an arm ends having measured
40% (KW_2014) to 43% (YZ_2022) of the library. The arms are GP-UCB, RF-UCB, RF
greedy, LiON greedy (chemprop MPNN), XGB-UCB, GP-EI and random selection, with
LiON fingerprints or Morgan + Mordred fingerprints, any number of fingerprint
PCs, and three different batch-0 schemes. Includes both datasets, the analysis
code and the manuscript figures.

```bash
cd retrospective
python scripts/run_benchmark.py --dataset YZ_2022 --strategy ucb    --seeds 1 30 --n-jobs 8
python scripts/run_benchmark.py --dataset KW_2014 --strategy ucb    --seeds 1 30 --n-jobs 8
python scripts/run_benchmark.py --dataset YZ_2022 --strategy random --seeds 1 30
python scripts/run_benchmark.py --dataset KW_2014 --strategy random --seeds 1 30
python scripts/make_figures.py
```

`run_benchmark.py` runs one arm on one dataset over a range of seeds, writing
`results/<dataset>/<arm>/seed_NNN.json`:

| Argument | Meaning |
|---|---|
| `--dataset KW_2014` | Which library to replay: a config name in `retrospective/configs/datasets`, so `KW_2014`, `KW_2014_mfp_mordred`, `YZ_2022` |
| `--strategy ucb` | The arm: `ucb` (GP-UCB), `ei` (GP-EI), `rf`, `xgb` or `random`. LiON greedy has its own script, `run_lion.py` |
| `--seeds 1 30` | Inclusive seed range: seeds 1 through 30, one independent replay each. The seed fixes which LNPs land in batch 0 and the GP's restarts, so the 30 runs differ only by seed — they are what the median and the 5th–95th percentile band are computed over. Defaults to `seeds` in `configs/benchmark.yaml` |
| `--n-jobs 8` | Run 8 seeds at once. Changes how long the command takes, never the results, since each seed is self-contained |
| `--greedy` | `rf` only: take the highest predictions with no uncertainty term — the RF greedy arm |
| `--kappa 5` | Override the UCB weight (default 1, the selected value); `--xi` does the same for GP-EI's improvement margin |
| `--features lion_fp_PC=6` | Keep only the first N columns of a feature family, for the fingerprint-count comparison. Also `--features helperlipid_mfp_pc=2 helperlipid_mordred_pc=2` |
| `--set init_scheme=uniform` | Override any benchmark setting, e.g. `--set gp_alpha=1e-8 num_batches=10`. The batch-0 schemes are `lower_range` (the default), `uniform` and `space_filling` |
| `--overwrite` | Rerun seeds that already have a saved result instead of skipping them |

`make_figures.py` reads whatever is in `results/` and redraws the panels:
`--datasets`, `--seeds FIRST LAST`, `--top-n` (default 5) and `--out`.

See [retrospective/README.md](retrospective/README.md) for every arm, the
feature-count and batch-0 options, and the hyperparameter sweep. The prospective
counterpart — proposing the next round of a live campaign over continuous molar
ratios — is `LNPBO.optimization.campaign.propose_next_round`.

---

## Strategies

The arms reported in the manuscript, and how to ask for each one:

| Arm | Call |
|-----|------|
| GP-UCB | `Optimizer(space=space, surrogate_type="gp", acquisition_type="UCB", kappa=1.0, candidate_pool=encoded.df)` |
| GP-EI | `Optimizer(space=space, surrogate_type="gp", acquisition_type="EI", xi=0.01, candidate_pool=encoded.df)` |
| RF-UCB | `Optimizer(space=space, surrogate_type="rf_ucb", kappa=1.0, candidate_pool=encoded.df)` |
| RF greedy | `Optimizer(space=space, surrogate_type="rf_ucb", kappa=0.0, candidate_pool=encoded.df)` |
| XGB-UCB | `Optimizer(space=space, surrogate_type="xgb_ucb", kappa=1.0, candidate_pool=encoded.df)` |
| XGB greedy | `Optimizer(space=space, surrogate_type="xgb", candidate_pool=encoded.df)` |

**Acquisition functions** (GP surrogates): `"UCB"` (upper confidence bound) and
`"EI"` (expected improvement). `kappa` controls exploration for UCB, `xi` for EI.
The tree surrogates carry their own acquisition, so `acquisition_type` is ignored
for them.

**Batch strategies:** `"kb"` (Kriging Believer) for the GP, `"greedy"` (top-K by
score) for the tree surrogates. The GP's `gp_engine` chooses the backend:
`"botorch"` scores a discrete candidate pool, `"sklearn"` optimizes the
acquisition continuously, as the live campaign did.

For the random baseline and the LiON-greedy arm, both of which score a fixed
library rather than a formulation space, see [`retrospective/`](retrospective).

---

## Molecular Encodings

Pass any name below as the `feature_type` argument to `encode_dataset()`:

```python
encoded = dataset.encode_dataset(feature_type="mfp_mordred")
```

| `feature_type` | Description | Best for | Reference |
|----------|-------------|----------|-----------|
| `lion` | LiON lipid-specific embeddings | Lipid-tailored representations | [Witten et al., 2025](https://www.nature.com/articles/s41587-024-02490-y) |
| `mfp` | Morgan fingerprints (2048-bit) | Fast baseline | [Rogers & Hahn, 2010](https://doi.org/10.1021/ci100050t) |
| `mordred` | Mordred 2D descriptors (`uv sync --extra mordred`) | Rich physicochemical features | [Moriwaki et al., 2018](https://doi.org/10.1186/s13321-018-0258-y) |
| `mfp_mordred` | Morgan fingerprints + Mordred descriptors | The manuscript's Morgan + Mordred arm | |

Each encoder is reduced to principal components, five for the ionizable lipid and
three for the other roles by default. For per-role encoders and PC counts, see the
[encodings guide](https://evancollins1.github.io/LNPBO/guide/encodings/).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
