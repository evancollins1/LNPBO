# CLI Reference

LNPBO provides the `lnpbo` command-line interface with five subcommands for encoding, optimization, result registration, ionizable lipid proposal, and model checkpointing.

---

## `lnpbo encode`

Encode a raw LNPDB-format CSV into numeric features (molecular fingerprints, descriptors, embeddings) with optional dimensionality reduction.

```bash
# LANTERN-style encoding (count Morgan FP + RDKit descriptors, 5 PCs each for IL)
lnpbo encode --input raw_data.csv --output encoded.csv \
    --IL-n-pcs-lion 5 \
    --HL-n-pcs-morgan 3 --HL-n-pcs-mordred 3

# Morgan fingerprints only
lnpbo encode --input raw_data.csv --output encoded.csv \
    --IL-n-pcs-morgan 5 --HL-n-pcs-morgan 3

# LiON embeddings (cannot combine with Morgan/Mordred for IL)
lnpbo encode --input raw_data.csv --output encoded.csv \
    --IL-n-pcs-lion 5 --HL-n-pcs-morgan 3
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--input` | *required* | Path to raw LNPDB-format CSV |
| `--output` | *required* | Path for encoded output CSV |
| `--{ROLE}-n-pcs-morgan` | 0 | Morgan fingerprint PCs (ROLE: IL, HL, CHL, PEG) |
| `--{ROLE}-n-pcs-mordred` | 0 | Mordred descriptor PCs |
| `--IL-n-pcs-lion` | 0 | LiON embedding PCs (IL only; cannot combine with Morgan/Mordred for IL) |
| `--reduction` | `pls` | Dimensionality reduction: `pca`, `pls`, or `none` |
| `--only-encodings` | false | Output only per-lipid encoding tables |

---

## `lnpbo suggest`

Suggest the next batch of formulations using a surrogate model and acquisition function.

```bash
lnpbo suggest --dataset encoded.csv --output round1.csv \
    --surrogate-type gp --gp-engine botorch --batch-size 12 --kappa 5.0
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | *required* | Path to encoded dataset CSV |
| `--output` | *required* | Output CSV path for suggestions |
| `--surrogate-type` | `xgb_ucb` | Surrogate model (see [Optimization Strategies](strategies.md) and [Surrogate Models](../surrogates.md)) |
| `--acquisition-type` | `UCB` | Acquisition function: `UCB` or `EI` |
| `--batch-strategy` | `kb` | Batch strategy: `kb` (GP) or `greedy` (discrete) |
| `--batch-size` | 12 | Number of formulations to suggest |
| `--kappa` | 5.0 | UCB exploration parameter |
| `--xi` | 0.01 | EI exploration parameter |
| `--seed` | 1 | Random seed |
| `--normalize` | `copula` | Target normalization: `copula`, `zscore`, `none` |
| `--reduction` | `pca` | Dimensionality reduction: `pca`, `pls`, `none` (note: `encode` defaults to `pls`) |
| `--feature-type` | `lion` | Molecular encoding: `lion`, `mfp`, `mordred`, `mfp_mordred` |
| `--pool` | dataset | Path to candidate pool CSV (uses dataset if not set) |
| `--gp-engine` | `botorch` | GP backend: `botorch`, `sklearn` |
| `--context-features` | false | Include context features in the surrogate model |
| `--alpha` | 1e-6 | Noise regularization for sklearn GP |
| `--surrogate-kwargs` | None | JSON string of extra surrogate keyword arguments |

---

## `lnpbo register`

Register completed experimental results back into the dataset for the next optimization round.

```bash
lnpbo register --dataset round1.csv --results results.csv --output updated.csv
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | *required* | Path to current dataset CSV |
| `--results` | *required* | Path to CSV with completed results (must contain `Formulation_ID`, `Round`, `Experiment_value`) |
| `--output` | *required* | Output path for updated dataset CSV |

---

```bash
lnpbo checkpoint save --model model.joblib --surrogate-type gp \
    --columns cols.joblib --output-dir checkpoint_dir \
    --scaler scaler.joblib --round 0
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | *required* | Path to serialized model |
| `--surrogate-type` | *required* | Surrogate family identifier (e.g., `gp`, `xgb_ucb`, `rf_ucb`) |
| `--columns` | *required* | Path to serialized column list (joblib) |
| `--output-dir` | *required* | Output checkpoint directory |
| `--scaler` | None | Path to serialized scaler (joblib) |
| `--round` | 0 | Current BO round number |

### `lnpbo checkpoint load`

```bash
lnpbo checkpoint load checkpoint_dir
```

| Argument | Default | Description |
|----------|---------|-------------|
| `checkpoint_dir` | *required* | Path to checkpoint directory |

Prints the checkpoint metadata (JSON), model type, scaler type, and feature column count.
