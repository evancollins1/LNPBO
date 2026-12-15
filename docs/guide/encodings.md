# Molecular Encodings

LNPBO supports the three molecular encoding schemes compared in the LEAP manuscript for representing lipid identity. The choice of encoding affects how structural differences between lipids are captured by the surrogate model.

Encodings are applied per-component (IL, HL, CHL, PEG) and can be combined with PCA or PLS for dimensionality reduction.

---

## Overview

| Encoding | Key | Dimensionality | Description |
|----------|-----|----------------|-------------|
| LiON | `lion` | 256 | Lipid-specific pretrained embeddings |
| Morgan FP | `mfp` | 2048 (binary) | Circular substructure fingerprints |
| Mordred Descriptors | `mordred` | ~1600 | Comprehensive 2D molecular descriptors |
| Morgan + Mordred | `mfp_mordred` | both | The manuscript's Morgan + Mordred arm |

---

## LiON (`lion`)

Lipid-specific embeddings from the LiON model, trained on lipid nanoparticle activity data. These embeddings are tailored to the ionizable lipid design space.

```python
encoded = dataset.encode_dataset(
    feature_type="lion",
    target_train_idx=list(train_df.index),   # required: LiON fits on targets
)
```

LiON embeddings are produced by a chemprop v1 D-MPNN, which needs its own
virtualenv (see the install notes in `pyproject.toml`). The encoder is fit on
measured targets, so `target_train_idx` is required: it names the training rows,
keeping held-out targets out of the representation.

LiON was developed specifically for LNP applications, encoding structure-activity knowledge from lipid transfection data. In the retrospective benchmark it was the strongest representation on both published libraries.

**Reference:** Witten, J. et al. "Artificial intelligence-guided design of lipid nanoparticles for pulmonary gene therapy." *Nat. Biotechnol.*, 2025.

---

## Morgan Fingerprints (`mfp`)

Binary circular fingerprints based on atom neighborhoods of radius 3, hashed to 2048 bits. A standard cheminformatics representation.

```python
encoded = dataset.encode_dataset(feature_type="mfp")
```

Morgan fingerprints are fast to compute and provide a reasonable baseline encoding. They capture substructure presence/absence but lose count information.

**Reference:** Rogers, D. & Hahn, M. "Extended-connectivity fingerprints." *J. Chem. Inf. Model.* 50(5), 2010.

---

## Mordred Descriptors (`mordred`)

Comprehensive 2D molecular descriptors computed by the Mordred package (~1600 descriptors after dropping constant and correlated features). Requires the `mordred` optional dependency.

```python
# Requires: pip install "LNPBO[mordred]"
encoded = dataset.encode_dataset(feature_type="mordred")
```

Mordred provides the richest physicochemical feature set but at higher dimensionality. Best suited when larger training sets are available.

**Reference:** Moriwaki, H. et al. "Mordred: a molecular descriptor calculator." *J. Cheminformatics* 10(1), 2018.

---

## Morgan + Mordred (`mfp_mordred`)

Morgan fingerprints and Mordred descriptors together, each reduced to principal components. This is the non-LiON representation the manuscript compared against.

```python
encoded = dataset.encode_dataset(feature_type="mfp_mordred")
```

---

## Dimensionality Reduction

All encodings can be combined with PCA or PLS reduction via the `compute_pcs` function. The `encode_dataset` method handles this automatically.

### PCA (Default)

Unsupervised reduction that retains the top principal components of the fingerprint matrix.

### PLS

Supervised reduction using partial least squares regression. PLS components are linear combinations that maximize covariance with the target variable, potentially providing more informative low-dimensional representations for prediction.

```python
encoded = dataset.encode_dataset(
    feature_type="lion",
    reduction="pls",
)
```

!!! note
    PLS reduction requires target values (`Experiment_value`) for fitting the projection. In prospective use, the PLS model is fit on the training data and applied to the candidate pool.

---

## Custom Encoding Configuration

For fine-grained control over encoders and PC counts per component role:

```python
from LNPBO.data.dataset import encoders_for_feature_type

# 5 PCs for IL, 3 for other components
encoders = encoders_for_feature_type("lion", il_pcs=5, other_pcs=3)
# => {"IL": {"lion": 5},
#     "HL": {"lion": 3}, ...}

encoded = dataset.encode_dataset(encoders=encoders)
```

---

## Choosing an Encoding

| Scenario | Recommended Encoding |
|----------|---------------------|
| Default / general use | `lion` |
| Lipid-specific pretrained features | `lion` |
| Fast baseline | `mfp` |
| Rich physicochemical features | `mordred` or `mfp_mordred` |
| Ratio-only optimization (no structural variation) | No encoding needed |
