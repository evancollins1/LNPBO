# Figures

The SVGs in this folder are the panels as published. `scripts/make_figures.py`
writes to `figures/regenerated/` and the notebook to `figures/notebook/`, so
neither overwrites them.

Every panel: median across 30 seeds (seeds 1-30) with a band spanning the 5th to
95th percentile of seeds — the spread of individual campaigns, not a confidence
interval of the median. Dashed line: the mean of the library's true top five
("the ceiling"). Arms within a panel share batch 0 for each seed. y is the FLuc
RLU z-score, x is the experiment batch, batches of 24, lower-range start, 15
batches. BO is GP-UCB with Kriging Believer batches at κ = 1, α = 0.3.

| Panel | File |
|---|---|
| 2b | `fig2b_YZ_2022_bo_k1_alpha0.3_vs_random_top5_mean_30seeds.svg` |
| 2c | `fig2c_KW_2014_bo_k1_alpha0.3_vs_random_top5_mean_30seeds.svg` |
| S1A | `figS1A_KW_2014_bo_rf_lion_random_top5_mean_30seeds.svg` |
| S1B | `figS1B_KW_2014_table.svg`, `figS1B_KW_2014_table.csv` |
| S2A | `figS2A_YZ_2022_grid_default_k0.01_alpha1e-8.svg` |
| S2B | `figS2B_KW_2014_found_all5_vs_batch_default_k0.01_alpha1e-8.svg` |
| S2C | `figS2C_KW_2014_tuned_vs_default_k0.01_alpha1e-8_vs_random_top5_mean_30seeds.svg` |
| S3A, S3B | `figS3{A,B}_*_bo_k1_alpha0.3_start_schemes_top5_mean_30seeds.svg` |
| S4A, S4B | `figS4{A,B}_*_bo_k1_alpha0.3_initial_size_top5_mean_30seeds.svg` |
| S5 | `figS5_YZ_2022_bo_k1_alpha0.3_helper_lipid_pcs_top5_mean_30seeds.svg` |
| S5 inset | `helper_lipid_pcs_explained_variance_elbow_YZ_2022.svg` |

## What the panels show

**2b, 2c — BO against random.** YZ_2022: BO recovered all five top LNPs in 30/30
seeds (median batch 4), random in 1/30. KW_2014: BO 30/30 (median batch 9),
random 0/30.

**S1 — surrogates and representations on KW_2014.**

| Arm | AUC of median | Found all five | Batch median reaches ceiling | Within 1% of ceiling |
|---|---|---|---|---|
| GP-UCB, LiON FPs | 63.42 | 30/30 | 9 | 3 |
| GP-UCB, Morgan+Mordred FPs | 62.96 | 17/30 | 15 | 5 |
| RF-UCB (κ = 1) | 63.18 | 18/30 | 13 | 4 |
| LiON (greedy) | 60.33 | 30/30 | 9 | 6 |
| Random | 54.59 | 0/30 | NA | NA |

The six Morgan+Mordred PCs replace all 20 LiON PCs. Those PCs take only ~255-275
distinct values across the 1182 LNPs, which may be why that arm stalls below the
ceiling; that explanation is untested.

**S2 — hyperparameter grid.** The κ = 0.01, α = 1e-8 cell shown as the "default"
ranks 39th of 40 on YZ_2022. On the held-out KW_2014, the YZ-selected cell was
faster than that default in 29 seeds, tied in 1 and slower in 0 (Wilcoxon
p = 2.5e-6); it found all five in 30/30 against 8/30. Note that the paper's
original setting (κ = 5, α = 1e-6) is stronger than this default — 23rd of 40 on
YZ, 19/30 on KW — so the gap in S2 is wider than against that setting.

**S3 — batch-0 scheme.** All 30/30 under every scheme. YZ_2022 reached the
ceiling at batches 4 / 3 / 2 and KW_2014 at 9 / 8.5 / 7 for capped random,
uniform random and space-filling starts.

**S4 — initial-set size** (1 / 5 / 10 / 20% of the library). YZ_2022 all 30/30 at
batches 7 / 5 / 4 / 4; KW_2014 28 / 29 / 30 / 30 of 30 at batches 11 / 9 / 9 / 8.
x counts batches, so the larger initial sets have also measured more LNPs by any
given batch.

**S5 — number of helper-lipid PCs** on YZ_2022, k PCs from each of the Morgan and
Mordred families (k = 3 is the Fig. 2b setting):

| Helper-lipid PCs | AUC of median | Found all five | Batch median reaches ceiling |
|---|---|---|---|
| 0 | 57.29 | 21/30 | 11 |
| 1 per family | 58.43 | 30/30 | 7 |
| 2 per family | 59.73 | 30/30 | 4 |
| 3 per family (current) | 59.68 | 30/30 | 4 |
| 4 per family | 59.52 | 30/30 | 4 |
| 5 per family | 59.53 | 30/30 | 4 |
| Random | 48.52 | 1/30 | never |

YZ_2022 has only 6 distinct helper lipids, so 2 PCs per family already separate
them and the differences from k = 2 to 5 (59.52 to 59.73) are small; no paired
test was run. At k = 0 the helper lipid is invisible to the surrogate and the 1080
LNPs collapse to 180 distinct feature vectors.

Reproduce any panel with `scripts/run_benchmark.py` followed by
`notebooks/retrospective_figures.ipynb` or `scripts/make_figures.py`; see
[../README.md](../README.md).
