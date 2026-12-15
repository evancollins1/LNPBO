# Retrospective datasets

Two published LNP libraries, processed into one row per formulation with the
molecular features the surrogates read. Values are the published measurements;
nothing here was measured for this work.

## `KW_2014_processed.csv` — 1182 rows, 106 columns

Kauffman et al., *Nano Letters* 2014 (PMID in `Publication_PMID`): an ionizable
lipid library at one fixed formulation, so the ionizable lipid is the only thing
that varies.

| Columns | What they are |
|---|---|
| `Experiment_value` | the target: FLuc RLU, z-scored |
| `IL_name`, `IL_SMILES`, `IL_head_*`, `IL_tail*_*` | the ionizable lipid and its fragments; `IL_SMILES` is what the LiON/chemprop arm trains on |
| `lion_fp_PC1..20` | PCs of the LiON lipid-specific fingerprint — the features used by the main `KW_2014` config |
| `ionizablelipid_mfp_pc1..n`, `ionizablelipid_mordred_pc1..n` | PCs of count-Morgan fingerprints and Mordred descriptors — the features used by `KW_2014_mfp_mordred` |
| `HL_*`, `CHL_*`, `PEG_*`, `*_molratio`, `Dose_*`, `Route_of_administration` | the rest of the formulation; constant across all 1182 rows |

1182 rows cover 1157 distinct lipids, so a few feature vectors repeat. The config
therefore sets `allow_duplicate_points: true`; the arms still never measure the
same row twice.

## `YZ_2022_pdna_processed.csv` — 1080 rows

Zhu et al. 2022: 6 helper lipids × N:P ratio × molar ratios, one file per cargo.

| Columns | What they are |
|---|---|
| `transfection_pdna_log_zscore` | the target: z-score of log10 transfection |
| `helperlipid_mfp_pc1..5`, `helperlipid_mordred_pc1..5` | helper-lipid structure; the main config uses the first 3 of each |
| `np_ratio` | N:P ratio, treated as a discrete parameter |
| `ionizablelipid_molratio`, `helperlipid_molratio`, `cholesterol_molratio`, `peg_molratio` | the molar-ratio simplex |

With only 6 distinct helper lipids, 2 PCs per family already separate them; more
PCs change the geometry the surrogate sees rather than adding information. With 0
helper-lipid PCs the 1080 LNPs collapse to 180 distinct feature vectors, which is
why that configuration needs `allow_duplicate_points: true`.
