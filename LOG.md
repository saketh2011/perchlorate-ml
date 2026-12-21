\# Project log



\## 2026-12-20 — Data check #1



\*\*Setup\*\*

\- Created repo, folders, .gitignore, PLAN.md (rules committed before any results).

\- Installed pandas, numpy, scipy, scikit-learn, xgboost, h5py, matplotlib.

\- Hit an SSL certificate error downloading from AraPheno; fixed with `pip install truststore`.



\*\*Finding stresses\*\*

\- AraPheno has 30 studies and 536 phenotypes.

\- My keyword filter matched 528 of 536, because "ion" appears inside words like

&#x20; "condition" and "definition". The filter was useless, so I chose stresses by

&#x20; reading the study names and descriptions instead.

\- Picked 5 stresses from 5 different studies. Three of them measured the same

&#x20; trait under stress and under control, so I could compute true tolerance

&#x20; indices (stressed / control) rather than raw values.



\*\*Phenotypes collected\*\*

| stress | trait | IDs | accessions |

|---|---|---|---|

| salt | main root length 125 mM NaCl / 0 mM | 680/640 | 326 |

| zinc\_def | root length day 7 -Zn / +Zn | 767/760 | 229 |

| iron\_def | relative growth rate -Fe / full MS | 717/718 | 225 |

| lead\_soil | growth rate on Pb mine soil (no control exists) | 1389 | 205 |

| molybdate | leaf Mo98 concentration (anion uptake) | 286 | 350 |



\- My accession estimate for molybdate (2702) was wrong because that study reports

&#x20; 0 replicates; the real count is 350.

\- All five histograms show real spread, no spikes. iron\_def and molybdate are

&#x20; right-skewed; Spearman is rank-based so this does not affect the models.



\*\*Genotypes\*\*

\- Downloaded 1001\_SNP\_MATRIX.tar.gz (317 MB) from the 1001 Genomes data center.

\- File contains 10,709,949 SNPs x 1,135 accessions.

\- Kept every 100th SNP -> 107,100. Removed MAF

## 2026-12-21 — Shuffled-label controls: no stress passes the gate

Ran 100 within-ancestry-group shuffles per stress under grouped 3-fold CV.
Observed scores recomputed with the same faster model settings (150 trees,
max_bin=16) so observed and null are directly comparable.

| stress | n | observed | null mean | null sd | p |
|---|---|---|---|---|---|
| iron_def | 129 | +0.198 | +0.074 | 0.095 | 0.099 |
| salt | 135 | -0.097 | -0.124 | 0.087 | 0.356 |
| molybdate | 149 | -0.007 | -0.044 | 0.114 | 0.386 |
| zinc_def | 128 | -0.171 | -0.056 | 0.085 | 0.960 |

NONE pass the pre-registered gate (p < 0.05). Iron deficiency is closest at
p = 0.099.

Key observation: null distributions are not centred on zero (iron +0.074,
salt -0.124), because shuffling within ancestry groups preserves group mean
tolerance. Comparing observed scores to zero would have been wrong.

The measured null SD (0.085-0.114) matches the theoretical sampling error of a
correlation, 1/sqrt(n-3) = 0.089 at n=129. So the noise floor is a property of
sample size, not of the pipeline. At n~130 no true correlation below ~0.2 is
detectable by any method.

## 2026-12-21 — Ridge regression does not rescue prediction

| stress | n | xgboost | ridge |
|---|---|---|---|
| iron_def | 129 | +0.198 | +0.160 |
| zinc_def | 128 | -0.171 | -0.149 |
| molybdate | 149 | -0.007 | -0.194 |
| salt | 135 | -0.097 | -0.247 |

Both model classes fall within the +/-0.2 noise floor, so differences between
them are not interpretable. The hypothesis that tree ensembles were the wrong
tool for polygenic traits is not supported. Sample size remains the binding
constraint.
