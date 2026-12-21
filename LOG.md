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

