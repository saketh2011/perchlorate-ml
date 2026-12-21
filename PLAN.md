\# Analysis plan (written before any results)



\- A stress is included only if it has data for at least 100 accessions.

\- One primary trait per stress, chosen before modeling.

\- Genotypes: 1001 Genomes imputed SNP matrix, every 100th SNP kept,

&#x20; then SNPs with minor allele frequency below 0.05 removed.

\- Model: XGBoost regression, scored by Spearman correlation.

\- Cross-validation: 5 folds.



\## Addition, 2026-12-21 (before running)



Adding ridge regression as a second model class, evaluated under the same

ancestry-grouped folds as XGBoost. Rationale: tree ensembles are poorly suited

to highly polygenic traits where thousands of variants each contribute small

additive effects. Ridge regression on standardised markers is the standard

approach in genomic prediction (equivalent to GBLUP/rrBLUP).



Applied identically to every stress. Both models reported for all stresses

regardless of which performs better. Ridge shrinkage is tuned inside the

training folds only.

