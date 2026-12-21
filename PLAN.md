\# Analysis plan (written before any results)



\- A stress is included only if it has data for at least 100 accessions.

\- One primary trait per stress, chosen before modeling.

\- Genotypes: 1001 Genomes imputed SNP matrix, every 100th SNP kept,

&#x20; then SNPs with minor allele frequency below 0.05 removed.

\- Model: XGBoost regression, scored by Spearman correlation.

\- Cross-validation: 5 folds.

