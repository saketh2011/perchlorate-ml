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

## Cross-stress analysis design, 2026-12-24 (before running)

PRIMARY (hypothesis tests): ordered pairs where BOTH stresses passed the
within-stress gate -- iron_def and molybdate, giving 2 directional tests.
Rationale: a model trained on a stress whose own trait is unpredictable
cannot be expected to transfer, so untested stresses are not valid sources.
Each pair gets its own within-ancestry-group shuffled null (100 shuffles).
Bonferroni correction across the 2 tests, so alpha = 0.025.

EXPLORATORY (no hypothesis tests): observed cross-stress scores for all 25
ordered pairs, reported as a heatmap and labelled exploratory. No significance
claims from these.

Note on the gate: PLAN.md originally defined the gate on cross-stress
performance. It has been applied as a within-stress prerequisite instead,
which is stricter and must be passed before a stress can be a training source.
