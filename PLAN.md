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

## Phase 2 pre-registration, 2026-12-26 (before generating the ranking
## or ordering any seeds)

Corrections to the Phase 1 record, stated here because PLAN.md was never
amended during Phase 1:
- Folds: 3, not the 5 originally written. Changed 2026-12-21.
- Genotypes: Arouisse et al. 2020 imputed panel (2,029 accessions, filter95),
  thinned to every 28th SNP then MAF > 0.05. Not the 1001 Genomes panel at
  every 100th SNP as originally written.
- The p < 0.05 within-trait gate was applied but documented after the shuffle
  results existed. It is not pre-registered and will not be described as such.

PHASE 2 DESIGN, fixed in advance:

Accessions: 16, chosen by a 2 x 2 design crossing known salt tolerance
(tolerant / sensitive) with the gated models' predicted perchlorate ranking
(predicted tolerant / predicted sensitive), 4 per cell. Selection is made by
src/14_phase2_accessions.py from existing data, before any growing.

Dose: determined by a pilot on 3-4 accessions, targeting roughly 50% root
growth inhibition. The pilot dose is fixed before the main experiment begins.

Measurement: root length on perchlorate plates and control plates.
Primary trait: tolerance index = perchlorate root length / control root
length, the same metric used in Phase 1.

PRIMARY HYPOTHESIS TEST: Spearman correlation between measured perchlorate
tolerance and published salt tolerance across the 16 accessions.
Null: no correlation.

PREDICTION, recorded in advance: the gated models' perchlorate ranking will
NOT predict measured perchlorate tolerance. Phase 1 found no transfer between
traits, so the ranking has no support. A Spearman correlation between
predicted rank and measured tolerance that is indistinguishable from zero
confirms the Phase 1 conclusion. A positive correlation would contradict it
and require Phase 1 to be revisited.

Secondary: measured perchlorate tolerance correlated against published zinc,
iron and molybdate values for the same accessions.

Analysis is fixed here. With n = 16 the study is small; effect sizes and
confidence intervals will be reported, not just p-values.