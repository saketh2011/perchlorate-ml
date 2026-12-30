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

## 2026-12-23 — Switched to the imputed 2,029-accession panel

Source: Arouisse et al. 2020, filter95 release (figshare 11346875),
PLINK format, 2,815,990 SNPs. Kept every 28th -> 100,572, then MAF > 0.05
-> 48,911 SNPs.

Matched accessions per stress, old panel -> new:
salt 135 -> 326, molybdate 149 -> 343, zinc_def 128 -> 229,
iron_def 129 -> 225, lead_soil 81 -> 200.

lead_soil was dropped earlier for having 81 matched accessions, below the
PLAN.md minimum of 100. With the larger panel it has 200 and is reinstated.
The rule is now applied automatically in scripts 07-09 rather than hardcoded,
so it applies in both directions.

Expected noise floor, 1/sqrt(n-3): 0.054 (molybdate) to 0.071 (lead_soil),
down from 0.089. Smallest detectable correlation falls from ~0.21 to ~0.13-0.15.

Caveat: the two panels do not share a SNP set (10.7M sequenced vs 2.8M imputed),
so differences between panels could come from accessions or markers. If the
larger panel yields signal, rerun restricted to shared positions to separate them.

## 2026-12-26 — Gene checks

Analysis A: SHAP importances from the molybdate model tested against MOT1
(AT2G25680, chr2:10,933,005-10,934,604, TAIR10; Baxter et al. 2008).
7 of the top 100 SNPs fall within 25 kb of MOT1 (expected 0.047), 149-fold,
p = 0.0001 (floor with 10,000 draws). The #1 SNP genome-wide is 5 kb from the
gene. Iron deficiency control: 0 hits, best rank #17,729.

Analysis B: same importances tested against 59 anion transporter genes
(16 nitrate, 12 sulfate, 12 chloride, 19 other) from Ensembl TAIR10 r63.
MOT1 reproduced as a positive control. No family enriched for either stress
(all p > 0.21). Each family also scored with the MOT1 region removed, since
MOT1 is in the sulfate transporter family.

Interpretation: the detectable variation is concentrated in one large-effect
transporter, not spread across anion transport generally.

Limitations: ~0.25 hits expected per family, so only strong enrichment is
detectable; candidate genes found by name/description matching.

## 2026-12-26 — Corrections to earlier entries

Reviewing the record before writing up. Earlier entries overstated several
things. Correcting here rather than editing them, so the history stays intact.

1. MOT1 distances. An earlier note said the top SHAP SNP sits 5 kb from MOT1.
   It does not. The #1 SNP (chr2_10908989) is 24.0 kb upstream, inside the
   25 kb window by about 1 kb. The 5.5 kb SNP (chr2_10927521) ranks #4.
   What is solid: four of the top five SNPs genome-wide lie within a 90 kb
   stretch of chr2 centred on MOT1 (10,907,573 / 10,908,989 / 10,927,521 /
   10,999,925).

2. The permutation p = 0.0001 assumes the 7 window hits are independent. They
   are not; they are one region in linkage disequilibrium, sampled repeatedly.
   The claim that holds without that assumption: the single highest-importance
   SNP of 48,911 fell within 25 kb of the known causal gene, probability
   23/48,911 = 1 in 2,100 by chance.

3. Pre-registration. PLAN.md pre-registers: the 100-accession minimum, one
   primary trait per stress, ridge regression, and the full cross-stress
   design (primary/exploratory split, Bonferroni alpha = 0.025).
   PLAN.md does NOT pre-register the p < 0.05 within-stress gate; that was
   written down on Dec 24, after the Dec 23-24 shuffle results. It also does
   not contain any "exactly 2 usable stresses" fallback rule. Neither should
   be described as pre-registered.

4. PLAN.md still specifies 5 folds and the 1001 Genomes panel at every 100th
   SNP. The analysis used 3 folds and the Arouisse 2,029 panel at every 28th
   SNP. Both changes are logged, but PLAN.md was never amended.

5. The fold change from 5 to 3 was made on Dec 21, after the Dec 20
   random-fold benchmark scores had been seen. It was made before any
   ancestry-grouped score existed, which is the accurate statement. An earlier
   entry said "without looking at any model score", which is wrong.

6. Scope of the conclusion. Transfer was formally tested between two traits
   only: iron-deficiency tolerance and molybdenum accumulation. Molybdate is
   a metal accumulation trait, not a stress tolerance trait. The supported
   statement is "no transfer detected between iron-deficiency tolerance and
   molybdenum accumulation", not "stress tolerance does not transfer".
   The idea that each trait rests on its own loci is a hypothesis consistent
   with these results, not a finding.

## 2026-12-26 — Region lookups

chr2_10908989 (rank 1, molybdate): inside BGLU14 (AT2G25630, beta glucosidase
14, 10,908,360-10,909,880). MOT1 is 24.0 kb away. The rank-4 SNP
(chr2_10927521) is 5.5 kb from MOT1, intergenic near emb2410.

Revised wording for the MOT1 result: the model's top signals cluster in a
~93 kb region of chr2 (10,907,573-10,999,925) that contains MOT1. The highest-
importance SNP of 48,911 lies 24 kb from MOT1. Whether these SNPs tag the MOT1
haplotype through linkage or mark a separate nearby variant cannot be
determined from this data. "The model located the region containing MOT1" is
supported; "the model found MOT1" is not.

chr5 secondary peak (ranks 6-7, two adjacent SNPs at ~18,605,421 and
~18,605,871): nearest genes PYL11 (0.7 kb) and PYL12 (1.0 kb), both ABA
receptors; also CIPK19/CIPK20 (17-19 kb) and DOG1 (13.9 kb). ABA is central to
abiotic stress signalling, which makes this interesting, but DOG1 is strongly
geographically structured, so residual population structure is an alternative
explanation. Two adjacent SNPs is one observation. Recorded as a lead, not a
finding.

## 2026-12-29 — Corrections

- src/06 had the accession count hardcoded in the PCA figure title, so the
  2,029-panel figure was captioned "1,135". Title now reads the count from the
  data. Figure regenerated; folds and all downstream results unchanged.
- Data Check 1 write-up quoted PC1 8.7% / PC2 3.5%, which are the 1,135-panel
  values. The 2,029 panel gives 7.0% / 3.4%. Corrected.

## 2026-12-29 — Phase 2 accession selection

Within each 2x2 cell, picked from the 12 most extreme candidates the 4 that
maximise genome-wide pairwise diversity, rather than the 4 most extreme.

Comparison, extremity alone vs extremity + diversity:
mean pairwise difference 0.5225 -> 0.5331; ancestry groups 6 -> 7 of 9;
anion-transporter SNPs varying 447 -> 438 of 523.

The gain is marginal: the extremity-only set was already diverse. Kept the
diversity-weighted set because ancestry coverage makes no assumption about
mechanism, whereas candidate-gene coverage assumes perchlorate moves through
anion transporters, which is untested.

What this buys: 16 accessions spanning 7 of 9 ancestry groups, with 84% of
candidate-gene SNPs polymorphic within the set. A null result in Phase 2 can
therefore be attributed to the trait rather than to narrow sampling.

Adding Col-0 as a 17th reference accession, outside the 2x2 design, so doses
and root lengths can be compared with published work.