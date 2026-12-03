# Group 1 computed results

The planned descriptive analyses have been executed on the local PhysioNet 2019 data. The results show modest associations with later observed labels and recurring pre-label sequences. Clusters are stable under patient subsampling but change substantially under robust scaling. These findings do not establish clinical phenotypes, causation, or predictive performance.

## Cohorts and preparation

The full audit covers 40,336 records and 1,552,210 hourly rows. The primary admission-aligned cohort contains 23,216 records, including 1,154 with a later observed positive label. The persistent global manifest assigns all records once, including those used only for temporal analysis.

Discovery contains 16,251 primary records and 808 positives. Confirmation contains 6,965 and 346 positives. The split is 70/30 within source/outcome strata, seed 42. Raw measurements remain unchanged. No unplanned value trimming or clinical cutoffs were applied.

Sixteen variables met the planned 70% patient-coverage threshold in each discovery source: HR, O2Sat, Temp, SBP, MAP, Resp, BUN, Calcium, Creatinine, Glucose, Magnesium, Potassium, Hct, Hgb, WBC, Platelets. Patient medians use ICU hours 1–24. Imputation medians, means, standard deviations, and tertile boundaries use discovery patients only. All confirmation transformations reuse these frozen values. Age, gender, source, units, future duration, and labels remain supplementary descriptors.

See [the audit](data-audit.md) for delayed starts, missingness, and follow-up differences. The primary outcome is a positive label observed later in the available record. It does not estimate a common-horizon risk.

## PCA

The first two principal components explain 27.79% of discovery variance. Retaining 10 components explains 83.59%, meeting the planned 80% target. A two-dimensional scatter therefore shows a limited projection of the 16-dimensional input.

![PCA explained variance](../reports/figures/results_pca.png)

All weights and loadings are saved in [pca_loadings.csv](../reports/models/pca_loadings.csv). The covariance implementation was independently checked against an SVD.

## Clustering

The predeclared equal-rank combination of silhouette, median subsample ARI, and smallest-cluster fraction selected k=2. The ranking used no outcome information. k=3 has a slightly higher silhouette but ranks below k=2 on stability and cluster balance.

| k | Silhouette | Median stability ARI | Smallest cluster | Mean selection rank |
|---|---:|---:|---:|---:|
| 2 | 0.120 | 0.976 | 44.19% | 1.33 |
| 3 | 0.131 | 0.975 | 10.40% | 1.67 |
| 4 | 0.114 | 0.955 | 8.92% | 3.00 |
| 5 | 0.107 | 0.952 | 8.33% | 4.67 |
| 6 | 0.110 | 0.952 | 6.95% | 4.33 |

All 20 initializations converged for each candidate and every stability fit. Stability used 30 independent 80% patient subsamples per k, refitting preparation and PCA each time. Discovery silhouette used the same seeded 5,000 patients across candidates. Confirmation silhouette, computed on all 6,965 records, is 0.116.

The selected model's silhouette of 0.120 indicates substantial overlap even though its median subsample ARI is 0.976. Stability of a partition does not establish well-separated biological groups.

| Confirmation cluster | Records | Later positives | Observed proportion |95% bootstrap interval | Source A share |
|---|---:|---:|---:|---:|---:|
| 0 | 3,038 | 110 | 3.62% | 3.00%–4.31% | 37.10% |
| 1 | 3,927 | 236 | 6.01% | 5.22%–6.75% | 45.94% |

![Confirmation cluster label proportions](../reports/figures/results_clusters.png)

The largest discovery profile contrasts are Hgb, Hct, and MAP. In confirmation, cluster 0 medians exceed cluster 1 by 2.70,7.80, and 12.50 respectively in the dataset's recorded units. The differences have patient-bootstrap intervals in [profile_contrasts.csv](../reports/models/profile_contrasts.csv). They are descriptive, unadjusted contrasts selected on discovery data. Source composition and age also differ; source-specific results are retained rather than attributing these associations solely to physiology.

The original standardized feature-space sensitivity agrees closely with the primary confirmation assignments (ARI 0.986). The median/IQR scaling sensitivity gives ARI-0.011, with discovery cluster sizes[15184, 1067]. This substantial change limits any claim that the identified profiles are invariant to preprocessing. The primary specification remains unchanged.

## Association rules

Discovery required at least 82 patients jointly supporting an antecedent and the positive outcome, exactly max(20,ceil(0.005×discovery N)). The physiological search found 587 qualifying candidates. After the predefined redundant-pair filter, the 10 rules below were frozen by discovery lift and count. No confirmation-based reranking or filtering was used.

All antecedent bins are discovery tertiles of observed patient medians. Missing values generate no physiological value item. Lower/middle/upper are empirical ranges, not abnormal/normal categories. The confirmation baseline positive proportion is 4.97%.

| Discovery order | Antecedent | Confirmation joint/antecedent | Confidence | Lift |95% bootstrap lift interval |
|---|---|---:|---:|---:|---:|
| 1 | Potassium=lower AND WBC=upper | 51/625 | 8.16% | 1.643 | 1.259–2.027 |
| 2 | Calcium=lower AND Glucose=upper | 63/745 | 8.46% | 1.702 | 1.333–2.102 |
| 3 | Calcium=lower AND Magnesium=middle | 30/504 | 5.95% | 1.198 | 0.793–1.590 |
| 4 | O2Sat=upper AND Temp=upper | 43/640 | 6.72% | 1.352 | 0.997–1.715 |
| 5 | Resp=upper AND WBC=upper | 69/812 | 8.50% | 1.711 | 1.372–2.085 |
| 6 | BUN=upper AND WBC=upper | 64/716 | 8.94% | 1.799 | 1.415–2.196 |
| 7 | O2Sat=upper AND WBC=upper | 44/517 | 8.51% | 1.713 | 1.272–2.169 |
| 8 | Calcium=lower AND Temp=lower | 35/580 | 6.03% | 1.215 | 0.847–1.561 |
| 9 | Creatinine=upper AND WBC=upper | 60/659 | 9.10% | 1.833 | 1.425–2.267 |
| 10 | Calcium=lower AND Creatinine=upper | 54/678 | 7.96% | 1.603 | 1.233–1.998 |

![All frozen rule confirmation lifts](../reports/figures/results_rules.png)

Several intervals include 1; these findings remain inconclusive. Intervals are exploratory and not adjusted for the large discovery search. Support uses all eligible patients, confidence uses antecedent patients, and lift divides confidence by the corresponding population's observed positive proportion. Source and complete-case estimates use their own consistent denominators. See [source estimates](../reports/rules/source_estimates.csv) and [complete-case estimates](../reports/rules/complete_case_estimates.csv).

The separate observation-process search found 1,195 candidates. The rule EtCO2=observed AND SaO2=observed has confirmation lift 3.097, but every one of its 364 antecedent patients belongs to source B. This is evidence that measurement/source structure can produce strong associations; it is not a physiological threshold result.

## Temporal patterns

The event-aligned analysis screened 2,932 positive records. Of these,993 lacked the preceding 12-hour history and 303 had no eligible unused exact-time/source/split control. It retained 1,636 pairs:1,119 discovery and 517 confirmation. Controls have no positive label through the reference hour but may become positive later.

Each window ends before the first positive label or matched reference. Four consecutive 3-hour bins use observed medians for HR, Resp, MAP, Temp, and O2Sat. Boundaries come from primary discovery baseline data. Each length-two or length-three sequence counts at most once per patient per role. Primary analysis performs no filling.

The discovery minimum was 56 case patients, producing 1,688 qualifying patterns, including 1,427 fully observed patterns. The 10 displayed physiological sequences were frozen by discovery case-minus-control support, case count, and lexical order. Unknown-containing patterns were reported separately.

| Discovery-selected pattern | Confirmation cases | Confirmation controls | Difference in percentage points |
|---|---:|---:|---:|
| Resp=upper -> Resp=upper -> Resp=upper | 180/517 (34.82%) | 125/517 (24.18%) | 10.64 |
| Resp=upper -> Resp=upper | 240/517 (46.42%) | 198/517 (38.30%) | 8.12 |
| Resp=upper -> Resp=upper -> MAP=lower | 96/517 (18.57%) | 64/517 (12.38%) | 6.19 |
| Resp=upper -> O2Sat=lower -> Resp=upper | 134/517 (25.92%) | 101/517 (19.54%) | 6.38 |
| Resp=upper -> MAP=lower | 152/517 (29.40%) | 130/517 (25.15%) | 4.26 |
| Resp=upper -> Resp=upper -> O2Sat=lower | 135/517 (26.11%) | 104/517 (20.12%) | 6.00 |
| Resp=upper -> Resp=upper -> HR=upper | 117/517 (22.63%) | 71/517 (13.73%) | 8.90 |
| Resp=upper -> MAP=lower -> Resp=upper | 92/517 (17.79%) | 67/517 (12.96%) | 4.84 |
| Temp=upper -> Temp=upper | 228/517 (44.10%) | 169/517 (32.69%) | 11.41 |
| Temp=upper -> Resp=upper | 173/517 (33.46%) | 136/517 (26.31%) | 7.16 |

![Selected temporal patterns](../reports/figures/results_temporal.png)

The leading pattern has three consecutive bins with Resp above 19.5833, the frozen upper-tertile boundary. Confirmation support is 180/517 cases versus 125/517 controls, a 10.64-percentage-point difference. It can occur at either valid three-bin position in the 12-hour window; repeated occurrences do not add support. The difference is positive in both sources. The boundary is not a clinical diagnostic cutoff.

There are 209 discovery and 85 confirmation patients who contribute once in each role. Because of matching, overlap, and exploratory selection, temporal results report descriptive frequencies without inferential intervals or population prevalence estimates. Matching follows ascending reference hour and patient ID, with seed 42 for control draws; unmatched cases limit generalization.

Completed sensitivities use the same matching with at most two hours of causal forward filling, and the last six hours of history. Six-hour windows contain only two bins, so they cannot evaluate three-event patterns. [Primary-pattern sensitivity table](../reports/temporal/primary_pattern_sensitivity.csv).

## Completed planned secondary analyses

The three previously pending planned analyses are now computed. These extend the primary specification without replacing its results. Each uses the unchanged global patient split, discovery-only coverage selection (70% in each source), imputation, standardization and PCA. Each evaluates k=2–6 with 20 initializations and 30 independent 80% discovery subsamples per k, refitting preprocessing and PCA within each subsample. The same outcome-free mean-rank criterion selects k. Confirmation assignments use the frozen discovery model. These runs add 450 stability fits in total.

| Secondary analysis | Records | Retained features | PCs / retained variance | Selected k | Discovery silhouette | Median stability ARI | Full confirmation silhouette | ARI to primary (common confirmation N) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [IQR and slopes](../reports/secondary/profiles/extended/summary.json) | 23,216 | 26 | 16 / 80.02% | 3 | 0.086 | 0.980 | 0.083 | 0.554 (6,965) |
| [Include 665 without follow-up](../reports/secondary/profiles/expanded/summary.json) | 23,881 | 16 | 10 / 83.59% | 3 | 0.128 | 0.974 | 0.128 | 0.628 (6,965) |
| [Observed through hour 48](../reports/secondary/horizon48/models/summary.json) | 7,797 | 16 | 10 / 83.69% | 2 | 0.119 | 0.965 | 0.111 | 0.850 (2,331) |

ARI compares partitions only among records shared by the two analyses and is invariant to cluster-number permutations. Cluster numbers do not identify the same group across separate fits. High agreement and subsampling stability do not establish clinical phenotypes. Confirmation cluster/source ARIs are IQR and slopes: 0.008; Include 665 without follow-up: 0.005; Observed through hour 48: 0.005. A small source ARI does not rule out source-related confounding or measurement effects. All candidate metrics, source-specific descriptions, feature profiles, frozen contrasts and their exploratory intervals remain in each linked output directory.

### Extended first-day representation

The candidate representation contains the original 16 median variables plus IQR and ordinary-least-squares slope for HR, O2Sat, Temp, MAP and Resp, using only observed ICU hours 1–24. Both added statistics require at least three observations; slopes use the actual ICU-hour coordinates and require three distinct times. IQR is in the original variable's units; slope is in those units per ICU hour. Counts are retained. The per-source discovery coverage rule retained 26 features. Dropped candidate features: none.

IQR describes within-day spread; slope compresses the day into a linear trend and can miss nonlinearity or reflect when measurements were taken. This representation is not a forecasting model. The additional dimensions also change feature weighting and Euclidean distances, so changed assignments cannot be interpreted as proof of improved clinical quality. The primary medians and raw extremes remain unchanged.

### Baseline-complete records without follow-up

Adding 665 records ending exactly at hour 24 increases the unsupervised population to 23,881. Their first-day measurements can inform profiles, but their later outcome is unknown. All 665 remain explicitly missing in outcome tables. Positive fractions and their bootstrap intervals use known-outcome records only; the unknown records are never counted as negative. Comparison ARIs use only common patients and preserve the original discovery/confirmation assignment.

The table below keeps total cluster size distinct from the known-outcome denominator. Outcome fractions for the first two variants concern any later observed positive label; the last variant concerns hours 25–48. They are different estimands and should not be ranked as model performance.

| Variant | Cluster | Confirmation records | Unknown outcome | Positive / known outcome | Observed positive fraction | Source A share |
|---|---:|---:|---:|---:|---:|---:|
| IQR and slopes | 0 | 735 | 0 | 47/735 | 6.39% | 42.59% |
| IQR and slopes | 1 | 2,745 | 0 | 94/2,745 | 3.42% | 35.26% |
| IQR and slopes | 2 | 3,485 | 0 | 205/3,485 | 5.88% | 47.35% |
| Include 665 without follow-up | 0 | 738 | 14 | 50/724 | 6.91% | 42.41% |
| Include 665 without follow-up | 1 | 2,759 | 80 | 96/2,679 | 3.58% | 35.77% |
| Include 665 without follow-up | 2 | 3,661 | 99 | 200/3,562 | 5.61% | 46.49% |
| Observed through hour 48 | 0 | 1,011 | 0 | 14/1,011 | 1.38% | 38.48% |
| Observed through hour 48 | 1 | 1,320 | 0 | 28/1,320 | 2.12% | 47.95% |

### Restricted 48-hour population and endpoint

Eligibility requires observation from ICU hour 1 through at least hour 48 and no positive label through hour 24. First-day features remain identical to their primary values. There are 7,797 records: 5,466 discovery (100 horizon-positive) and 2,331 confirmation (42 horizon-positive). The outcome is a first positive label in hours 25–48. The 781 records first positive after hour 48 are negative within this horizon, not negative for their whole observed record.

The recording pattern materially selects this population: all 226 primary records first positive in hours 25–38 are excluded, as are 5 of 147 first positive in hours 39–48. All positive records have at most 10 positive rows. This audit observation does not establish why records end, or justify assumptions about survival or discharge. Both the population and endpoint change; this is not a definitive replication test or an estimate of 48-hour incidence among all admitted patients.

The fresh rule search uses max(20,ceil(0.005×5,466)) = 28 jointly positive discovery records, without lowering the threshold. It finds 39 physiological candidates; two pairs are removed by the unchanged redundancy rule, and the ten frozen rules are all single-variable antecedents. The separate observation-process branch finds 900 candidates and retains its own ten rules. Fresh tertiles use only this restricted discovery population. All ten physiological confirmation results are shown in frozen discovery order:

| Discovery order | Antecedent | Confirmation positive / antecedent | Lift | Exploratory 95% interval |
|---|---|---:|---:|---:|
| 1 | Resp=upper | 17/585 | 1.613 | 1.058–2.261 |
| 2 | Calcium=lower | 19/721 | 1.463 | 0.985–1.967 |
| 3 | Temp=upper | 20/734 | 1.512 | 1.071–1.982 |
| 4 | Glucose=middle | 15/729 | 1.142 | 0.700–1.581 |
| 5 | Platelets=lower | 12/753 | 0.884 | 0.474–1.320 |
| 6 | O2Sat=upper | 7/613 | 0.634 | 0.239–1.045 |
| 7 | HR=upper | 18/778 | 1.284 | 0.855–1.715 |
| 8 | Hgb=lower | 13/724 | 0.997 | 0.551–1.443 |
| 9 | Creatinine=lower | 10/792 | 0.701 | 0.342–1.089 |
| 10 | SBP=lower | 18/732 | 1.365 | 0.908–1.850 |

8 of the ten intervals include 1. Only 42 confirmation positives support all of these estimates; the 1,000-replicate patient bootstrap is conditional on frozen selection and boundaries, without multiplicity adjustment. Source and complete-case estimates are retained in [the fresh rule outputs](../reports/secondary/horizon48/rules/fresh/summary.json).

The original ten physiological rules are also evaluated without changing their selection or original cutpoints. The middle column below changes only population; the last changes population and endpoint. All columns use their own outcome prevalence in the lift denominator. The comparisons are descriptive and are not tests of a change in lift.

| Original order | Frozen antecedent | Original population / any later label | Restricted population / any later label | Restricted population / label 25–48 |
|---|---|---:|---:|---:|
| 1 | Potassium=lower AND WBC=upper | 1.643 [1.259, 2.027] | 1.406 [1.031, 1.764] | 1.827 [0.800, 3.008] |
| 2 | Calcium=lower AND Glucose=upper | 1.702 [1.333, 2.102] | 1.519 [1.180, 1.885] | 0.931 [0.210, 1.740] |
| 3 | Calcium=lower AND Magnesium=middle | 1.198 [0.793, 1.590] | 1.005 [0.633, 1.425] | 0.979 [0.000, 2.212] |
| 4 | O2Sat=upper AND Temp=upper | 1.352 [0.997, 1.715] | 1.081 [0.751, 1.461] | 0.468 [0.000, 1.223] |
| 5 | Resp=upper AND WBC=upper | 1.711 [1.372, 2.085] | 1.485 [1.151, 1.839] | 1.856 [0.838, 2.863] |
| 6 | BUN=upper AND WBC=upper | 1.799 [1.415, 2.196] | 1.510 [1.168, 1.869] | 2.077 [1.129, 3.267] |
| 7 | O2Sat=upper AND WBC=upper | 1.713 [1.272, 2.169] | 1.381 [1.001, 1.770] | 0.816 [0.000, 1.814] |
| 8 | Calcium=lower AND Temp=lower | 1.215 [0.847, 1.561] | 1.131 [0.751, 1.493] | 1.014 [0.000, 2.063] |
| 9 | Creatinine=upper AND WBC=upper | 1.833 [1.425, 2.267] | 1.503 [1.159, 1.891] | 2.287 [1.098, 3.481] |
| 10 | Calcium=lower AND Creatinine=upper | 1.603 [1.233, 1.998] | 1.413 [1.079, 1.783] | 2.040 [0.997, 3.210] |

For the original first rule, the restricted horizon yields 8/243 positives, lift 1.827 with interval 0.800–3.008; the interval includes 1. The original result remains unchanged. [Complete scenario/source/denominator estimates](../reports/secondary/horizon48/rules/frozen_primary_evaluations.csv).


## Limitations and conditional extensions

- Admission-aligned selection excludes 8,793 delayed-start records and early positive labels. Exclusion differs by source.
- Follow-up is unequal, and all positive records have at most 10 positive rows. The observed label groups do not estimate fixed-horizon incidence.
- The first positive challenge label is an early label reference, six hours before the challenge-defined onset when the transition is observable. It is not the onset itself. [Official definition](https://physionet.org/content/challenge-2019/1.0.0/).
- Source-specific measurement practices and missingness can drive associations. Raw extremes remain present in the prespecified median-based representation.
- Clustering changes markedly with scaling. High resampling ARI alone does not establish clinical subtypes.
- Rule intervals are exploratory, and temporal comparisons are descriptive. No causal, predictive-accuracy, external-hospital, or treatment-effect claims are supported.
- Completed planned secondary work: IQR/slope representation, inclusion of 665 baseline-complete records with unknown later outcomes, and the restricted 48-hour population/endpoint with both fresh and original frozen rules.
- Subsequent experiments evaluated 50%/80% coverage thresholds, measurement counts in clustering, delayed-start windows and cross-hospital rule selection. [Extension results](extensions.md).

## Reproduction and review

The [analysis guide](../ANALISE.md) gives the commands and data layout. The [original analysis plan](analysis-plan.md) records the cohort definitions, mining thresholds and evaluation criteria.
