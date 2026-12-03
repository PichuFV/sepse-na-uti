# Descriptive profile extensions: time origin and measurement behavior

These are exploratory extensions of the original PCA/K-means analysis of the PhysioNet Challenge 2019 public A/B records. They preserve the raw observations, primary results, original presentation and the global discovery/confirmation patient split. They describe patient-record profiles; they do not estimate clinical utility, causality or external-hospital performance.

## Main findings

Using the first 24 **recorded** hours retains all 23,216 primary patients and adds 6,328 delayed-start records, for 29,544 patients with later observation. The additions contain 409 later observed positive labels. Most additions are from A: 5,450 versus 878 from B.

The alternative-window model selects k=2. On the same 6,965 primary confirmation patients, its agreement with the original model is ARI=0.945; agreement with the same-settings values reference is 0.945. The windows of these shared patients are identical. Therefore, their assignment changes reflect changed discovery population, preprocessing and model fitting—not a different within-patient window.

On the unchanged primary cohort, measurement counts alone select k=2 and agree with the same-settings values partition at ARI=-0.005. The equal-block combined partition agrees at ARI=0.014. Source association is reported below; neither agreement nor silhouette proves clinical validity.

## Cohort and time-reference definition

The alternative cohort requires valid consecutive recorded ICU times, at least 24 recorded rows, no positive label in those first 24 rows, and at least one later observed row. Baseline row positions are 1–24; actual ICU time runs from S through S+23, where S is the first recorded ICU hour. The outcome is a positive label observed later in the available record. A record without a later observed positive is not evidence of no future sepsis. Records ending exactly after the baseline remain excluded here, so no unknown follow-up outcome is relabeled negative. The earlier +665 no-follow-up sensitivity remains separate.

| Source | Primary N / later positive | Added N / later positive | Recorded-window N / later positive |
|---|---|---|---|
| A | 9,769 / 594 | 5,450 / 355 | 15,219 / 949 |
| B | 13,447 / 560 | 878 / 54 | 14,325 / 614 |
| all | 23,216 / 1,154 | 6,328 / 409 | 29,544 / 1,563 |

Among additions, the starting ICU hour has median 3.0, IQR 2.0–4.0, and range 2–304. These are later observation windows, not admission-aligned first days. Source A accounts for 42.1% of primary patients and 51.5% after expansion.

| Cohort / observed outcome | N | Remaining hours: median [IQR] |
|---|---|---|
| primary / observed_positive | 1,154 | 55.0 [27.0, 97.0] |
| primary / no_positive_observed | 22,062 | 19.0 [13.0, 25.0] |
| added / observed_positive | 409 | 50.0 [26.0, 98.0] |
| added / no_positive_observed | 5,919 | 17.0 [12.0, 23.0] |
| recorded / observed_positive | 1,563 | 53.0 [27.0, 97.5] |
| recorded / no_positive_observed | 27,981 | 18.0 [13.0, 25.0] |

The mutually exclusive exclusion counts by source are in [recorded_cohort_flow.csv](recorded_cohort_flow.csv); the complete patient inventory, both eligibility flags, exclusion reasons and preserved split are in cohort_membership.csv *(record-level artifact; not included in the public aggregate bundle)*. Detailed source/split/outcome follow-up summaries are in [cohort_counts_followup.csv](cohort_counts_followup.csv).

## Prespecified extension protocol

All models reuse the master split. Discovery determines coverage selection, median imputation, mean/SD scaling (population SD), PCA and k. No label or confirmation metric enters selection. Values use observed baseline medians with no filling of the hourly series, clipping or new clinical thresholds. The 70% rule requires any observed patient median in at least 70% of discovery patients **in each source**. The 50% and 80% variants repeat this selection at their named thresholds.

The behavior representation uses each of the 34 variables’ number of finite recorded measurements divided by 24. Zero means no recorded measurement; it is a valid observed count, not a physiological zero. Nonconstant count features enter after discovery standardization. Patient-level any-measurement coverage is reported separately: adding it as another clustering feature would partly duplicate the deterministic zero/nonzero information in the count. No source indicator, ICU starting time, total record length or outcome enters the clustering matrix.

For the combined representation, values pass the source coverage rule and count features remain available for all patients. Each feature is standardized, then each block is divided by the square root of its retained feature count. The value block and count block each have total discovery variance 1 before PCA, preventing the larger count block from dominating merely because it contains more columns. This is an explicit sensitivity choice, not an estimated optimal weighting.

PCA retains at least 80% discovery variance without whitening. Every variant considers k=2–6, with seed 42 and 10 k-means++ starts per fit. Ten 80% discovery subsamples refit coverage, imputation, scaling, block weights, PCA and all candidates. Selection minimizes the equal mean rank of discovery silhouette, median subsample ARI and smallest-cluster fraction; lower k breaks ties. Discovery silhouette uses the same seeded sample of up to 5,000 patients; confirmation silhouette uses all confirmation patients and cannot affect selection.

**Computational difference from the original:** the original used 20 starts and 30 subsamples. These extensions use 10/10 to share resources. The repeated primary values variant uses exactly the extension settings and isolates this procedural change. Across six variants there are 30 full-data candidate fits and 300 subsample fits, each with 10 starts. BLAS environment limits are set to one thread before NumPy imports.

## Model comparisons

| Representation | Features | PCs ≥80% | k | Discovery silhouette | Confirmation silhouette | ARI vs original* |
|---|---|---|---|---|---|---|
| Original primary | 16 | 10 | 2 | 0.120 | 0.116 | 1.000 |
| Values, primary / same reduced search | 16 | 10 | 2 | 0.120 | 0.116 | 1.000 |
| Values, first 24 recorded hours | 16 | 10 | 2 | 0.122 | 0.122 | 0.945 |
| Measurement counts only, primary | 34 | 10 | 2 | 0.383 | 0.369 | -0.005 |
| Values + counts, equal block weight | 50 | 17 | 2 | 0.214 | 0.199 | 0.014 |
| Values, 50% source coverage | 18 | 10 | 2 | 0.132 | 0.129 | 0.650 |
| Values, 80% source coverage | 16 | 10 | 2 | 0.120 | 0.116 | 1.000 |

*ARI uses the same 6,965 shared primary confirmation IDs. Silhouettes use each variant’s own representation and, for recorded-window expansion, a different population; they are not scores on a common clinical objective. The three principal comparisons are not winner selection.

| Comparison with same-settings values | Pooled ARI | A-only ARI | B-only ARI |
|---|---|---|---|
| Values, first 24 recorded hours | 0.945 | 0.955 | 0.938 |
| Measurement counts only, primary | -0.005 | -0.008 | 0.001 |
| Values + counts, equal block weight | 0.014 | 0.009 | 0.020 |
| Values, 50% source coverage | 0.650 | 0.678 | 0.629 |
| Values, 80% source coverage | 1.000 | 1.000 | 1.000 |

## Measurement behavior and source enrichment

| Representation | ARI(cluster, source) | A proportion within confirmation clusters | Mean variables measured at least once |
|---|---|---|---|
| Values, primary / same reduced search | 0.004 | C0: 37.1%, C1: 45.9% | C0: 20.6, C1: 21.9 |
| Measurement counts only, primary | 0.088 | C0: 71.5%, C1: 35.7% | C0: 26.3, C1: 20.3 |
| Values + counts, equal block weight | 0.069 | C0: 63.3%, C1: 36.0% | C0: 25.9, C1: 20.0 |
| Values, first 24 recorded hours | 0.014 | C0: 56.6%, C1: 44.8% | C0: 22.5, C1: 21.1 |

A high within-cluster A fraction must be compared with its cohort’s overall A fraction. Each variant’s `cluster_descriptions.csv` also reports this enrichment ratio, observed positive count/fraction and remaining follow-up. Its `measurement_profiles.csv` reports all 34 variables’ any-measurement fraction, mean observed hours and observed median by cluster and split. Source dependence can reflect measurement practice, population differences and clinical state jointly; these data do not identify their causes. Values-only profiles are also affected by observation availability through median imputation.

## Coverage sensitivity

- 50 percent: 18 features. Added relative to 70%: DBP, Phosphate. Removed: none.

- 80 percent: 16 features. Added relative to 70%: none. Removed: none.

Coverage thresholds and combined-block weighting are researcher choices. The results quantify partition sensitivity, not proof that one cutoff is correct. Stability under patient subsampling is conditional on representation and does not establish robustness to changing that representation.

## Verification, reproduction and limits

Independent verification passed 12 checks. It rederived eligibility from all audit records, checked all split memberships, reproduced primary shared features exactly, reread 12 source/cohort-stratified raw windows, independently reconstructed every transformed row, covariance eigenvalues, frozen assignment and selection ranking, recomputed shared-ID ARIs, and reproduced exact primary reference centers with a same-seed refit. Input SHA-256 hashes matched at completion. See [verification.json](verification.json).

Run from the project root, using the existing NumPy/SciPy environment:

```powershell
python scripts/extension_profiles.py --variant all
python scripts/extension_profiles_verify.py
python scripts/extension_profiles_report.py
```

The runner checkpoints every candidate/subsample fit under a signature covering data arrays, code, numerical routines, configuration and NumPy version. Outputs live only in `reports/extensions/profiles/` and `derived/extensions/profiles/`. No original data, split, report or presentation is overwritten. Machine-readable [summary.json](summary.json) and [pairwise_agreement.csv](pairwise_agreement.csv) retain the detailed results.

Remaining limits: variable and selectively observed follow-up; no fixed-horizon incidence; retrospective label construction; dependence of measurement availability on care and patient condition; rare or extreme observations affecting standardized distances; reduced stability replication; and internal A/B confirmation rather than a held-out hospital. All proportions here are descriptive point estimates. No multiplicity-adjusted inference or clinical superiority claim is made. Leave-source-out rule/pattern replication was considered but is outside this profile extension; no cross-source transportability claim is substituted for it.

> Public bundle note: Links to record-level artifacts above were replaced with explicit omission notices. Aggregate results and their interpretation are unchanged.
