# Sepsis descriptive mining analysis plan

The project will investigate patient profiles, feature associations, and temporal patterns in the PhysioNet Challenge 2019 public training sets. The four methods in the original proposal remain in scope: PCA, clustering, association rules, and temporal pattern mining. Each method answers a different descriptive question, so they will be evaluated with method-specific evidence rather than ranked by a single score.

The [data audit](data-audit.md) reports measurements from the local files. The definitions and thresholds below are proposed analysis choices.

## Research questions

| Method | Question | Main evidence |
|---|---|---|
| PCA | Which combinations of first-day measurements explain variation between eligible patient records? | Explained variance, loadings, and a patient projection |
| Clustering | Which physiological profiles recur, and how do their later observed label frequencies differ? | Cluster profiles, sizes, stability, and label proportions |
| Association rules | Which combinations of first-day measurement ranges occur with a positive label later in the available record? | Patient counts, support, confidence, lift, and confirmation estimates |
| Temporal patterns | Which ordered changes recur before a first positive label, compared with controls at similar ICU times? | Patient-level sequence support and matched comparisons |

Associations do not establish causation. The study does not evaluate a clinical deployment system or reproduce the original challenge leaderboard.

## Temporal reference and units

Preserve `source_set`, `patient_id`, and `ICULOS` on every hourly record. Use one row per patient record for PCA, clustering, and association rules. Use ordered hourly data for temporal mining. Never split one patient's hours between discovery and confirmation subsets.

Let `L` denote the first observed ICU hour with `SepsisLabel = 1`. The challenge label begins six hours before its defined sepsis onset. Use `L` as the named reference throughout the project rather than calling it clinical onset. A positive first row does not reveal when the label transition originally occurred. [Dataset documentation](https://physionet.org/content/challenge-2019/1.0.0/)

`NaN` means no recorded measurement in that hour. It does not mean a normal measurement. Source A and B must remain identifiable because measurement availability and patient mix can differ. The original challenge paper describes hourly aggregation and deliberately retained missing and erroneous values. [Reyna et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC6964870/)

## Primary cohort

Use **ICU hours 1–24 as the baseline**, with at least one later recorded hour. This produces a proposed shared table of **23,216 patient records**, including **1,154 with a later positive label**. The baseline-only pool contains 23,881 records; 665 end at hour 24 and have no later observation.

1. Require a structurally valid record with consecutive hours starting at ICU hour 1.
2. Require recorded rows through hour 24. This concerns recorded time coverage, not complete clinical measurements.
3. Exclude records with a positive label at or before hour 24.
4. Construct features from hours 1–24 only.
5. Exclude records ending at hour 24 from the shared table because they have no later observation.
6. Define the descriptive outcome as **a positive label observed later in the available record**.

The comparison group is **no later positive label observed**. It must not be described as having no future sepsis risk. Administrative identifiers, labels, event times, total recorded stay length, and measurements after hour 24 cannot enter the feature matrix or rule antecedents.

This design provides comparable baseline windows, but follow-up duration varies. Report remaining recorded hours by source and observed label group. The outcome is an observed-record association, not fixed-horizon incidence or predictive accuracy. Conclusions exclude early label-positive cases, short records, and records starting after ICU hour 1. Delayed starts are valid recordings, but cannot supply a full admission-aligned first day. Their exclusion affects source A more strongly than B.

Show exclusions in the same order as the audit: invalid timing or labels, delayed start, insufficient recorded hours, early positive label, and no later observation. Report retention and outcome counts separately for A and B. The shared table contains 9,769 records from A and 13,447 from B.

## Sensitivity cohort and confirmation split

As a secondary population-and-endpoint sensitivity, restrict to records observed through hour 48 with no positive label through hour 24. Use first-day features and define positivity during hours 25–48. A first positive after hour 48 is negative within this horizon. This leaves 7,797 records and only 142 horizon-positive cases, limiting subgroup and rule comparisons.

All 2,932 label-positive records in the full local dataset contain at most 10 positive rows. Requiring observation through hour 48 therefore excludes records whose first positive label appears in hours 25–38. The audit establishes this recording pattern, not its cause. The restricted analysis changes both the population and endpoint, so it is not a definitive replication test of the primary result.

For the unsupervised profiles, also compare inclusion of the 665 baseline-complete records lacking later observation. If delayed-start selection dominates source differences, an optional analysis may use the first 24 **recorded** hours instead. Name that window explicitly and report its starting ICU hour; it is not the first ICU day.

For the primary cohort, create a reproducible 70% discovery and 30% confirmation split, stratified by source and later observed label status, with seed 42. Save the membership manifest. Identify duplicate records before assigning subsets. Use discovery patients to select features, fit imputation and scaling, establish discretization boundaries, and choose model settings. Freeze these choices before checking confirmation patterns. The current audit informs feasibility; it is not a confirmation analysis.

Confirmation within the public A/B datasets supports internal reproducibility. It does not constitute validation at an unseen hospital. Report A and B separately throughout. A discovery-on-A, confirmation-on-B sensitivity is useful if time permits and feature coverage supports it.

## Preparation and feature construction

### Recorded values and quality review

Preserve raw files. Create a documented cleaning layer that records every conversion, exclusion, and affected count. Review extreme values against variable definitions and distributions before choosing plausibility bounds. Do not silently treat zeros as missing or assume all extreme values are errors. Check ambiguous laboratory units against the original documentation before making clinical threshold claims.

Keep patient summaries in their clinical units for interpretation. Compare distributions and missingness across A/B and outcome groups. Check within-patient consistency of static fields and the meaning of recorded category codes.

### Primary physiological features

Start with one **observed-value median per physiological variable** in hours 1–24. This prevents several highly correlated summaries of the same variable from dominating distances. Select candidate physiological variables measured at least once in at least 70% of discovery patients **in each source**. Report the retained list and repeat at 50% and 80% coverage thresholds if the conclusions depend on that choice. The threshold concerns patients with any measurement, not the fraction of hourly cells filled.

Use age and recorded gender as supplementary descriptors in the primary analysis. Keep source set, ICU unit indicators, admission timing, and outcome out of the main physiological clustering matrix. Their distributions will help explain cluster composition. Audit the dataset's top-coded ages before describing the oldest age group.

Impute absent patient medians using the pooled discovery median for that feature. Apply the same values to confirmation patients. Standardize using discovery mean and standard deviation. Drop features with no usable variation. Compare with robust scaling as an outlier sensitivity.

For an extended representation, add IQR and a trend slope for selected well-observed vital signs. Require at least three observed time points for a slope, use the original time coordinates, and retain measurement counts. Evaluate this representation separately from the primary medians.

### Missingness and observation frequency

Do not mix missingness indicators into the primary physiological matrix. Analyze the measurement masks and counts separately, and describe their distribution across the physiological clusters. A secondary run with missingness features can reveal how much structure depends on observation practices.

Patient-level medians use observed values and need no hourly filling. Temporal analyses should first use observed measurements with an explicit unknown state. A sensitivity may carry vital signs forward for at most two hours, within the same patient and analysis window. Never fill from a later measurement, interpolate using future observations, or carry values across patients. Show how many values the sensitivity fills.

## PCA and clustering

Fit PCA on the discovery feature matrix. Report the cumulative variance curve and leading loadings. A two-dimensional view is a projection; its overlap or separation is not a complete assessment of the data.

For clustering, retain enough principal components to explain 80% of discovery variance, without whitening. Compare with clustering in the standardized original feature space. Fit K-means for `k = 2, 3, 4, 5, 6`, using seed 42 and 20 initializations per fit. Choose among candidates using silhouette, cluster sizes, and stability. Do not select `k` by how strongly it separates the outcome.

Assess stability with 30 patient subsamples containing 80% of the discovery patients, sampling without replacement. Refit the preprocessing, PCA, and clustering sequence for each subsample. Compare assignments on common patients using adjusted Rand index. Inspect unstable or very small clusters before choosing the final model. Compute silhouette on a fixed sample of at most 5,000 discovery patients if needed for runtime, and disclose that sampling.

Apply the frozen preprocessing and cluster model to confirmation patients. Report cluster sizes, original-unit feature medians, missingness, source composition, age distribution, and outcome proportions. Use patient bootstrap intervals for outcome proportions and major profile contrasts. Check whether a cluster mainly reflects one source, sparse measurements, or extreme values. These checks affect interpretation even when silhouette is high.

## Association rules

Use one transaction per primary-cohort patient. Discretize retained baseline medians into discovery-derived tertiles and apply the same cut points to confirmation patients. Call the bins lower, middle, and upper observed ranges; they are not clinical normality categories. Omit an unmeasured feature's value item rather than creating a value from its imputation. Analyze missingness rules separately.

Use Apriori with a maximum of two antecedent items from distinct variables and the later-observed-positive outcome as the consequent. Start with minimum joint support of `max(20 patients, ceil(0.005 × discovery N))`. These are proposed search limits, not significance criteria. If they yield no rules, report that result before treating any relaxed thresholds as additional exploration.

For every retained rule `X ⇒ Y`, report:

- Antecedent count `n(X)` and joint count `n(X ∩ Y)`.
- Support `n(X ∩ Y) / N`.
- Confidence `n(X ∩ Y) / n(X)`.
- Lift `confidence / [n(Y) / N]`.

Keep natural outcome prevalence. Oversampling would change confidence and lift. Filter redundant rules, then report a small set selected in discovery with the same thresholds evaluated in confirmation. Include patient bootstrap intervals and source-specific estimates. A high discovery lift with only a few patients is insufficient evidence of a stable association.

Missing measurements affect who can satisfy an antecedent. For the leading rules, repeat the calculation among patients with all antecedent variables measured and compare A/B. Show inconclusive or inconsistent confirmation results. Avoid describing a large rule search as confirmatory hypothesis testing.

## Temporal pattern mining

Use a separate event-aligned cohort because its question differs from the fixed first-day analysis. Split patients before constructing or selecting sequences.

For a case with first positive label hour `L`, require 12 recorded hours before `L` and take hours `L−12` through `L−1`. Exclude observations at `L` and later. A complete recorded interval may still contain missing measurements. Records positive on the first observed row cannot enter this analysis. Delayed-start records remain eligible when the required history is available. The audit identifies 1,939 potential cases before matching and measurement-coverage checks.

Select one control per case from the same source at the same ICU reference hour. A control must have the preceding 12-hour interval, an observed reference hour, and no positive label through that reference hour. A control may become positive later. Sample reproducibly without reusing controls anywhere within a subset. Report unmatched cases and calculate both groups' support on the matched sample. Each patient contributes at most one window per role; a patient can be an earlier control and a later case, so record this overlap.

Aggregate the 12-hour interval into four consecutive three-hour bins. Use observed medians for HR, respiratory rate, MAP, temperature, and O2Sat when available. Discretize each variable using boundaries learned from discovery baseline data. Record unknown states explicitly. Patterns containing only unknown states belong in the observation-process analysis.

Start with frequent ordered sequences of length two or three across **consecutive bins**, using one event per selected bin. Limit support to one occurrence per distinct patient for each pattern; repeated occurrences must not inflate it. A transparent constrained sequence counter is sufficient for this scope. PrefixSpan can be an extension if the course specifically requires it, with its gap rule stated explicitly.

Select patterns in discovery with at least `max(20 distinct matched case patients, ceil(0.05 × discovery matched case N))` supporting cases. Report case support, control support, and their difference in confirmation. Matching changes the case/control ratio, so these samples cannot supply population prevalence or population rule confidence. Matching and overlap across roles create dependence: use a bootstrap over original patients that reconstructs matching, or limit the initial report to descriptive frequencies without confidence claims. Compare observed-only and limited forward-filled results, and 6-hour versus 12-hour histories.

## Implementation sequence and outputs

| Step | Output | Completion criterion |
|---|---|---|
| 1. Full data audit | Patient inventory, variable summaries, source comparisons | All files accounted for and structural anomalies resolved or explicitly excluded |
| 2. Cohort construction | Cohort flow and immutable patient split manifest | No overlap across subsets; outcome boundaries checked with examples |
| 3. Feature preparation | Patient feature tables and preprocessing metadata | Only baseline hours used; discovery parameters reused unchanged |
| 4. PCA and clustering | Variance plot, loadings, profiles, stability summaries | Outcome excluded from fitting and model selection |
| 5. Association mining | Discovery rules and confirmation table | Counts and denominators reconcile; no resampled prevalence |
| 6. Temporal mining | Sequence tables, coverage summaries, control selection log | Pre-reference windows and patient-level support verified |
| 7. Interpretation | Consolidated findings with sensitivity comparisons | Claims distinguish observed patterns, explanations, and limitations |
| 8. HTML presentation | Portuguese slides with source notes and reproducible figures | Slides render locally, navigate by keyboard, and show measured results only |

Keep preprocessing and experiments in scripts or modules; use notebooks for inspection and interpretation if helpful. Save seeds, parameters, package versions, and the audit's source-manifest hash alongside outputs. Do not modify the original proposal as part of this stage.

## Planned presentation evidence

The eventual Portuguese deck should follow the evidence: research question, local dataset and cohort flow, missingness and source differences, temporal definition, feature preparation, PCA, cluster profiles, rules, temporal patterns, and limitations. Use a few readable findings per slide and place fuller method detail in notes or an appendix.

Charts should distinguish patient records from hourly rows and show units, cohort definitions, and denominators. No cluster, rule, or temporal-pattern result should appear until it has been computed. Presentation duration, slide limit, team names, and the course rubric can be incorporated before slide production.

## References

1. Reyna et al. PhysioNet Challenge 2019 dataset, version 1.0.0. [Documentation and data citation](https://physionet.org/content/challenge-2019/1.0.0/). DOI: 10.13026/v64v-d857.
2. Reyna et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 2020, 48(2), 210–217. [Open-access article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6964870/). DOI: 10.1097/CCM.0000000000004145.
