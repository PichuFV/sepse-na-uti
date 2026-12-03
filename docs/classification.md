# Early identification of sepsis labels in ICU records

The classification study compares a decision tree, a Random Forest and XGBoost on hourly records from the two public PhysioNet 2019 training sources. The question is whether a model can distinguish an hour followed by the first positive sepsis label within the next six recorded hours from an hour followed by six label-negative hours.

[Open the Portuguese presentation](https://pichufv.github.io/sepse-na-uti/#7)

## Findings on held-out records

**XGBoost flagged 201 of 787 transitions in advance (25.5%).** Random Forest flagged 119 (15.1%) and the decision tree flagged 99 (12.6%). The extra detections came with more false-positive hours. XGBoost generated 12,487 false-positive hourly flags, compared with 6,436 for Random Forest. Random Forest had the highest hourly precision at 6.64%. Each model used its own threshold chosen on the same internal validation set.

| Classifier | Threshold | Precision | Sensitivity | Specificity | F1 | AUROC | AP | PR-AUC, trapezoidal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision tree | 0.82070 | 5.14% | 11.31% | 97.60% | 0.0707 | 0.6753 | 0.0268 | 0.0595 |
| Random Forest | 0.57795 | 6.64% | 10.36% | 98.32% | 0.0810 | 0.7413 | 0.0375 | 0.0373 |
| XGBoost | 0.73055 | 6.10% | 18.35% | 96.75% | 0.0915 | 0.7411 | 0.0416 | 0.0414 |

These metrics count prediction hours. The confirmation set contains 4,420 positive hours out of 388,644 (1.14%). XGBoost had the highest AP and F1, while the ensembles had nearly identical AUROC. The tree emitted only 22 distinct scores. Its highest score tied 5,254 hours, including 291 positives. Linear interpolation from the conventional PR starting point to this first attainable operating point helps explain why its trapezoidal PR area is much larger than its AP. AP evaluates the observed steps in recall.

The difference in AP between XGBoost and Random Forest was 0.0041, with a paired 95% percentile interval of 0.0005 to 0.0083. Individual AP intervals were 0.0240–0.0295 for the tree, 0.0338–0.0425 for Random Forest and 0.0366–0.0477 for XGBoost. These are exploratory intervals from 400 bootstrap resamples of whole confirmation records, keeping each fitted model fixed. They capture variation across sampled records and omit training and model-selection uncertainty.

### Hourly flags and patient records

| Classifier | True-positive hours | False-positive hours | False-negative hours | True-negative hours | Transitions flagged in window, of 787 | Records ever flagged among 11,221 without a transition |
|---|---:|---:|---:|---:|---:|---:|
| Decision tree | 500 | 9,227 | 3,920 | 374,997 | 99 | 418 |
| Random Forest | 458 | 6,436 | 3,962 | 377,788 | 119 | 415 |
| XGBoost | 811 | 12,487 | 3,609 | 371,737 | 201 | 863 |

A patient can generate several flagged hours. For example, XGBoost flagged at least one hour inside the target window for 201 transitions, but only 39 of those records received their **first** flag inside that window. The other 162 also had an earlier flag, outside the six-hour target. The corresponding first-flag counts were 14 for the tree and 18 for Random Forest. Counting hourly flags, distinct patients reached, or only a patient's first flag answers three different questions about the same predictions.

### What the models used

The decision tree's first split asks whether **any lactate measurement had been recorded by that hour**. Of the 250,000 fitting hours, 74,255 went down the measured branch and 175,745 down the never-measured branch. The split uses the missingness indicator for lactate recency. It illustrates how the observation process enters the classifier even before the numerical lactate result is considered.

| Classifier | Three leading measurement families | How importance was measured |
|---|---|---|
| Decision tree | Lactate 40.4%, phosphate 10.7%, arterial CO₂ pressure 9.4% | Share of training Gini impurity reduction |
| Random Forest | Inspired oxygen fraction 5.6%, phosphate 5.3%, lactate 4.6% | Normalized impurity reduction averaged across trees |
| XGBoost | Lactate 8.7%, inspired oxygen fraction 5.8%, phosphate 5.6% | Share of total training split gain |

Each family's total combines values, recency and missingness indicators. Correlated inputs can share importance, and the algorithms use different importance definitions. The proportions describe how each fitted model split its training examples. [Feature-level and grouped importance](../reports/classification/importance.json)

### Differences between sources and scope

Source A contributed 199,486 confirmation hours, with 2,723 positives (1.37%). Source B contributed 189,158, with 1,697 positives (0.90%). XGBoost's AP was 0.0476 in A and 0.0329 in B. At its fixed pooled threshold, hourly sensitivity was 21.7% in A and 13.0% in B. Random Forest's sensitivity also varied, from 14.2% in A to 4.2% in B. Prevalence affects precision, and both patient mix and local testing practices can affect the available signals.

Both public sources contributed records to training and confirmation. Performance at another hospital or in prospective use remains unmeasured. These estimates apply to hours with a verifiable outcome and give longer records greater weight in hourly summaries. The six-hour endpoint, class weights, fitting cap and F1 threshold rule all affect the practical interpretation. A clinical alarm policy would also need to specify how to handle repeated flags.

## Prediction time and outcome

At the end of an observed ICU hour *t*, the model can use measurements recorded up to and including *t*. An example is positive if the first observed transition from 0 to 1 occurs in hours *t* + 1 through *t* + 6, inclusive. It is negative if all six subsequent hours are observed and remain negative. A record contributes no further examples once the label turns positive. A record starting positive has no observable transition and cannot enter this analysis. A record starting later in the ICU stay can contribute examples using the history actually available.

For example, a transition at ICU hour 30 makes hours 24 through 29 positive prediction hours when those hours are observed. Hour 23 is a negative example because its six-hour window ends at hour 29. An ICU record ending label-negative at hour 30 contributes its last verifiable negative at hour 24. This rule omits unresolved outcomes near the end of recording.

The proposal leaves the forecast horizon open. We chose six hours **before the first positive dataset label**. PhysioNet assigns that label starting six hours before its defined onset. For an observed hourly transition, the positive prediction hours therefore precede the dataset-defined onset by 7–12 hours. All evaluation below uses the observable label transition as its reference. [PhysioNet data dictionary and label definition](https://physionet.org/content/challenge-2019/1.0.0/)

## Evaluation design

The existing patient-record manifest assigns each record to discovery or confirmation. Discovery is further split by patient into fitting and threshold-selection sets. The three models see the same eligible examples in each evaluation set. The operating point for each model maximizes F1 on internal validation. Confirmation uses the selected thresholds with the fitted models. Prediction rows within a record share history and often share an upcoming event.

The project reports precision, sensitivity, specificity and F1 at those operating points. AUROC measures ranking over positive and negative hours. Average precision (AP) summarizes precision across increases in recall. The report also gives the trapezoidal area under the precision–recall curve to make its integration convention explicit. The positive-hour fraction provides the reference level for interpreting AP. For the event-level reading, a transition is detected when at least one eligible hour in its six-hour window crosses the threshold. False-positive hourly flags and the number of records ever flagged describe different aspects of alert burden.

The 104 candidate inputs comprise three representations of each of 34 vital signs and laboratory tests, plus age and recorded gender. Each variable contributes its current value, its latest value up to 24 hours old, and the time since it was last measured, capped at 24 hours. A missing current result stays missing in the current-value column. Before a variable's first measurement, its history and recency are also missing. Source, record length, future measurements and the label serve only for cohort construction or evaluation. Measurement recency lets the models learn patterns in clinical ordering and monitoring, which may differ between sources.

## Cohort

Of 40,336 records, 426 start positive. The other 39,910 contribute 1,299,870 scored hours, including 14,079 positive hours across 2,506 observed transitions. Only 41 positive hours have fewer than six subsequent hours recorded. Their outcomes are known because the label turned positive during the observed part of the window. This cohort includes early transitions and short stays, giving a different population from the first project's analysis of ICU hours 1–24.

| Original assignment | Eligible records | Scored hours | Positive hours | Observed transitions |
|---|---:|---:|---:|---:|
| Discovery | 27,902 | 911,226 | 9,659 | 1,719 |
| Confirmation | 12,008 | 388,644 | 4,420 | 787 |

## Model fitting

The internal validation split holds out approximately 20% of the discovery patients within each source and event-status group. To bound fitting time on the available CPU, all models use the same uniform sample of 250,000 training hours drawn without replacement. This gives longer stays more opportunities to enter the sample. Validation and confirmation retain all eligible hours at their observed prevalence.

| Role | Patient records represented | Hours | Positive hours |
|---|---:|---:|---:|
| Internal training pool | 22,323 | 729,495 | 7,735 |
| Sample drawn from that pool for actual fitting | 22,137 | 250,000 | 2,706 |
| Internal validation for thresholds | 5,579 | 181,731 | 1,924 |
| Final confirmation | 12,008 | 388,644 | 4,420 |

The sample supplies the median for each input, an indicator of whether each input was missing, and the means and scales for standardization. The fitted transformation produces 208 model inputs. Each model gives positive training examples additional weight to account for class imbalance. Scores therefore require separate calibration before interpretation as individual probabilities.

| Classifier | Prespecified configuration |
|---|---|
| Decision tree | Gini splits, maximum depth 5, minimum 100 samples per leaf, balanced class weights. |
| Random Forest | 160 trees, depth up to 12, minimum 30 samples per leaf, square-root feature selection, bootstrap sampling of 80% of training rows per tree, balanced class weights. |
| XGBoost | 300 boosting rounds, depth up to 4, learning rate 0.05, row and column sampling fractions of 0.8, minimum child weight 20, L2 regularization of 5. Positive weight equals the negative-to-positive fitting-row ratio. |

These settings were fixed before confirmation. For each model, the threshold search considers every distinct internal-validation score. If several thresholds give the same best F1, it selects the highest. The fitted model and the chosen threshold are then applied together to confirmation records. The confirmatory figures describe these particular fits and operating points.

## Reproduction

See the [analysis guide](../ANALISE.md) for the raw data layout, dependencies and commands for the classification stage.

The [data audit](../reports/classification/data_summary.json) records the cohort policy, feature order, counts and input hashes. The [fitting protocol](../reports/classification/model_protocol.json) records versions, seeds, hyperparameters and split sizes. The [metrics file](../reports/classification/metrics.json) and [independent verification](../reports/classification/verification.json) contain unrounded results. During local reproduction, patient roles, sampled row indices, fitted preprocessing, trained models and scores are written under `derived/classification/` and `reports/classification/`.
