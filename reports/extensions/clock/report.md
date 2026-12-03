# Recorded-time classification follow-up

This experiment was initiated after an exploratory benchmark on the previously inspected confirmation set found signal in elapsed recorded time and lactate observation history. It is a follow-up sensitivity analysis, not an untouched confirmatory test. The three discovery folds reduce direct reuse of confirmation observations but do not erase the data-informed choice of this hypothesis.

## Question and fixed design

Does adding elapsed recorded time materially change XGBoost performance, and how much of the pooled ranking is explained by clock-dependent eligibility and label prevalence? The target remains the first observed positive-label transition in the next one to six recorded hours. The time reference is a row count since the supplied record starts; delayed-start records mean this is not time since ICU admission.

The added predictor consists of eight one-hot bands: hour 1; 2–6; 7–12; 13–24; 25–48; 49–72; 73–120; 121+. These 216 model columns contain the original 208 transformed features plus 8 clock indicators. The original training-only imputation/scaling is reused for the fixed split. Clock indicators are always observed and do not receive extra missingness flags. The exact same 250,000 fitting hours, fixed hyperparameters, class weight and training/validation/confirmation patient roles are retained. Computation uses two threads. No post-validation refit occurs.

The simple comparator fits 16 clock-band × lactate-ever-recorded rates on those same training hours. Each cell receives a 100-hour prior at the pooled fitting prevalence: (positive count +100×prevalence)/(count+100). Finite capped lactate recency means at least one current/prior measurement anywhere earlier in the supplied record; it does not mean an elevated lactate level or a measurement necessarily within the last 24 hours. Its rates reproduce the earlier simple benchmark exactly.

Each model’s decision threshold is fixed by maximum validation F1, with higher score winning ties. All ranking comparisons use average precision (AP), not trapezoidal PR area. The original XGBoost uses its saved scores and unchanged original threshold.

## Reused confirmation: pooled and clock-stratified results

| Recorded hours | Eligible hours | Positive prevalence | Original XGBoost | Time × lactate observation table | XGBoost + recorded-time bands |
|---|---|---|---|---|---|
| all | 388,644 | 1.14% | 0.04161 | 0.04562 | 0.05241 |
| 1_24 | 249,054 | 0.70% | 0.01657 | 0.00949 | 0.01657 |
| 25_48 | 113,143 | 0.81% | 0.01799 | 0.01081 | 0.01665 |
| 49_plus | 26,447 | 6.64% | 0.08810 | 0.08282 | 0.08940 |

Each stratum evaluates the same existing patient-hour examples for all three models. AP changes with prevalence, so values across strata or sources are not directly comparable as model quality. The same validation threshold is retained in every confirmation subgroup; no subgroup threshold is tuned.

Within these broad time strata, the AP differences from the original XGBoost are much smaller and are not consistently positive. This pattern is consistent with much of the pooled gain arising from better ordering between groups with different label prevalence. It is not a causal decomposition of the gain or evidence of a general improvement in physiological discrimination.

| Recorded hours | Clock XGBoost minus original: paired AP difference [95% interval] |
|---|---|
| 1_24 | +0.00000 [-0.00224, +0.00176] |
| 25_48 | -0.00134 [-0.00549, +0.00331] |
| 49_plus | +0.00129 [-0.00582, +0.00961] |

| Source | Eligible hours | Positive prevalence | Original XGBoost | Time × lactate observation table | XGBoost + recorded-time bands |
|---|---|---|---|---|---|
| A | 199,486 | 1.37% | 0.04760 | 0.05017 | 0.05823 |
| B | 189,158 | 0.90% | 0.03294 | 0.03941 | 0.04464 |

Paired patient-bootstrap AP differences (200 resamples, 95% percentile intervals):

| Difference | Pooled confirmation estimate [interval] |
|---|---|
| clock_xgboost_minus_simple_time_lactate | +0.00679 [+0.00129, +0.01240] |
| clock_xgboost_minus_original_xgboost | +0.01080 [+0.00651, +0.01695] |
| simple_time_lactate_minus_original_xgboost | +0.00401 [-0.00226, +0.01057] |

Intervals condition on the already fitted models and observed records. They retain all scored hours from each sampled patient but omit uncertainty from retraining, prior feature/benchmark exploration and multiplicity. A positive interval is internal evidence under this fixed experiment; it does not establish transportability or clinical utility.

Operating results at validation-F1 thresholds are hourly classifications, not deduplicated alarms:

| Model | Threshold | Precision | Sensitivity | TP hours | FP hours |
|---|---|---|---|---|---|
| Original XGBoost | 0.730555 | 6.10% | 18.35% | 811 | 12,487 |
| Time × lactate observation table | 0.068475 | 7.66% | 33.57% | 1,484 | 17,881 |
| XGBoost + recorded-time bands | 0.767326 | 7.75% | 24.12% | 1,066 | 12,696 |

## Patient-held discovery comparison

Three source/event-stratified outer folds reuse the exact `extension_temporal.outer_folds` membership. Within each outer-training portion, a 20% patient subset calibrates thresholds. The clock XGBoost and simple table fit the same capped 250,000 rows from the remaining patients; imputation, scaling and table rates are refitted inside each fold. Every discovery patient is scored only by a fold that excluded that patient from fitting and calibration.

| Model | Pooled discovery OOF AP | ROC-AUC |
|---|---|---|
| XGBoost + recorded-time bands | 0.05081 | 0.78682 |
| Time × lactate observation table | 0.04275 | 0.74149 |

Clock XGBoost minus simple table, paired patient AP difference: +0.00806 [+0.00481, +0.01212].

OOF AP pools scores from independently fitted models; calibration and prevalence differences between folds can affect cross-fold ranking. Individual fold metrics, source/clock scopes, calibration thresholds and pooled fold-threshold confusion counts are retained in `oof_results.json`. This run does not refit a separate baseline XGBoost within these folds; its original fixed-split comparator is confined to the confirmation analysis above.

## Recording length and eligibility

| Recorded-hour stratum | Observed raw hours | Pre-positive hours | Eligible hours | Positive hours | Excluded incomplete future |
|---|---|---|---|---|---|
| 1_24 | 271,698 | 269,018 | 249,054 | 1,751 | 19,964 |
| 25_48 | 152,585 | 150,861 | 113,143 | 912 | 37,718 |
| 49_plus | 39,311 | 36,091 | 26,447 | 1,757 | 9,644 |

This confirmation accounting uses patients assigned an eligible confirmation role. It excludes 93 first-row-positive records that have no eligible scoring hour; the all-record accounting in the CSV also includes them. Negative targets require all next six hours to be observed. A positive target is resolved as soon as its label transition is observed, including 41 examples with shorter follow-up across all data (23 in confirmation). The audit also found that every positive record ends within 10 positive rows. Later recorded hours therefore come from a selected subset of records, and clock-dependent prevalence mixes patient state, length/observation selection and label construction. It cannot be interpreted as an intrinsic biological risk trajectory.

| Final recorded length (retrospective descriptor) | Patients | Eligible hours | Positive prevalence |
|---|---|---|---|
| 1_24 | 3,054 | 37,599 | 2.98% |
| 25_48 | 6,405 | 205,979 | 0.55% |
| 49_120 | 2,411 | 120,847 | 1.21% |
| 121_plus | 138 | 24,219 | 2.90% |

Final record length is used only for this retrospective accounting. It is never a model input. At a current supplied row, recorded time and lactate observation history are available without accessing later measurements. That fact alone does not validate their use at a new hospital: recording origin, truncation, exclusion and measurement policies may differ. Scoring is defined only while rows exist in the supplied record, with no extrapolated rows beyond its end and no prospective simulation of an unseen discharge time.

## Verification and reproduction

Independent verification passed 5 groups of checks: original split and preprocessing equality; all fixed and fold held predictions reproduced from saved models; training-only table counts and F1 thresholds; clock alignment to actual recorded/ICU times; 12 raw lactate histories; eligibility accounting; and paired bootstrap AP agreement with weighted sklearn calculations. All original input hashes matched. See [verification.json](verification.json).

```powershell
python scripts/extension_clock.py
python scripts/extension_clock_verify.py
python scripts/extension_clock_report.py
```

An explicit `--rerun` reproduces and replaces only this extension. Models, preprocessing, patient/row membership and score arrays are saved under `derived/extensions/clock/`. Machine-readable results and all 12 source/clock intersections are in [summary.json](summary.json), [fixed_results.json](fixed_results.json) and [oof_results.json](oof_results.json). No original analyses or presentations were changed.

Elapsed fit/evaluation time: 228.3 seconds. Scores from class-weighted XGBoost are not calibrated risk estimates. No clinical deployment recommendation follows from this exploratory comparison.
