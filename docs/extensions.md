# What the extensions change in the two sepsis studies

**Recording time produced the clearest improvement in hourly classification.** Adding the current recorded-hour band to XGBoost raised average precision (AP) from 0.04161 to 0.05241 on the same 388,644 confirmation hours. The two models performed similarly within each recording stage, a pattern consistent with better ranking across stages. **Three consecutive three-hour respiratory-rate medians above the discovery cutpoint were more common before cases**, including when we changed controls. Adding that pattern and recent vital-sign trends gave little incremental ranking information.

The two studies answer different questions. The descriptive study examines first-day profiles, subsequent observed labels and patterns before a matched reference hour. The classifier ranks eligible patient-hours by whether the first observed 0→1 label transition occurs in the following six hours. PhysioNet has already placed the positive label six hours before its defined clinical onset. [Original descriptive results](results.md) · [Original classifier results](classification.md) · [PhysioNet label definition](https://physionet.org/content/challenge-2019/1.0.0/)

## What improved the classifier?

| Inputs | Confirmation AP |
|---|---:|
| Constant, equivalent to confirmation prevalence for AP | 0.01137 |
| Whether a lactate measurement has appeared | 0.01666 |
| Recorded hour alone, eight bands | 0.04010 |
| Original XGBoost | 0.04161 |
| Recorded hour and lactate measurement status, 16 lookup cells | 0.04562 |
| Original XGBoost plus recorded hour | **0.05241** |

The clock-augmented model gained 0.01080 AP over the original (paired patient bootstrap 95% interval +0.00651 to +0.01695). In three discovery folds it also exceeded the time–lactate table, 0.05081 versus 0.04275. Positive-hour prevalence in confirmation was 0.70% in hours 1–24, 0.81% in hours 25–48 and 6.64% from recorded hour 49 onward. Within these three bands, the two XGBoost models had very similar AP. When each positive hour was compared only with negative hours **at the same hospital and exact recorded hour**, concordance was 0.614 for original XGBoost, 0.615 with the clock, and 0.561 for the two-input lookup table. All 4,420 positive hours had comparators. Recording time is available when scoring, and the mix of patients still observed changes as a recording progresses. [Clock experiment](../reports/extensions/clock/report.md) · [Lookup tables](../reports/extensions/simple_baselines/report.md) · [Same-time comparison](../reports/extensions/conditional_ranking/report.md)

The respiratory-pattern and trend experiment held out patients in three discovery folds. Across 911,226 out-of-fold hours, AP was 0.03722 for the original inputs, 0.03643 with the respiratory pattern and 0.03726 with the pattern plus six-hour slopes, variability and observation counts for five vital signs. The paired difference for the full feature addition was +0.00004 (95% interval −0.00117 to +0.00116). At the validation budget of 20 false-positive hours per 1,000 negative scored hours, the three variants captured 318, 315 and 331 of 1,719 transitions, respectively. The feature cutpoints, preprocessing and thresholds were fitted inside each training fold. [Temporal models and learning curve](../reports/extensions/temporal/report.md)

We also removed the original training-hour cap. Using all 729,495 internal-training hours gave AP **0.04332**, compared with **0.04154** for the matched 250,000-hour refit. Its paired difference of +0.00177 had a 95% interval from −0.00092 to +0.00535. This comparison uses two-thread refits on both sides. The original archived model used as the reference in the clock experiment scored 0.04161. [Fixed-split comparisons](../reports/extensions/temporal/fixed_results.json)

## Which descriptive findings held up?

| Question | Result |
|---|---|
| Does the respiratory pattern depend on choosing one set of controls? | In the original 517 pairs, support was 34.8% before cases and 24.2% before controls. The difference was +10.6 percentage points (95% interval +5.5 to +15.6). Across 30 fresh control assignments the gap ranged from +3.7 to +11.9 points and stayed positive in each hospital. The 506 cases present in every assignment retained a gap of +4.5 to +11.9 points. [Matching report](../reports/extensions/matching/report.md) |
| Do delayed-start records change the patient profiles? | Anchoring the first 24 hours to the start of recording added 6,328 patients, including 409 with a later positive label. On 6,965 shared confirmation patients, cluster agreement remained high (adjusted Rand index, ARI, 0.945). [Cohort and clustering report](../reports/extensions/profiles/report.md) |
| What makes the clusters change? | Switching from physiological medians to measurement counts produced almost unrelated assignments (ARI −0.005). Giving values and counts equal total weight yielded ARI 0.014. Loosening the discovery coverage threshold from 70% to 50% also changed assignments (ARI 0.650). [Representation comparisons](../reports/extensions/profiles/report.md) |
| Do rules discovered at one hospital recur at the other? | Nine of ten source-selected physiological rules had lift above 1 in each transfer direction. Four A→B and six B→A had unadjusted 95% intervals entirely above 1. All ten A measurement rules occurred in B, while six of B's ten measurement rules had no qualifying A patient. [Rule-transfer report](../reports/extensions/rule_transport/report.md) |

## What determines whether alerts transfer?

With 100,000 training hours per source and fixed XGBoost settings, using measurement timing and missingness alone gave higher within-hospital AP than using physiological values alone in both A and B. The combined model lost ranking performance across hospitals. On A, AP was 0.0457 when trained locally and 0.0246 when trained at B. On B the corresponding figures were 0.0283 and 0.0194. A cutoff chosen at B caught 4/490 transitions at A. Re-estimating just the cutoff on separate A validation records raised detection to 70/490 and false-positive hours from 0.52 to 19.17 per 1,000 negative hours. The A→B count rose from 14/297 to 36/297. [Feature-family and transfer report](../reports/extensions/transfer/report.md) · [Destination-cutoff comparison](../reports/extensions/adaptation/report.md)

At a shared validation budget of 20 false-positive hours per 1,000 negative scored hours, original XGBoost and random forest caught **127 and 124 of 787 transitions**. The paired capture difference was +0.38 percentage points (95% interval −1.78 to +2.41). At the same XGBoost threshold, six-hour spacing retained 120/127 detections and reduced false notifications from 5,946 to 1,637. Allowing a lower cutoff under a validation budget of 20 false *notifications* per 1,000 negative scored hours yielded 280/787 detections with 6,603 false notifications. For 53 of those 280, the first alert fell inside the target window. Detection counts any in-window alert even if an earlier one fired. The replay covers eligible scored hours only. Separate validation-fitted probability recalibration brought the mean XGBoost score from 31.31% to 1.02%, against 1.14% observed. [Alert policies, calibration and denominators](../reports/extensions/alerts/report.md)

## Interpretation and reproduction

These extensions reuse the two public hospitals and previously examined confirmation records. The discovery-fold checks supply a separate view of consistency. Patient-level intervals retain dependence across hours and condition on the fitted models. Cross-source rule intervals are exploratory after a large discovery search. The observation period, testing patterns, variable follow-up and shifted endpoint all affect how the numerical results can generalize.

Each linked technical report lists its script and machine-readable outputs. Starting from the completed original pipelines, run the profile, matching, rule, supervised temporal, transfer, clock, lookup and alert experiments described above. The adaptation replay uses the completed transfer models, and the same-time comparison uses the lookup and clock outputs. Run `python scripts/verify_extension_replays.py` for independent reconstruction of alert counts, lookup AP, cutoff adaptation, rule evaluations, same-time concordance and archived respiratory windows. [Replay verification](../reports/extensions/replay_verification.json)
