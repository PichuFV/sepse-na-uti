# Alert burden, repeat notifications and calibration

The original models used a separate validation F1 threshold for each classifier. At those thresholds, XGBoost caught 201 transitions and the random forest caught 119. With a shared validation ceiling of 20 false-positive hours per 1,000 negative scored hours, their confirmation counts were **127 and 124**. XGBoost alone caught 36, and the forest alone caught 33. The paired difference in event capture was +0.38 percentage points, with a 95% event-record bootstrap interval of −1.78 to +2.41 points (4,000 draws).

| Validation ceiling per 1,000 negative hours | Decision tree | Random forest | XGBoost |
|---|---:|---:|---:|
| 5 | 0 | 44 | 36 |
| 10 | 0 | 75 | 82 |
| 20 | 56 | 124 | 127 |
| 40 | 99 | 208 | 206 |

The table counts transitions with a flag in the six-hour target window among 787 confirmation events. The threshold admits the largest attainable set of validation scores under each ceiling, keeping tied scores together. At the two smallest ceilings, the shallow tree's highest-score group was too large to admit. At 20, the realized rates in confirmation were 12.92, 17.49 and 15.48 false-positive hours per 1,000 for tree, forest and XGBoost, respectively.

## What changes when repeat alerts are suppressed?

At **the same XGBoost cutoff**, spacing emitted notifications by six hours reduced false notifications from 5,946 to 1,637 (−72.5%). It retained 120 of the 127 event detections. In both configurations the first notification fell inside the target window for 24 events. Requiring two consecutive high scores **and** spacing notifications by six hours produced 1,158 false notifications, 101 event detections and 18 first notifications in the window.

In a second experiment each model could choose its cutoff, persistence and spacing on validation. The objective maximized event detection within a ceiling of 20 false **notifications** per 1,000 negative hours. XGBoost selected a lower cutoff and six-hour spacing. On confirmation this captured **280/787** events with **6,603 false notifications** (17.19 per 1,000). Only **53/787** had their first notification inside the target window. The forest captured 266 with 6,464 false notifications, the tree 219 with 6,785. Spacing allows a lower cutoff within the notification budget. A previous notification can also suppress a later in-window alert. These replays use the project's eligible scored hours only.

## Interpreting the scores

The class-balanced XGBoost output averaged **31.31%** on confirmation, where **1.14%** of hours were positive. Logistic recalibration fitted on validation brought the mean to **1.02%**. The Brier score fell from **0.13108 to 0.01108**, compared with **0.01124** for a constant based on validation prevalence. Log loss was 0.42563, 0.05749 and 0.06225, respectively. Positive-slope recalibration preserves score ordering. Per-source and binned results show the remaining calibration error.

These policy comparisons reuse validation for selection and the previously examined confirmation set for reporting. The bootstrap conditions on fixed thresholds and the 787 records with events. Alerts are defined by the future challenge-label transition and can precede the specified six-hour window.

Run `python scripts/extension_alerts.py` using the original saved scores. Exact thresholds, alert counts, source-level calibration and reliability bins are in [hourly budgets](hourly_budgets.csv), [same-cutoff replays](fixed_threshold_policies.csv), [selected policies](selected_policies.csv), [calibration](calibration.csv) and [reliability](reliability.csv).
