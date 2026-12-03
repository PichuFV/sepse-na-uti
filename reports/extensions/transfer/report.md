# Source transport and feature-family ablations

Six fixed XGBoost fits compare training on A or B, with three feature sets. Each uses the same 100,000 sampled source-training hours and the original 300-round, depth-4 configuration. No target-source data enter preprocessing, fitting or threshold selection.

Values use 68 current/carried physiological measurements. Observation uses 34 recencies and 102 missingness indicators. Combined uses their union (204). Age and Gender are omitted throughout. Median imputation may still encode measurement availability in the value-focused condition.

Source internal validation selects maximal hourly sensitivity with at most 20 false-positive hours per 1,000 negative hours. The resulting threshold is frozen for both confirmation sources. Target-source burden can exceed this source-validation budget.

| Train | Confirm | Features | AP | AUROC | Precision | Hour sensitivity | FP/1,000 negative hours | Events captured |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | A | values | 0.0303 | 0.6657 | 0.0541 | 0.0804 | 19.47 | 75/490 |
| A | B | values | 0.0158 | 0.5754 | 0.0394 | 0.0259 | 5.72 | 15/297 |
| A | A | observation | 0.0402 | 0.7216 | 0.0755 | 0.1138 | 19.30 | 80/490 |
| A | B | observation | 0.0168 | 0.6060 | 0.0452 | 0.0336 | 6.42 | 16/297 |
| A | A | combined | 0.0457 | 0.7353 | 0.0884 | 0.1113 | 15.88 | 81/490 |
| A | B | combined | 0.0194 | 0.6175 | 0.0371 | 0.0236 | 5.54 | 14/297 |
| B | A | values | 0.0191 | 0.5943 | 0.0234 | 0.0147 | 8.47 | 17/490 |
| B | B | values | 0.0208 | 0.6347 | 0.0363 | 0.0849 | 20.37 | 48/297 |
| B | A | observation | 0.0171 | 0.5509 | 0.0667 | 0.0004 | 0.07 | 1/490 |
| B | B | observation | 0.0306 | 0.6843 | 0.0635 | 0.1108 | 14.79 | 50/297 |
| B | A | combined | 0.0246 | 0.6411 | 0.0642 | 0.0026 | 0.52 | 4/490 |
| B | B | combined | 0.0283 | 0.7006 | 0.0564 | 0.0825 | 12.49 | 38/297 |

Each comparison on a given confirmation source uses exactly the same patients, target hours and prevalence. Source A confirmation has 199,486 hours and 2,723 positives; B has 189,158 hours and 1,697 positives. Compare transferred and source-native fits on the same target source, rather than attributing an A/B AP difference solely to transport.

These exploratory follow-ups report point estimates conditional on the fitted models and thresholds. They reuse the public confirmation records examined in the original comparison. All variants and both directions are reported. Hourly predictions remain correlated within records; longer records contribute more hours. The endpoint remains the first observable challenge-label transition in the next six recorded hours.

Reproduction: `python scripts/extension_transfer.py`. Completed fits are reused only when their protocol signature matches. Scores, sampled row indices, preprocessing and models are under `derived/extensions/transfer/`. Exact metrics and provenance are in `summary.json`, `metrics.csv` and `protocol.json`.
