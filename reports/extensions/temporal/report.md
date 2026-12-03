# Temporal feature and training-size experiments

The temporal additions did not establish an improvement in discovery AP.
The primary out-of-fold AP difference for pattern plus trends versus baseline was +0.00004 [-0.00117, +0.00116]. The intervals resample whole patient records and are conditional on the fitted models.

## Fixed design

The endpoint, eligible hours and master patient split are identical to the original classifier: a first observed 0→1 challenge-label transition in the next 1–6 hours. No current or future labels enter a feature.

The respiratory feature retains the earlier upper→upper→upper pattern shape. At each prediction hour t, it examines four consecutive three-hour observed-median bins in t−11…t and accepts either adjacent triple. Each fitting fold relearns the upper tertile from its own eligible Part1 first-day patient medians. A short record supplies an unavailable feature; an unmeasured bin cannot satisfy an upper-state match.

The extended representation adds six-hour observed slopes, IQRs and counts for respiratory rate, heart rate, MAP, temperature and O₂ saturation. Slopes and IQRs require at least three observed hours. Missingness indicators, median imputation and standardization follow the original training-only pipeline.

Three source/event-stratified patient folds cover discovery once. Each outer-training fold holds back another 20% of patients for threshold calibration. All three variants share a uniform cap of 250,000 fitting hours and identical XGBoost settings. Calibration and evaluation retain every eligible hour. The fixed-split comparisons reuse the original training, validation and confirmation roles; the learning curve changes the training sample to all 729,495 available hours. There is no post-calibration refit.

## Discovery evidence

| Variant | Pooled OOF AP | Paired ΔAP versus baseline, 95% interval |
|---|---:|---|
| Baseline | 0.03722 | Reference |
| + Respiratory pattern | 0.03643 | -0.00080 [-0.00186, +0.00016] |
| + Pattern and short trends | 0.03726 | +0.00004 [-0.00117, +0.00116] |

Pooled OOF AP compares scores from separately fitted, class-weighted models; it does not establish that their probability scales are calibrated. Per-fold APs and cutpoints are retained in `oof_folds.json`.

| Variant | Transitions detected at calibration budget 20 | Achieved OOF FP hours per 1,000 negative hours | First flag within the target window |
|---|---:|---:|---:|
| Baseline | 318/1719 | 19.58 | 39 |
| + Respiratory pattern | 315/1719 | 19.76 | 42 |
| + Pattern and short trends | 331/1719 | 20.06 | 54 |

The false-positive-hour limit is chosen on the inner calibration patients. It is not guaranteed on the held-out fold. Transition detection counts any positive flag within the six-hour window, even if an earlier false flag occurred. No cooldown or persistence rule is applied here. All four prespecified budgets—5, 10, 20 and 50—are in the JSON outputs.

## Reused confirmation and learning curve

| Variant | Confirmation AP | Paired ΔAP versus capped baseline, 95% interval | Detected transitions at validation budget 20 | Achieved FP hours per 1,000 negative hours |
|---|---:|---|---:|---:|
| Baseline | 0.04154 | Reference | 133/787 | 15.23 |
| + Respiratory pattern | 0.04044 | -0.00111 [-0.00296, +0.00057] | 133/787 | 15.48 |
| + Pattern and short trends | 0.04191 | +0.00037 [-0.00174, +0.00231] | 141/787 | 16.97 |
| Baseline, full training sample | 0.04332 | +0.00177 [-0.00092, +0.00535] | 127/787 | 15.23 |

The matched two-thread baseline refit has confirmation AP 0.04154494, versus 0.04161030 for the archived four-thread model. The refit retains the same fitting rows, seed and model settings except the thread count; the cause of the small numerical difference was not isolated. Every paired temporal and learning-curve comparison uses this extension's matched refit. Analyses of archived original scores use the archived baseline instead.

For the full training sample, validation ΔAP was +0.00407 [+0.00028, +0.01215]; reused-confirmation ΔAP was +0.00177 [-0.00092, +0.00535]. The learning curve compares complete pipelines, including their refitted training medians, scales and class weights. It is not an OOF learning curve.

## Pattern availability

| Confirmation outcome | Hours | Full 12-hour history | At least one completely measured triple | Pattern matches |
|---|---:|---:|---:|---:|
| Negative target | 384224 | 256840 | 240524 | 44342 |
| Positive target | 4420 | 3405 | 3116 | 999 |

Source-specific availability and performance are retained in the JSON files. A nonmatch may reflect insufficient recorded measurements, so the pattern and trend-count features can encode observation practices as well as physiology.

## Interpretation limits and reproduction

These analyses are exploratory. The pattern shape was selected in the earlier whole-discovery study, and confirmation had already been examined. Fold-only cutpoints prevent direct preprocessing leakage but do not erase that prior selection. Any confirmation-only gain should therefore be qualified against the discovery comparison. Patient intervals retain all hours of a sampled record but omit model refitting, threshold reselection, multiple-comparison adjustment and transport to another hospital. Class-weighted scores are not calibrated clinical risks.

Eight focused tests cover time windows, future perturbations, unknown bins, strict tertile boundaries, fold separation, conservative score ties and stale-cache detection. Independent calculations from eight original PSV files check 32 hourly feature rows. The verifier reconstructs memberships, thresholds and metrics and reloads all 13 saved models. Original data, classifiers, decks and reports remain unchanged.

```powershell
python -m unittest discover -s tests -p test_extension_temporal.py -v
python scripts/extension_temporal.py
python scripts/extension_temporal_verify.py
python scripts/extension_temporal_report.py
```

Use `--rerun` on the experiment command to explicitly replace this extension’s completed results. Detailed results are in `summary.json`, `oof_results.json` and `fixed_results.json`; fold memberships, models, preprocessing and full-precision scores are in `derived/extensions/temporal/`.
