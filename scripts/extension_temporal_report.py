"""Write a concise interpretation of the frozen temporal-extension outputs."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/extensions/temporal'
NAMES={'baseline':'Baseline','pattern':'+ Respiratory pattern','pattern_trends':'+ Pattern and short trends','baseline_full':'Baseline, full training sample'}


def difference(d):
    return f"{d['estimate']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]"


def build():
    r=json.loads((REPORT/'summary.json').read_text('utf-8'))
    oof,fixed=r['oof'],r['fixed']
    archived=json.loads((ROOT/'reports/classification/metrics.json').read_text('utf-8'))
    original_ap=next(m['metrics']['average_precision'] for m in archived['models'] if m['key']=='xgboost')
    refit_ap=fixed['models']['baseline']['confirmation']['metrics']['average_precision']
    d=oof['paired_uncertainty']['differences_vs_baseline']['pattern_trends']
    established=d['ci95'][0]>0
    opening=("The pattern-and-trend extension improved discovery AP within the conditional patient-bootstrap interval."
             if established else "The temporal additions did not establish an improvement in discovery AP.")
    lines=['# Temporal feature and training-size experiments','',opening,
           f"The primary out-of-fold AP difference for pattern plus trends versus baseline was {difference(d)}. The intervals resample whole patient records and are conditional on the fitted models.",'',
           '## Fixed design','',
           'The endpoint, eligible hours and master patient split are identical to the original classifier: a first observed 0→1 challenge-label transition in the next 1–6 hours. No current or future labels enter a feature.','',
           'The respiratory feature retains the earlier upper→upper→upper pattern shape. At each prediction hour t, it examines four consecutive three-hour observed-median bins in t−11…t and accepts either adjacent triple. Each fitting fold relearns the upper tertile from its own eligible Part1 first-day patient medians. A short record supplies an unavailable feature; an unmeasured bin cannot satisfy an upper-state match.','',
           'The extended representation adds six-hour observed slopes, IQRs and counts for respiratory rate, heart rate, MAP, temperature and O₂ saturation. Slopes and IQRs require at least three observed hours. Missingness indicators, median imputation and standardization follow the original training-only pipeline.','',
           'Three source/event-stratified patient folds cover discovery once. Each outer-training fold holds back another 20% of patients for threshold calibration. All three variants share a uniform cap of 250,000 fitting hours and identical XGBoost settings. Calibration and evaluation retain every eligible hour. The fixed-split comparisons reuse the original training, validation and confirmation roles; the learning curve changes the training sample to all 729,495 available hours. There is no post-calibration refit.','',
           '## Discovery evidence','',
           '| Variant | Pooled OOF AP | Paired ΔAP versus baseline, 95% interval |',
           '|---|---:|---|']
    for key,p in oof['pooled'].items():
        delta=oof['paired_uncertainty']['differences_vs_baseline'].get(key)
        lines.append(f"| {NAMES[key]} | {p['average_precision']:.5f} | {difference(delta) if delta else 'Reference'} |")
    lines+=['','Pooled OOF AP compares scores from separately fitted, class-weighted models; it does not establish that their probability scales are calibrated. Per-fold APs and cutpoints are retained in `oof_folds.json`.','',
            '| Variant | Transitions detected at calibration budget 20 | Achieved OOF FP hours per 1,000 negative hours | First flag within the target window |',
            '|---|---:|---:|---:|']
    for key,p in oof['pooled'].items():
        b=p['budgets']['20'];lines.append(f"| {NAMES[key]} | {b['transitions_detected']}/{b['transitions']} | {b['false_positive_hours_per_1000_negative_hours']:.2f} | {b['transitions_with_first_flag_in_window']} |")
    lines+=['','The false-positive-hour limit is chosen on the inner calibration patients. It is not guaranteed on the held-out fold. Transition detection counts any positive flag within the six-hour window, even if an earlier false flag occurred. No cooldown or persistence rule is applied here. All four prespecified budgets—5, 10, 20 and 50—are in the JSON outputs.','',
            '## Reused confirmation and learning curve','',
            '| Variant | Confirmation AP | Paired ΔAP versus capped baseline, 95% interval | Detected transitions at validation budget 20 | Achieved FP hours per 1,000 negative hours |',
            '|---|---:|---|---:|---:|']
    for key,m in fixed['models'].items():
        delta=fixed['paired_uncertainty']['differences_vs_baseline'].get(key);c=m['confirmation'];b=c['budgets']['20']
        lines.append(f"| {NAMES[key]} | {c['metrics']['average_precision']:.5f} | {difference(delta) if delta else 'Reference'} | {b['transitions_detected']}/{b['transitions']} | {b['false_positive_hours_per_1000_negative_hours']:.2f} |")
    learning=fixed['paired_uncertainty']['differences_vs_baseline']['baseline_full']
    validation=fixed['validation_paired_uncertainty']['differences_vs_baseline']['baseline_full']
    lines+=['',f"The matched two-thread baseline refit has confirmation AP {refit_ap:.8f}, versus {original_ap:.8f} for the archived four-thread model. The refit retains the same fitting rows, seed and model settings except the thread count; the cause of the small numerical difference was not isolated. Every paired temporal and learning-curve comparison uses this extension's matched refit. Analyses of archived original scores use the archived baseline instead.",'',
            f"For the full training sample, validation ΔAP was {difference(validation)}; reused-confirmation ΔAP was {difference(learning)}. The learning curve compares complete pipelines, including their refitted training medians, scales and class weights. It is not an OOF learning curve.",'',
            '## Pattern availability','',
            '| Confirmation outcome | Hours | Full 12-hour history | At least one completely measured triple | Pattern matches |',
            '|---|---:|---:|---:|---:|']
    for row in fixed['observability']:
        if row['source']=='all':
            lines.append(f"| {'Positive target' if row['outcome'] else 'Negative target'} | {row['hours']} | {row['full_12h_history']} | {row['at_least_one_complete_triple']} | {row['pattern_matches']} |")
    lines+=['','Source-specific availability and performance are retained in the JSON files. A nonmatch may reflect insufficient recorded measurements, so the pattern and trend-count features can encode observation practices as well as physiology.','',
            '## Interpretation limits and reproduction','',
            'These analyses are exploratory. The pattern shape was selected in the earlier whole-discovery study, and confirmation had already been examined. Fold-only cutpoints prevent direct preprocessing leakage but do not erase that prior selection. Any confirmation-only gain should therefore be qualified against the discovery comparison. Patient intervals retain all hours of a sampled record but omit model refitting, threshold reselection, multiple-comparison adjustment and transport to another hospital. Class-weighted scores are not calibrated clinical risks.','',
            'Eight focused tests cover time windows, future perturbations, unknown bins, strict tertile boundaries, fold separation, conservative score ties and stale-cache detection. Independent calculations from eight original PSV files check 32 hourly feature rows. The verifier reconstructs memberships, thresholds and metrics and reloads all 13 saved models. Original data, classifiers, decks and reports remain unchanged.','',
            '```powershell','python -m unittest discover -s tests -p test_extension_temporal.py -v','python scripts/extension_temporal.py','python scripts/extension_temporal_verify.py','python scripts/extension_temporal_report.py','```','',
            'Use `--rerun` on the experiment command to explicitly replace this extension’s completed results. Detailed results are in `summary.json`, `oof_results.json` and `fixed_results.json`; fold memberships, models, preprocessing and full-precision scores are in `derived/extensions/temporal/`.']
    (REPORT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':build()
