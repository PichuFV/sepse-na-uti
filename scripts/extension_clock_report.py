"""Create the English interpretation of the completed clock follow-up."""
from pathlib import Path
import csv
import json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/extensions/clock'
LABELS={'original_xgboost':'Original XGBoost','simple_time_lactate':'Time × lactate observation table','clock_xgboost':'XGBoost + recorded-time bands'}
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def pct(n):return f'{n*100:.2f}%'
def interval(r):return f'{r["estimate"]:+.5f} [{r["ci95"][0]:+.5f}, {r["ci95"][1]:+.5f}]'
def main():
    result=json.loads((OUT/'summary.json').read_text());verify=json.loads((OUT/'verification.json').read_text());assert verify['passed']
    def fixed(source='all',band='all'):
        return next(r for r in result['fixed']['confirmation'] if r['source']==source and r['clock_stratum']==band)
    def oof(source='all',band='all'):
        return next(r for r in result['oof']['pooled'] if r['source']==source and r['clock_stratum']==band)
    allfixed=fixed();alloof=oof();lines=['# Recorded-time classification follow-up','',
        'This experiment was initiated after an exploratory benchmark on the previously inspected confirmation set found signal in elapsed recorded time and lactate observation history. It is a follow-up sensitivity analysis, not an untouched confirmatory test. The three discovery folds reduce direct reuse of confirmation observations but do not erase the data-informed choice of this hypothesis.','',
        '## Question and fixed design','',
        'Does adding elapsed recorded time materially change XGBoost performance, and how much of the pooled ranking is explained by clock-dependent eligibility and label prevalence? The target remains the first observed positive-label transition in the next one to six recorded hours. The time reference is a row count since the supplied record starts; delayed-start records mean this is not time since ICU admission.','',
        'The added predictor consists of eight one-hot bands: hour1;2–6;7–12;13–24;25–48;49–72;73–120;121+. These216 model columns contain the original208 transformed features plus8 clock indicators. The original training-only imputation/scaling is reused for the fixed split. Clock indicators are always observed and do not receive extra missingness flags. The exact same250,000 fitting hours, fixed hyperparameters, class weight and training/validation/confirmation patient roles are retained. Computation uses two threads. No post-validation refit occurs.','',
        'The simple comparator fits16 clock-band × lactate-ever-recorded rates on those same training hours. Each cell receives a100-hour prior at the pooled fitting prevalence: (positive count +100×prevalence)/(count+100). Finite capped lactate recency means at least one current/prior measurement anywhere earlier in the supplied record; it does not mean an elevated lactate level or a measurement necessarily within the last24 hours. Its rates reproduce the earlier simple benchmark exactly.','',
        'Each model’s decision threshold is fixed by maximum validation F1, with higher score winning ties. All ranking comparisons use average precision (AP), not trapezoidal PR area. The original XGBoost uses its saved scores and unchanged original threshold.','',
        '## Reused confirmation: pooled and clock-stratified results','']
    rows=[]
    for band in ('all','1_24','25_48','49_plus'):
        r=fixed(band=band)
        rows.append([band,f'{r["hours"]:,}',pct(r['prevalence']),*[f'{r["models"][key]["metrics"]["average_precision"]:.5f}' for key in LABELS]])
    lines+=[table(['Recorded hours','Eligible hours','Positive prevalence',*LABELS.values()],rows),'',
        'Each stratum evaluates the same existing patient-hour examples for all three models. AP changes with prevalence, so values across strata or sources are not directly comparable as model quality. The same validation threshold is retained in every confirmation subgroup; no subgroup threshold is tuned.','',
        'Within these broad time strata, the AP differences from the original XGBoost are much smaller and are not consistently positive. This pattern is consistent with much of the pooled gain arising from better ordering between groups with different label prevalence. It is not a causal decomposition of the gain or evidence of a general improvement in physiological discrimination.','',
        table(['Recorded hours','Clock XGBoost minus original: paired AP difference [95% interval]'],[[band,interval(fixed(band=band)['paired_uncertainty']['paired_differences']['clock_xgboost_minus_original_xgboost'])] for band in ('1_24','25_48','49_plus')]),'']
    rows=[]
    for source in ('A','B'):
        r=fixed(source)
        rows.append([source,f'{r["hours"]:,}',pct(r['prevalence']),*[f'{r["models"][key]["metrics"]["average_precision"]:.5f}' for key in LABELS]])
    lines += [table(['Source','Eligible hours','Positive prevalence',*LABELS.values()],rows),'',
        'Paired patient-bootstrap AP differences (200 resamples,95% percentile intervals):','',
        table(['Difference','Pooled confirmation estimate [interval]'],[[name,interval(r)] for name,r in allfixed['paired_uncertainty']['paired_differences'].items()]),'',
        'Intervals condition on the already fitted models and observed records. They retain all scored hours from each sampled patient but omit uncertainty from retraining, prior feature/benchmark exploration and multiplicity. A positive interval is internal evidence under this fixed experiment; it does not establish transportability or clinical utility.','',
        'Operating results at validation-F1 thresholds are hourly classifications, not deduplicated alarms:','',
        table(['Model','Threshold','Precision','Sensitivity','TP hours','FP hours'],[[LABELS[k],f'{result["fixed"]["thresholds"][k]:.6f}',pct(allfixed['models'][k]['metrics']['precision']),pct(allfixed['models'][k]['metrics']['recall']),f'{allfixed["models"][k]["confusion"]["tp"]:,}',f'{allfixed["models"][k]["confusion"]["fp"]:,}'] for k in LABELS]),'',
        '## Patient-held discovery comparison','',
        'Three source/event-stratified outer folds reuse the exact `extension_temporal.outer_folds` membership. Within each outer-training portion, a20% patient subset calibrates thresholds. The clock XGBoost and simple table fit the same capped250,000 rows from the remaining patients; imputation, scaling and table rates are refitted inside each fold. Every discovery patient is scored only by a fold that excluded that patient from fitting and calibration.','',
        table(['Model','Pooled discovery OOF AP','ROC-AUC'],[[LABELS[k],f'{alloof["models"][k]["average_precision"]:.5f}',f'{alloof["models"][k]["roc_auc"]:.5f}'] for k in ('clock_xgboost','simple_time_lactate')]),'',
        'Clock XGBoost minus simple table, paired patient AP difference: '+interval(alloof['paired_uncertainty']['paired_differences']['clock_xgboost_minus_simple_time_lactate'])+'.','',
        'OOF AP pools scores from independently fitted models; calibration and prevalence differences between folds can affect cross-fold ranking. Individual fold metrics, source/clock scopes, calibration thresholds and pooled fold-threshold confusion counts are retained in `oof_results.json`. This run does not refit a separate baseline XGBoost within these folds; its original fixed-split comparator is confined to the confirmation analysis above.','',
        '## Recording length and eligibility','']
    with (OUT/'clock_eligibility_accounting.csv').open(newline='',encoding='utf-8') as f:accounts=list(csv.DictReader(f))
    accounts=[r for r in accounts if r['split']=='confirmation' and r['source']=='all']
    lines += [table(['Recorded-hour stratum','Observed raw hours','Pre-positive hours','Eligible hours','Positive hours','Excluded incomplete future'],
        [[r['recorded_clock'],f'{int(r["raw_observed_hours"]):,}',f'{int(r["pre_positive_at_risk_hours"]):,}',f'{int(r["eligible_hours"]):,}',f'{int(r["positive_hours"]):,}',f'{int(r["at_risk_hours_excluded_for_incomplete_future"]):,}'] for r in accounts]),'',
        'This confirmation accounting uses patients assigned an eligible confirmation role. It excludes93 first-row-positive records that have no eligible scoring hour; the all-record accounting in the CSV also includes them. Negative targets require all next six hours to be observed. A positive target is resolved as soon as its label transition is observed, including41 examples with shorter follow-up across all data (23 in confirmation). The audit also found that every positive record ends within10 positive rows. Later recorded hours therefore come from a selected subset of records, and clock-dependent prevalence mixes patient state, length/observation selection and label construction. It cannot be interpreted as an intrinsic biological risk trajectory.','']
    with (OUT/'final_record_length_descriptors.csv').open(newline='',encoding='utf-8') as f:length=list(csv.DictReader(f))
    length=[r for r in length if r['split']=='confirmation' and r['source']=='all']
    lines += [table(['Final recorded length (retrospective descriptor)','Patients','Eligible hours','Positive prevalence'],
        [[r['final_record_length'],f'{int(r["patients"]):,}',f'{int(r["eligible_hours"]):,}',pct(float(r['prevalence']))] for r in length]),'',
        'Final record length is used only for this retrospective accounting. It is never a model input. At a current supplied row, recorded time and lactate observation history are available without accessing later measurements. That fact alone does not validate their use at a new hospital: recording origin, truncation, exclusion and measurement policies may differ. Scoring is defined only while rows exist in the supplied record, with no extrapolated rows beyond its end and no prospective simulation of an unseen discharge time.','',
        '## Verification and reproduction','',
        f'Independent verification passed{len(verify["checks"])} groups of checks: original split and preprocessing equality; all fixed and fold held predictions reproduced from saved models; training-only table counts and F1 thresholds; clock alignment to actual recorded/ICU times;12 raw lactate histories; eligibility accounting; and paired bootstrap AP agreement with weighted sklearn calculations. All original input hashes matched. See [verification.json](verification.json).','',
        '```powershell','python scripts/extension_clock.py','python scripts/extension_clock_verify.py','python scripts/extension_clock_report.py','```','',
        'An explicit `--rerun` reproduces and replaces only this extension. Models, preprocessing, patient/row membership and score arrays are saved under `derived/extensions/clock/`. Machine-readable results and all12 source/clock intersections are in [summary.json](summary.json), [fixed_results.json](fixed_results.json) and [oof_results.json](oof_results.json). No original analyses or presentations were changed.','',
        f'Elapsed fit/evaluation time: {result["elapsed_seconds"]:.1f} seconds. Scores from class-weighted XGBoost are not calibrated risk estimates. No clinical deployment recommendation follows from this exploratory comparison.','']
    text='\n'.join(lines)
    for a,b in [('hour1','hour 1'),('These216','These 216'),('original208','original 208'),('plus8','plus 8'),('same250','same 250'),('fits16','fits 16'),('a100','a 100'),('last24','last 24'),('resamples,95','resamples, 95'),('a20','a 20'),('capped250','capped 250'),('including41','including 41'),('within10','within 10'),('excludes93','excludes 93'),('passed'+str(len(verify['checks'])),'passed '+str(len(verify['checks']))),(';12','; 12'),('all12','all 12')]:text=text.replace(a,b)
    text=text.replace('hour 1;2–6;7–12;13–24;25–48;49–72;73–120; 121+','hour 1; 2–6; 7–12; 13–24; 25–48; 49–72; 73–120; 121+')
    (OUT/'report.md').write_text(text,encoding='utf-8',newline='\n');print(OUT/'report.md')
if __name__=='__main__':main()
