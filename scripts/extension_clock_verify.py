"""Verify saved clock-extension fits, causal features, scopes and uncertainty."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='2'
import csv
import json
from pathlib import Path
import numpy as np
import classification_models as cm
from classification_data import load_dataset
from extension_temporal import outer_folds,inner_roles
from verify_classification import RankedScores

ROOT=Path(__file__).resolve().parents[1];D=ROOT/'derived/extensions/clock';R=ROOT/'reports/extensions/clock'
BOUNDS=[1,6,12,24,48,72,120]
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def bins(hour):
    out=np.full(len(hour),7,int)
    for i in range(6,-1,-1):out[hour<=BOUNDS[i]]=i
    return out
def raw_design(data,rows,pre):
    raw=np.asarray(data['X'][rows],np.float32);missing=np.isnan(raw)
    x=np.empty((len(rows),216),np.float32)
    x[:,:104]=np.where(missing,pre['medians'],raw);x[:,104:208]=missing
    x[:,:208]-=pre['mean'];x[:,:208]/=pre['scale']
    x[:,208:]=0;x[np.arange(len(rows)),208+bins(data['recorded_row'][rows])]=1
    return x
def simple(data,rows,state):
    flag=np.isfinite(data['X'][rows,data['feature_names'].index('Lactate__recency24h')]).astype(int)
    return np.array(state['rates'])[2*bins(data['recorded_row'][rows])+flag]
def verify_table(data,fit,state):
    flag=np.isfinite(data['X'][fit,data['feature_names'].index('Lactate__recency24h')]).astype(int)
    key=2*bins(data['recorded_row'][fit])+flag
    counts=np.array([np.sum(key==i) for i in range(16)]);positives=np.array([data['y'][fit][key==i].sum() for i in range(16)])
    rate=(positives+100*data['y'][fit].mean())/(counts+100)
    np.testing.assert_array_equal(counts,state['counts']);np.testing.assert_array_equal(positives,state['positive_counts'])
    np.testing.assert_allclose(rate,state['rates'],rtol=0,atol=0)
def check_prediction(data,rows,score,tag):
    model=cm.XGBClassifier(n_jobs=2);model.load_model(D/(tag+'.ubj'));model.set_params(n_jobs=2)
    pre=load(D/(tag+'_preprocessing.npz'));actual=np.empty(len(rows))
    for start in range(0,len(rows),20000):
        batch=rows[start:start+20000]
        actual[start:start+len(batch)]=model.predict_proba(raw_design(data,batch,pre))[:,1]
    np.testing.assert_array_equal(actual,score)
def check_preprocessing(data,fit,tag):
    pre=load(D/(tag+'_preprocessing.npz'));raw=np.asarray(data['X'][fit],np.float32)
    med=np.array([np.median(raw[np.isfinite(raw[:,j]),j]) if np.isfinite(raw[:,j]).any() else 0 for j in range(104)])
    np.testing.assert_array_equal(med,pre['medians'])
    original=np.column_stack((np.where(np.isnan(raw),med,raw),np.isnan(raw))).astype(np.float64)
    np.testing.assert_allclose(original.mean(0),pre['mean'],atol=1e-10,rtol=1e-10)
    scale=original.std(0);scale[scale==0]=1
    np.testing.assert_allclose(scale,pre['scale'],atol=1e-9,rtol=1e-9)
def main():
    summary=json.loads((R/'summary.json').read_text());assert summary['status']=='complete'
    for p,digest in summary['input_sha256'].items():assert cm.sha256(ROOT/p)==digest,p
    assert cm.sha256(ROOT/'scripts/extension_clock.py')==summary['execution_code_sha256']
    data=load_dataset();checks=[]
    original=load(ROOT/'derived/classification/models_splits.npz');fixed=load(D/'fixed_membership.npz')
    for key,value in original.items():np.testing.assert_array_equal(value,fixed[key])
    fit=fixed['fitting_row_index'];val=load(D/'validation_scores.npz');test=load(D/'confirmation_scores.npz')
    state=json.loads((R/'fixed_simple_table.json').read_text());verify_table(data,fit,state)
    check_preprocessing(data,fit,'fixed_clock')
    oldpre=load(ROOT/'derived/classification/models_preprocessing.npz');newpre=load(D/'fixed_clock_preprocessing.npz')
    for key,value in oldpre.items():np.testing.assert_array_equal(value,newpre[key])
    thresholds=summary['fixed']['thresholds']
    for key in thresholds:
        expected=cm.threshold_curve(data['y'][val['row_index']],val[key])['selected_threshold'];assert expected==thresholds[key]
    for scope,scores in [('validation',val),('confirmation',test)]:
        rows=scores['row_index'];check_prediction(data,rows,scores['clock_xgboost'],'fixed_clock')
        np.testing.assert_array_equal(simple(data,rows,state),scores['simple_time_lactate'])
        old=load(ROOT/f'derived/classification/{scope}_scores.npz');np.testing.assert_array_equal(scores['original_xgboost'],old['xgboost'])
        sources=data['patient_source'][data['patient_index'][rows]];hour=data['recorded_row'][rows]
        for result in summary['fixed'][scope]:
            mask=np.ones(len(rows),bool)
            if result['source']!='all':mask&=sources==result['source']
            if result['clock_stratum']=='1_24':mask&=hour<=24
            if result['clock_stratum']=='25_48':mask&=(hour>24)&(hour<=48)
            if result['clock_stratum']=='49_plus':mask&=hour>48
            y=data['y'][rows][mask];assert len(y)==result['hours'] and int(y.sum())==result['positive_hours']
            for key in thresholds:
                metric=cm.evaluate(y,scores[key][mask],thresholds[key]);assert metric==result['models'][key]
    checks.append('Original fit/patient splits preserved; training-only preprocessing, both saved score arrays, thresholds and all12 source/clock scopes exactly reproduced')
    fold,event=outer_folds(data);oof=load(D/'oof_scores.npz');membership=load(D/'oof_membership.npz')
    np.testing.assert_array_equal(fold,membership['patient_fold'])
    np.testing.assert_array_equal(oof['row_index'],np.flatnonzero(fold[data['patient_index']]>=0))
    for held in range(3):
        m=load(D/f'fold{held}_membership.npz');roles=inner_roles(data,fold,held,event)
        np.testing.assert_array_equal(roles,m['patient_role'])
        fit=cm.sample_fit_rows(np.flatnonzero(roles[data['patient_index']]=='training'),seed=43+held)
        np.testing.assert_array_equal(fit,m['fitting_row_index'])
        assert not np.intersect1d(data['patient_index'][fit],data['patient_index'][m['held_row_index']]).size
        assert not np.intersect1d(data['patient_index'][fit],data['patient_index'][m['calibration_row_index']]).size
        check_preprocessing(data,fit,f'fold{held}_clock')
        mask=oof['row_fold']==held;np.testing.assert_array_equal(oof['row_index'][mask],m['held_row_index'])
        check_prediction(data,m['held_row_index'],oof['clock_xgboost'][mask],f'fold{held}_clock')
        table=json.loads((R/f'fold{held}_simple_table.json').read_text());verify_table(data,fit,table)
        np.testing.assert_array_equal(simple(data,m['held_row_index'],table),oof['simple_time_lactate'][mask])
    checks.append('All three patient-held discovery folds, fit samples, preprocessing and held predictions independently reconstructed')
    with (ROOT/'reports/audit/patient_summary.csv').open(newline='',encoding='utf-8') as f:audit={r['patient_id']:r for r in csv.DictReader(f)}
    first=np.array([float(audit[str(p)]['first_iculos']) for p in data['patient_ids']]);length=np.array([int(audit[str(p)]['hours']) for p in data['patient_ids']])
    np.testing.assert_array_equal(data['current_iculos'],first[data['patient_index']]+data['recorded_row']-1)
    assert np.all(data['recorded_row']<=length[data['patient_index']])
    samples=np.random.default_rng(22).choice(len(data['y']),12,replace=False)
    for i in samples:
        patient=int(data['patient_index'][i]);pid=str(data['patient_ids'][patient]);source=str(data['patient_source'][patient]);h=int(data['recorded_row'][i])
        with (ROOT/'data'/('training_set'+source)/(pid+'.psv')).open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f,delimiter='|'))[:h]
        assert len(rows)==h
        ever=any(np.isfinite(float(r['Lactate'])) for r in rows)
        assert ever==bool(np.isfinite(data['X'][i,data['feature_names'].index('Lactate__recency24h')]))
    checks.append('All clocks reconcile with audit times/record limits;12 raw histories verify lactate flag uses current/prior measurements')
    with (R/'clock_eligibility_accounting.csv').open(newline='',encoding='utf-8') as f:accounting=list(csv.DictReader(f))
    pooled=[r for r in accounting if r['split']=='all' and r['source']=='all']
    assert sum(int(r['raw_observed_hours']) for r in pooled)==sum(int(p['hours']) for p in audit.values())
    assert sum(int(r['eligible_hours']) for r in pooled)==len(data['y'])
    assert sum(int(r['positive_hours']) for r in pooled)==int(data['y'].sum())
    assert sum(int(r['at_risk_hours_excluded_for_incomplete_future']) for r in pooled)==224424
    assert sum(int(r['eligible_positive_incomplete_six_hour_future']) for r in pooled)==41
    for row in accounting:
        pm=np.ones(len(data['patient_ids']),bool)
        if row['split']!='all':pm&=fixed['patient_role']==row['split']
        if row['source']!='all':pm&=data['patient_source']==row['source']
        h=data['recorded_row'];mask=pm[data['patient_index']]
        if row['recorded_clock']=='1_24':mask&=h<=24
        elif row['recorded_clock']=='25_48':mask&=(h>24)&(h<=48)
        else:mask&=h>48
        assert int(mask.sum())==int(row['eligible_hours'])
        assert int(data['y'][mask].sum())==int(row['positive_hours'])
    checks.append('Clock/source/split eligibility accounting reconciles all1,552,210 raw hours,1,299,870 eligible hours,224,424 incomplete-future exclusions and41 retained positives')
    # Check the tie-aware patient-weighted AP engine against sklearn on actual resamples.
    rows=test['row_index'];ids,group=np.unique(data['patient_index'][rows],return_inverse=True);y=data['y'][rows]
    rng=np.random.default_rng(20261203)
    ranks={key:RankedScores(test[key],y,group) for key in thresholds}
    for draw in range(3):
        w=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids)).astype(np.int32)
        for key,rank in ranks.items():
            expected=cm.average_precision_score(y,test[key],sample_weight=w[group])
            assert np.isclose(rank.average_precision(w),expected,atol=1e-12,rtol=1e-12)
    checks.append('Paired patient-bootstrap AP agrees with independent weighted sklearn AP on nine model/resample checks')
    cm.write_json(R/'verification.json',{'passed':True,'checks':checks,'summary_sha256':cm.sha256(R/'summary.json'),'verifier_sha256':cm.sha256(__file__)})
    print(json.dumps({'passed':True,'checks':len(checks)}))
if __name__=='__main__':main()
