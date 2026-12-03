"""Exploratory recorded-time XGBoost and time/measurement-table benchmark.

Uses frozen patient splits. The clock hypothesis was introduced after inspecting
earlier confirmation results; all subsequent estimates remain exploratory.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import argparse
import csv
import gc
import itertools
import json
from pathlib import Path
import time
import numpy as np
import classification_models as cm
from classification_data import load_dataset
from extension_temporal import outer_folds, inner_roles
from verify_classification import RankedScores

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'derived/extensions/clock'
REPORT=ROOT/'reports/extensions/clock'
BOUNDS=np.array([1,6,12,24,48,72,120])
NAMES=['recorded_hour_1','recorded_hour_2_6','recorded_hour_7_12','recorded_hour_13_24',
       'recorded_hour_25_48','recorded_hour_49_72','recorded_hour_73_120','recorded_hour_121_plus']
PRIOR=100
REPLICATES=200
SEED=20261203
INPUTS=['derived/classification/metadata.json','derived/classification/models_splits.npz',
        'derived/classification/models_preprocessing.npz','derived/classification/validation_scores.npz',
        'derived/classification/confirmation_scores.npz','reports/classification/metrics.json',
        'reports/extensions/simple_baselines/results.json','reports/audit/patient_summary.csv',
        'scripts/classification_models.py','scripts/classification_data.py','scripts/extension_temporal.py']

def csv_write(path,rows):
    rows=list(rows)
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in z.files}
def protocol():
    return {'status':'exploratory_followup','motivation':'Earlier confirmation benchmark showed signal from recorded time and lactate observation history',
            'clock':'One-based number of rows observed so far in this supplied record, not time since ICU admission',
            'clock_upper_bounds':BOUNDS.tolist(),'encoding':'Eight one-hot columns appended to original208 transformed predictors; always observed and no new missingness flags',
            'fit':'Exact original250000 uniformly sampled fitting rows; same208-column training-only preprocessing; same XGBoost parameters except two threads',
            'simple':'16 clock-band × lactate-ever-recorded cells; (positive_count +100*training_prevalence)/(count+100)',
            'lactate_flag':'Finite Lactate__recency24h means at least one current/prior recorded lactate; capped recency remains finite after24h',
            'threshold':'Each model threshold maximizes calibration/validation F1, highest score wins ties; frozen before held evaluation',
            'oof':'Three discovery patient folds reuse extension_temporal.outer_folds and inner_roles; fit-only preprocessing and100-hour shrinkage rate table per fold',
            'uncertainty':{'replicates':REPLICATES,'seed':SEED,'unit':'Paired patient-record bootstrap, retaining all eligible hours in a scope',
                           'conditional':'Frozen fits/splits/thresholds; no feature reselection, model refit or multiplicity correction'},
            'scope':'Only score when a current row exists in the provided record; no invented extrapolation beyond its end',
            'forbidden_predictors':['final_record_length','future_followup','source','current_or_future_label'],
            'threads':2}

def bins(data,rows):return np.searchsorted(BOUNDS,data['recorded_row'][rows],side='left')
def lactate_flag(data,rows):
    return np.isfinite(data['X'][rows,data['feature_names'].index('Lactate__recency24h')]).astype(np.int8)
def design(data,rows,pre):
    return np.column_stack((cm.transform(data['X'][rows],pre),np.eye(8,dtype=np.float32)[bins(data,rows)])).astype(np.float32,copy=False)
def table_fit(data,rows):
    key=2*bins(data,rows)+lactate_flag(data,rows);y=data['y'][rows]
    counts=np.bincount(key,minlength=16);positive=np.bincount(key,weights=y,minlength=16)
    prior=float(y.mean());rates=(positive+PRIOR*prior)/(counts+PRIOR)
    return {'counts':counts.tolist(),'positive_counts':positive.astype(int).tolist(),'training_prevalence':prior,'prior_hours':PRIOR,'rates':rates.tolist()}
def table_predict(data,rows,state):return np.array(state['rates'])[2*bins(data,rows)+lactate_flag(data,rows)]

def fit_clock(data,fit,evals,tag,pre=None):
    started=time.time()
    if pre is None:pre,_=cm.fit_preprocessing(data['X'][fit],data['feature_names'])
    x=design(data,fit,pre);y=data['y'][fit]
    params={**cm.PARAMETERS['xgboost'],'n_jobs':2,'scale_pos_weight':float((len(y)-y.sum())/y.sum())}
    model=cm.XGBClassifier(**params)
    with cm.threadpool_limits(limits=2):model.fit(x,y)
    del x;gc.collect()
    model.save_model(OUT/f'{tag}.ubj');np.savez_compressed(OUT/f'{tag}_preprocessing.npz',**pre)
    scores={}
    for scope,rows in evals.items():
        score=np.empty(len(rows),float)
        for start in range(0,len(rows),20000):
            batch=rows[start:start+20000];score[start:start+len(batch)]=model.predict_proba(design(data,batch,pre))[:,1]
        scores[scope]=score
    np.savez_compressed(OUT/f'{tag}_fit_rows.npz',row_index=fit)
    importance=model.feature_importances_;names=list(pre['transformed_feature_names'])+NAMES
    cm.write_json(REPORT/f'{tag}_fit.json',{'elapsed_seconds':time.time()-started,'fitting_rows':len(fit),
        'fitting_patients':len(np.unique(data['patient_index'][fit])),'positive_fitting_rows':int(y.sum()),'parameters':params,
        'transformed_features':len(names),'clock_importance_fraction':float(importance[-8:].sum()),
        'importance':[{'feature':str(n),'importance':float(v)} for n,v in zip(names,importance)]})
    print(f'{tag}: fit+prediction {time.time()-started:.1f}s',flush=True)
    return scores

def bootstrap(data,rows,scores):
    _,group=np.unique(data['patient_index'][rows],return_inverse=True);n=group.max()+1
    ranks={key:RankedScores(value,data['y'][rows],group) for key,value in scores.items()}
    rng=np.random.default_rng(SEED);draws={key:np.empty(REPLICATES) for key in scores}
    for i in range(REPLICATES):
        weights=np.bincount(rng.integers(n,size=n),minlength=n).astype(np.int32)
        for key,rank in ranks.items():draws[key][i]=rank.average_precision(weights)
    points={key:float(cm.average_precision_score(data['y'][rows],value)) for key,value in scores.items()}
    intervals={key:{'estimate':points[key],'ci95':np.quantile(a,[.025,.975]).tolist()} for key,a in draws.items()}
    differences={f'{a}_minus_{b}':{'estimate':points[a]-points[b],'ci95':np.quantile(draws[a]-draws[b],[.025,.975]).tolist()}
                 for a,b in itertools.combinations(scores,2)}
    return {'patients':int(n),'replicates':REPLICATES,'seed':SEED,'average_precision':intervals,'paired_differences':differences}

def scopes(data,rows):
    source=data['patient_source'][data['patient_index'][rows]];hour=data['recorded_row'][rows]
    for s in ('all','A','B'):
        for band in ('all','1_24','25_48','49_plus'):
            mask=np.ones(len(rows),bool) if s=='all' else source==s
            if band=='1_24':mask&=hour<=24
            if band=='25_48':mask&=(hour>=25)&(hour<=48)
            if band=='49_plus':mask&=hour>=49
            yield s,band,mask

def evaluate_scopes(data,rows,scores,thresholds,uncertainty=True):
    results=[]
    for source,band,mask in scopes(data,rows):
        part=rows[mask];pred={key:score[mask] for key,score in scores.items()}
        result={'source':source,'clock_stratum':band,'hours':len(part),'patients':len(np.unique(data['patient_index'][part])),
                'positive_hours':int(data['y'][part].sum()),'prevalence':float(data['y'][part].mean()),
                'models':{key:cm.evaluate(data['y'][part],score,thresholds[key]) for key,score in pred.items()}}
        if uncertainty:result['paired_uncertainty']=bootstrap(data,part,pred)
        results.append(result)
    return results

def accounting(data,role):
    with (ROOT/'reports/audit/patient_summary.csv').open(newline='',encoding='utf-8') as f:audit={r['patient_id']:r for r in csv.DictReader(f)}
    n=len(data['patient_ids']);length=np.array([int(audit[str(p)]['hours']) for p in data['patient_ids']])
    first=np.array([int(audit[str(p)]['first_positive_row']) if audit[str(p)]['first_positive_row'] else -1 for p in data['patient_ids']])
    pre_count=np.where(first>=1,first-1,length)
    rows=np.arange(len(data['y']));patient=data['patient_index'];out=[]
    intervals=[('1_24',1,24),('25_48',25,48),('49_plus',49,int(length.max()))]
    for split in ('all','training','validation','confirmation'):
        for source in ('all','A','B'):
            pm=np.ones(n,bool)
            if split!='all':pm&=role==split
            if source!='all':pm&=data['patient_source']==source
            for band,lo,hi in intervals:
                mask=pm[patient]&(data['recorded_row']>=lo)&(data['recorded_row']<=hi)
                raw=np.maximum(np.minimum(length[pm],hi)-lo+1,0).sum()
                risk=np.maximum(np.minimum(pre_count[pm],hi)-lo+1,0).sum()
                eligible=int(mask.sum());positive=int(data['y'][mask].sum())
                out.append({'split':split,'source':source,'recorded_clock':band,'raw_observed_hours':int(raw),
                    'pre_positive_at_risk_hours':int(risk),'eligible_hours':eligible,'positive_hours':positive,
                    'prevalence':float(positive/eligible) if eligible else None,
                    'at_risk_hours_excluded_for_incomplete_future':int(risk-eligible),
                    'eligible_positive_incomplete_six_hour_future':int(np.sum(mask&(data['y']==1)&(data['observed_future_hours']<6))),
                    'patients_reaching_stratum':int(np.sum(pm&(length>=lo))),
                    'eligible_patients':len(np.unique(patient[mask]))})
    csv_write(REPORT/'clock_eligibility_accounting.csv',out)
    final_length=[]
    for split in ('training','validation','confirmation'):
        for source in ('all','A','B'):
            for name,lo,hi in [('1_24',1,24),('25_48',25,48),('49_120',49,120),('121_plus',121,int(length.max()))]:
                pm=(role==split)&(length>=lo)&(length<=hi)
                if source!='all':pm&=data['patient_source']==source
                mask=pm[patient];nh=int(mask.sum());ny=int(data['y'][mask].sum())
                final_length.append({'split':split,'source':source,'final_record_length':name,'patients':int(pm.sum()),
                    'eligible_hours':nh,'positive_hours':ny,'prevalence':float(ny/nh) if nh else None,
                    'ever_positive_patients':int(np.sum(pm&(first>=1)))})
    csv_write(REPORT/'final_record_length_descriptors.csv',final_length)

def run_fixed(data):
    split=load_npz(ROOT/'derived/classification/models_splits.npz')
    fit,val,test=[split[k] for k in ('fitting_row_index','validation_row_index','confirmation_row_index')]
    np.savez_compressed(OUT/'fixed_membership.npz',**split)
    assert not np.intersect1d(data['patient_index'][fit],data['patient_index'][val]).size
    assert not np.intersect1d(data['patient_index'][fit],data['patient_index'][test]).size
    pre=load_npz(ROOT/'derived/classification/models_preprocessing.npz')
    predicted=fit_clock(data,fit,{'validation':val,'confirmation':test},'fixed_clock',pre)
    simple=table_fit(data,fit);cm.write_json(REPORT/'fixed_simple_table.json',simple)
    benchmark=json.loads((ROOT/'reports/extensions/simple_baselines/results.json').read_text())['fits']['recorded_time_and_lactate_measured']
    np.testing.assert_array_equal(simple['counts'],benchmark['training_count'])
    np.testing.assert_array_equal(simple['positive_counts'],benchmark['training_positives'])
    np.testing.assert_allclose(simple['rates'],benchmark['rates'],rtol=0,atol=0)
    oldval=load_npz(ROOT/'derived/classification/validation_scores.npz');oldtest=load_npz(ROOT/'derived/classification/confirmation_scores.npz')
    np.testing.assert_array_equal(oldval['row_index'],val);np.testing.assert_array_equal(oldtest['row_index'],test)
    validation={'clock_xgboost':predicted['validation'],'simple_time_lactate':table_predict(data,val,simple),'original_xgboost':oldval['xgboost']}
    confirmation={'clock_xgboost':predicted['confirmation'],'simple_time_lactate':table_predict(data,test,simple),'original_xgboost':oldtest['xgboost']}
    thresholds={key:cm.threshold_curve(data['y'][val],score)['selected_threshold'] for key,score in validation.items()}
    cm.write_json(REPORT/'fixed_thresholds.json',{'thresholds':thresholds,'fit_rows':len(fit),'validation_rows':len(val),'frozen':True})
    np.savez_compressed(OUT/'validation_scores.npz',row_index=val,**validation)
    np.savez_compressed(OUT/'confirmation_scores.npz',row_index=test,**confirmation)
    accounting(data,split['patient_role'])
    result={'validation':evaluate_scopes(data,val,validation,thresholds,False),
            'confirmation':evaluate_scopes(data,test,confirmation,thresholds,True),'thresholds':thresholds}
    cm.write_json(REPORT/'fixed_results.json',result);return result

def run_oof(data):
    fold,event=outer_folds(data);rows=np.flatnonzero(fold[data['patient_index']]>=0);rowfold=fold[data['patient_index'][rows]]
    scores={key:np.empty(len(rows),float) for key in ('clock_xgboost','simple_time_lactate')};flags={key:np.empty(len(rows),bool) for key in scores};fold_results=[]
    np.savez_compressed(OUT/'oof_membership.npz',patient_fold=fold,row_index=rows,row_fold=rowfold)
    for held in range(3):
        roles=inner_roles(data,fold,held,event);fit=cm.sample_fit_rows(np.flatnonzero(roles[data['patient_index']]=='training'),seed=43+held)
        calibration=np.flatnonzero(roles[data['patient_index']]=='calibration');test=rows[rowfold==held]
        np.savez_compressed(OUT/f'fold{held}_membership.npz',patient_role=roles,fitting_row_index=fit,calibration_row_index=calibration,held_row_index=test)
        pred=fit_clock(data,fit,{'calibration':calibration,'held':test},f'fold{held}_clock')
        simple=table_fit(data,fit);cm.write_json(REPORT/f'fold{held}_simple_table.json',simple)
        val={'clock_xgboost':pred['calibration'],'simple_time_lactate':table_predict(data,calibration,simple)}
        heldscores={'clock_xgboost':pred['held'],'simple_time_lactate':table_predict(data,test,simple)}
        thresholds={key:cm.threshold_curve(data['y'][calibration],score)['selected_threshold'] for key,score in val.items()}
        for key in scores:scores[key][rowfold==held]=heldscores[key];flags[key][rowfold==held]=heldscores[key]>=thresholds[key]
        np.savez_compressed(OUT/f'fold{held}_calibration_scores.npz',row_index=calibration,**val)
        fold_results.append({'fold':held,'thresholds':thresholds,'fitting_rows':len(fit),'calibration_patients':int((roles=='calibration').sum()),
                             'held_patients':int((roles=='held').sum()),'evaluation':evaluate_scopes(data,test,heldscores,thresholds,False)})
        cm.write_json(REPORT/'oof_folds.json',fold_results)
    np.savez_compressed(OUT/'oof_scores.npz',row_index=rows,row_fold=rowfold,**scores)
    # Pooled AP is rank-based; a single pooled operating threshold is not defined.
    pooled=[]
    for source,band,mask in scopes(data,rows):
        part=rows[mask];values={key:value[mask] for key,value in scores.items()}
        item={'source':source,'clock_stratum':band,'hours':len(part),'positive_hours':int(data['y'][part].sum()),
              'prevalence':float(data['y'][part].mean()),'models':{},'paired_uncertainty':bootstrap(data,part,values)}
        for key,value in values.items():
            y=data['y'][part];pred=flags[key][mask]
            item['models'][key]={'average_precision':float(cm.average_precision_score(y,value)),'roc_auc':float(cm.roc_auc_score(y,value)),
                'fold_threshold_confusion':{'tp':int(np.sum(pred&(y==1))),'fp':int(np.sum(pred&(y==0))),
                                           'fn':int(np.sum(~pred&(y==1))),'tn':int(np.sum(~pred&(y==0)))}}
        pooled.append(item)
    result={'folds':fold_results,'pooled':pooled,'hours':len(rows),'patients':len(np.unique(data['patient_index'][rows]))}
    cm.write_json(REPORT/'oof_results.json',result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--rerun',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    if (REPORT/'summary.json').exists() and not args.rerun:raise RuntimeError('Completed results exist; --rerun reproduces and replaces only this extension')
    started=time.time();data=load_dataset()
    provenance={p:cm.sha256(ROOT/p) for p in INPUTS}
    cm.write_json(REPORT/'protocol.json',{**protocol(),'input_sha256':provenance,'script_sha256':cm.sha256(__file__)})
    fixed=run_fixed(data);oof=run_oof(data)
    for p,digest in provenance.items():assert cm.sha256(ROOT/p)==digest,p
    cm.write_json(REPORT/'summary.json',{'status':'complete','protocol':protocol(),'fixed':fixed,'oof':oof,
        'elapsed_seconds':time.time()-started,'input_sha256':provenance,'execution_code_sha256':cm.sha256(__file__),
        'original_inputs_unchanged':True})
    print(f'Clock extension complete in {time.time()-started:.1f}s',flush=True)

if __name__=='__main__':main()
