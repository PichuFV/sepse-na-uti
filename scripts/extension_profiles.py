"""Exploratory time-origin and observation-process profile sensitivities.

All outputs are isolated. Uses the original tested NumPy/SciPy numerics and
immutable patient split; no original analysis or raw file is modified.
"""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
import warnings
import numpy as np
try:
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError:
    from contextlib import nullcontext
    def threadpool_limits(limits=1):return nullcontext()
from audit_data import COLUMNS, INDEX
from prepare_data import load_patients, cohort_exclusion
from numerics import fit_pca, transform_pca, fit_kmeans, predict_kmeans, silhouette, adjusted_rand
from secondary_models import save_json, write_csv, choose_candidate, array_fingerprint

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/extensions/profiles'
DERIVED=ROOT/'derived/extensions/profiles'
CONFIG={'seed':42,'k_values':[2,3,4,5,6],'n_init':10,'stability_replicates':10,
        'subsample_fraction':.8,'pca_variance':.8,'silhouette_sample_max':5000,
        'selection':'Equal mean rank of discovery silhouette, median subsample ARI and minimum cluster fraction; lower k breaks ties',
        'threads':1}
INPUTS=['derived/primary_features.npz','reports/cohorts/patient_splits.csv',
        'reports/audit/patient_summary.csv','reports/audit/summary.json',
        'reports/features/preprocessing.json','reports/models/assignments.csv',
        'reports/models/summary.json','scripts/numerics.py','scripts/secondary_models.py']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in z.files}
def recorded_exclusion(p):
    if not p['time_valid'] or not p['label_valid']:return 'invalid_time_or_label'
    if p['hours']<24:return 'fewer_than_24_recorded_hours'
    if p['first_positive_row'] is not None and p['first_positive_row']<=24:return 'positive_in_first_24_recorded_hours'
    if p['hours']==24:return 'no_later_observation'
    return None

def read_window(p):
    path=ROOT/'data'/('training_set'+p['source'])/(p['patient_id']+'.psv')
    with path.open(encoding='utf-8') as f:
        assert f.readline().strip().split('|')==COLUMNS
        a=np.loadtxt(f,delimiter='|',max_rows=24,ndmin=2)
    assert a.shape==(24,41)
    assert np.array_equal(a[:,INDEX['ICULOS']],np.arange(p['first_iculos'],p['first_iculos']+24))
    assert np.all(a[:,INDEX['SepsisLabel']]==0)
    raw=a[:,:34];counts=np.isfinite(raw).sum(axis=0)
    med=np.full(34,np.nan);med[counts>0]=np.nanmedian(raw[:,counts>0],axis=0)
    return med,counts

def extract():
    primary=load_npz(ROOT/INPUTS[0]);patients=load_patients(ROOT/INPUTS[2])
    with (ROOT/INPUTS[1]).open(newline='',encoding='utf-8') as f:master={r['patient_id']:r for r in csv.DictReader(f)}
    selected=[p for p in patients if recorded_exclusion(p) is None]
    lookup={pid:i for i,pid in enumerate(primary['patient_id'])}
    selected_ids={p['patient_id'] for p in selected}
    assert all(pid in selected_ids for pid in lookup)
    provenance={p:sha(ROOT/p) for p in INPUTS}
    cache=DERIVED/'first_recorded.npz';meta=DERIVED/'extraction_provenance.json'
    signature=hashlib.sha256(json.dumps({'inputs':provenance,'code_sha256':sha(__file__),'policy':'consecutive first24 recorded rows; zero baseline labels; >=1 later row'},sort_keys=True).encode()).hexdigest()
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['signature']==signature:
        data=load_npz(cache)
    else:
        data={'patient_id':np.array([p['patient_id'] for p in selected]),'source':np.array([p['source'] for p in selected]),
              'split':np.array([master[p['patient_id']]['split'] for p in selected]),
              'outcome':np.array([int(p['ever_positive']) for p in selected],dtype=np.int8),
              'future_hours':np.array([p['hours']-24 for p in selected]),
              'window_start_iculos':np.array([p['first_iculos'] for p in selected]),
              'window_end_iculos':np.array([p['first_iculos']+23 for p in selected]),
              'medians':np.full((len(selected),34),np.nan),'observed_counts':np.zeros((len(selected),34),np.int16),
              'variable_names':primary['variable_names']}
        added=[]
        for i,p in enumerate(selected):
            if p['patient_id'] in lookup:
                j=lookup[p['patient_id']]
                for key in ('medians','observed_counts'):data[key][i]=primary[key][j]
            else:added.append((i,p))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for j,((i,p),result) in enumerate(zip(added,pool.map(read_window,[p for _,p in added]))):
                data['medians'][i],data['observed_counts'][i]=result
                if j%1000==0:print(f'Recorded-window extraction {j+1}/{len(added)}',flush=True)
        np.savez_compressed(cache,**data)
        save_json(meta,{'signature':signature,'input_sha256':provenance,'policy':'Only first24 rows read; no filling, clipping or future values'})
    primary_ids=set(primary['patient_id'])
    membership=[]
    for p in patients:
        primary_reason=cohort_exclusion(p);reason=recorded_exclusion(p)
        membership.append({**p,'split':master[p['patient_id']]['split'],'primary_eligible':primary_reason is None,
                           'recorded_eligible':reason is None,'primary_exclusion':primary_reason,'recorded_exclusion':reason,
                           'change':'shared' if primary_reason is None and reason is None else 'added' if reason is None else 'excluded_both'})
    write_csv(REPORT/'cohort_membership.csv',membership)
    summaries=[]
    for source in ('all','A','B'):
        for split in ('all','discovery','confirmation'):
            for cohort in ('primary','recorded','added'):
                mask=(np.ones(len(data['patient_id']),bool) if source=='all' else data['source']==source)
                if split!='all':mask&=data['split']==split
                common=np.isin(data['patient_id'],list(primary_ids))
                if cohort=='primary':mask&=common
                if cohort=='added':mask&=~common
                for outcome in ('all','observed_positive','no_positive_observed'):
                    m=mask.copy()
                    if outcome!='all':m&=data['outcome']==(outcome=='observed_positive')
                    row={'source':source,'split':split,'cohort':cohort,'outcome_group':outcome,'patients':int(m.sum()),
                         'positive_count':int(data['outcome'][m].sum()),'unknown_outcomes':0}
                    for col in ('future_hours','window_start_iculos','window_end_iculos'):
                        for label,q in [('min',0),('p25',.25),('median',.5),('p75',.75),('max',1)]:
                            row[col+'_'+label]=np.quantile(data[col][m],q) if m.any() else None
                    summaries.append(row)
    write_csv(REPORT/'cohort_counts_followup.csv',summaries)
    flows=[]
    for source in ('A','B'):
        for reason in sorted({r['recorded_exclusion'] or 'eligible' for r in membership}):
            q=[r for r in membership if r['source']==source and (r['recorded_exclusion'] or 'eligible')==reason]
            flows.append({'source':source,'reason':reason,'patients':len(q),'ever_positive':sum(r['ever_positive'] for r in q)})
    write_csv(REPORT/'recorded_cohort_flow.csv',flows)
    np.testing.assert_array_equal(data['patient_id'][np.isin(data['patient_id'],list(primary_ids))],primary['patient_id'])
    for col in ('medians','observed_counts','outcome','split','future_hours'):
        a=data[col][np.isin(data['patient_id'],list(primary_ids))];b=primary[col]
        if a.dtype.kind in 'fiu':np.testing.assert_allclose(a,b,rtol=0,atol=0,equal_nan=True)
        else:np.testing.assert_array_equal(a,b)
    return primary,data,provenance

def raw_features(data,mode):
    blocks=[];names=[];types=[]
    if mode in ('values','combined'):
        blocks.append(data['medians']);names.extend('value__'+v for v in data['variable_names']);types.extend(['value']*34)
    if mode in ('behavior','combined'):
        blocks.append(data['observed_counts']/24);names.extend('count_fraction__'+v for v in data['variable_names']);types.extend(['count']*34)
    return np.column_stack(blocks),np.array(names),np.array(types)

def fit_pre(raw,sources,names,types,threshold,mode):
    """Only discovery rows are accepted by the caller; no outcome is an input."""
    coverage={s:np.isfinite(raw[sources==s]).mean(axis=0) for s in ('A','B')}
    select=np.flatnonzero((coverage['A']>=threshold)&(coverage['B']>=threshold))
    med=np.nanmedian(raw[:,select],axis=0);filled=np.where(np.isfinite(raw[:,select]),raw[:,select],med)
    mean=filled.mean(0);scale=filled.std(0);keep=scale>0
    select,med,mean,scale=select[keep],med[keep],mean[keep],scale[keep]
    weight=np.ones(len(select))
    if mode=='combined':
        for block in ('value','count'):
            m=types[select]==block
            assert m.any()
            weight[m]=1/np.sqrt(m.sum())
    return {'selected_indices':select.tolist(),'selected_names':names[select].tolist(),
            'selected_blocks':types[select].tolist(),'median':med.tolist(),'mean':mean.tolist(),'scale':scale.tolist(),
            'weights':weight.tolist(),'threshold':threshold,'mode':mode,
            'coverage':{s:dict(zip(names,v)) for s,v in coverage.items()},
            'block_weighting':'Each standardized value/count block has total discovery variance1' if mode=='combined' else 'Unit variance per feature'}

def transform(raw,pre):
    a=raw[:,pre['selected_indices']]
    return ((np.where(np.isfinite(a),a,pre['median'])-pre['mean'])/pre['scale'])*pre['weights']

def run_variant(name,data,mode,threshold=.7):
    out=REPORT/name;cache=DERIVED/name
    out.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    raw,names,types=raw_features(data,mode);discovery=data['split']=='discovery';confirmation=~discovery
    provenance={'config':CONFIG,'threshold':threshold,'mode':mode,'input_arrays':array_fingerprint(data),
                'code_sha256':sha(__file__),'numerics_sha256':sha(ROOT/'scripts/numerics.py'),'numpy':np.__version__}
    signature=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    checkpoint=cache/'checkpoints'/signature[:20];checkpoint.mkdir(parents=True,exist_ok=True)
    save_json(cache/'provenance.json',{'signature':signature,**provenance})
    np.savez_compressed(cache/'input.npz',**data)
    pre=fit_pre(raw[discovery],data['source'][discovery],names,types,threshold,mode);x=transform(raw,pre)
    save_json(out/'preprocessing.json',pre)
    pca=fit_pca(x[discovery]);count=pca['n_components_80'];score=transform_pca(x,pca,count)
    np.savez_compressed(cache/'prepared.npz',X=x,scores=score)
    np.savez_compressed(cache/'pca.npz',**pca)
    sample=np.sort(np.random.default_rng(42).choice(discovery.sum(),min(5000,discovery.sum()),replace=False))
    np.save(cache/'silhouette_discovery_indices.npy',sample)
    fits={};metrics=[]
    def fit(path,a,k):
        if path.exists():return load_npz(path)
        result=fit_kmeans(a,k,seed=42,n_init=CONFIG['n_init']);np.savez_compressed(path,**result);return result
    for k in CONFIG['k_values']:
        model=fit(checkpoint/f'candidate_{k}.npz',score[discovery],k);fits[k]=model
        sizes=np.bincount(model['labels'],minlength=k)
        metrics.append({'k':k,'silhouette':silhouette(score[discovery][sample],model['labels'][sample]),
                        'smallest_cluster_fraction':sizes.min()/discovery.sum(),'inertia':float(model['inertia']),
                        'converged_initializations':int(model['converged_initializations'])})
    stability=[]
    for rep in range(CONFIG['stability_replicates']):
        idx=np.sort(np.random.default_rng(1042+rep).choice(discovery.sum(),int(.8*discovery.sum()),replace=False))
        subpre=fit_pre(raw[discovery][idx],data['source'][discovery][idx],names,types,threshold,mode)
        subx=transform(raw[discovery][idx],subpre);subpca=fit_pca(subx);subs=transform_pca(subx,subpca,subpca['n_components_80'])
        save_json(checkpoint/f'subsample_{rep}_preprocessing.json',subpre)
        np.save(checkpoint/f'subsample_{rep}_indices.npy',idx)
        for k in CONFIG['k_values']:
            model=fit(checkpoint/f'subsample_{rep}_k{k}.npz',subs,k)
            stability.append({'replicate':rep,'k':k,'patients':len(idx),'features':subx.shape[1],
                              'pca_components':subs.shape[1],'ari':adjusted_rand(fits[k]['labels'][idx],model['labels']),
                              'converged_initializations':int(model['converged_initializations'])})
        print(f'{name}: stability {rep+1}/{CONFIG["stability_replicates"]}',flush=True)
    for r in metrics:
        aris=[s['ari'] for s in stability if s['k']==r['k']]
        r['stability_median_ari']=float(np.median(aris));r['stability_min']=min(aris)
    chosen,metrics=choose_candidate(metrics)
    # This decision is saved before transforming outcomes into any descriptions.
    save_json(out/'frozen_selection.json',{'chosen_k':chosen,'candidates':metrics,'selection':CONFIG['selection']})
    model=fits[chosen];labels=predict_kmeans(score,model['centers'])
    np.testing.assert_array_equal(labels[discovery],model['labels'])
    np.savez_compressed(cache/'model.npz',centers=model['centers'],labels=labels)
    write_csv(out/'assignments.csv',({'patient_id':pid,'source':s,'split':sp,'cluster':int(c),'outcome':int(y)}
        for pid,s,sp,c,y in zip(data['patient_id'],data['source'],data['split'],labels,data['outcome'])))
    write_csv(out/'stability.csv',stability);write_csv(out/'candidate_metrics.csv',metrics)
    descriptions=[];measurement=[]
    for sp in ('discovery','confirmation'):
        scope=data['split']==sp
        for c in range(chosen):
            m=scope&(labels==c)
            descriptions.append({'split':sp,'cluster':c,'patients':int(m.sum()),'positive_count':int(data['outcome'][m].sum()),
                'positive_fraction':data['outcome'][m].mean(),'source_A_fraction':np.mean(data['source'][m]=='A'),
                'source_A_enrichment_ratio':np.mean(data['source'][m]=='A')/np.mean(data['source'][scope]=='A'),
                'future_hours_median':np.median(data['future_hours'][m]),
                'mean_measured_variable_count':np.mean((data['observed_counts'][m]>0).sum(1)),
                'mean_hourly_measurement_fraction':np.mean(data['observed_counts'][m]/24)})
            for j,v in enumerate(data['variable_names']):
                a=data['medians'][m,j];finite=a[np.isfinite(a)]
                measurement.append({'split':sp,'cluster':c,'variable':v,'patients':int(m.sum()),
                    'any_measurement_fraction':np.mean(data['observed_counts'][m,j]>0),
                    'mean_observed_hours':data['observed_counts'][m,j].mean(),
                    'median_observed_value':np.median(finite) if len(finite) else None})
    write_csv(out/'cluster_descriptions.csv',descriptions);write_csv(out/'measurement_profiles.csv',measurement)
    write_csv(out/'pca_loadings.csv',({'component':i+1,'feature':v,'weight':pca['components'][i,j]}
              for i in range(count) for j,v in enumerate(pre['selected_names'])))
    summary={'variant':name,'signature':signature,'mode':mode,'coverage_threshold':threshold,
             'patients':len(labels),'discovery_patients':int(discovery.sum()),'confirmation_patients':int(confirmation.sum()),
             'selected_k':chosen,'selected_features':pre['selected_names'],'pca_components':count,
             'retained_variance':pca['explained_variance_ratio'][:count].sum(),'candidate_metrics':metrics,
             'confirmation_silhouette':silhouette(score[confirmation],labels[confirmation]),
             'source_ari':{sp:adjusted_rand(labels[data['split']==sp],data['source'][data['split']==sp]) for sp in ('discovery','confirmation')},
             'cluster_descriptions':descriptions,'parameters':CONFIG,
             'checks':{'all_initializations_converged':all(r['converged_initializations']==CONFIG['n_init'] for r in metrics+stability),
                       'stability_fits':len(stability),'finite_model_input':bool(np.isfinite(x).all())}}
    save_json(out/'summary.json',summary)
    print(f'{name}: complete k={chosen}, confirmation silhouette={summary["confirmation_silhouette"]:.4f}',flush=True)
    return summary

def compare():
    paths={'original':ROOT/'reports/models/assignments.csv'}
    paths.update({p.parent.name:p for p in REPORT.glob('*/assignments.csv')})
    tables={}
    for name,p in paths.items():
        with p.open(newline='',encoding='utf-8') as f:tables[name]={r['patient_id']:r for r in csv.DictReader(f)}
    rows=[]
    for i,a in enumerate(tables):
        for b in list(tables)[i+1:]:
            common=sorted(set(tables[a])&set(tables[b]))
            for sp in ('discovery','confirmation'):
                for src in ('all','A','B'):
                    ids=[pid for pid in common if tables[a][pid]['split']==sp and (src=='all' or tables[a][pid]['source']==src)]
                    assert all(tables[a][pid]['split']==tables[b][pid]['split'] for pid in ids)
                    rows.append({'a':a,'b':b,'split':sp,'source':src,'common_patients':len(ids),
                                 'ari':adjusted_rand([int(tables[a][p]['cluster']) for p in ids],[int(tables[b][p]['cluster']) for p in ids])})
    write_csv(REPORT/'pairwise_agreement.csv',rows)
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',default='all');args=parser.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True);DERIVED.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        primary,recorded,provenance=extract()
        variants={'primary_values':(primary,'values',.7),'recorded_values':(recorded,'values',.7),
                  'primary_behavior':(primary,'behavior',.7),'primary_combined':(primary,'combined',.7),
                  'coverage50':(primary,'values',.5),'coverage80':(primary,'values',.8)}
        for name,(data,mode,threshold) in variants.items():
            if args.variant in ('all',name):run_variant(name,data,mode,threshold)
        comparisons=compare()
    for rel,digest in provenance.items():assert sha(ROOT/rel)==digest,f'Original input changed: {rel}'
    summaries={p.parent.name:json.loads(p.read_text()) for p in REPORT.glob('*/summary.json')}
    save_json(REPORT/'summary.json',{'status':'complete' if len(summaries)==6 else 'partial',
         'input_sha256':provenance,'execution_code_sha256':sha(__file__),'variants':summaries,
         'pairwise_agreement':comparisons,'original_inputs_unchanged':True})

if __name__=='__main__':main()
