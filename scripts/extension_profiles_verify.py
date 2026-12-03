"""Independent artifact/data checks for the isolated profile extensions."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/extensions/profiles'
D=ROOT/'derived/extensions/profiles'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
    with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def archive(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def record(name,**evidence):CHECKS.append({'check':name,'passed':True,**evidence})
CHECKS=[]

def ari(a,b):
    _,a=np.unique(a,return_inverse=True);_,b=np.unique(b,return_inverse=True)
    cells=np.zeros((a.max()+1,b.max()+1),int);np.add.at(cells,(a,b),1)
    pairs=lambda x:np.sum(x*(x-1)/2)
    observed=pairs(cells);left=pairs(cells.sum(1));right=pairs(cells.sum(0));n=len(a)*(len(a)-1)/2
    expected=left*right/n;maximum=(left+right)/2
    return float((observed-expected)/(maximum-expected)) if maximum!=expected else 1.

def independently_prepare(data,mode,threshold,mask):
    raw=[];names=[];blocks=[]
    if mode!='behavior':
        raw.append(data['medians']);names.extend('value__'+s for s in data['variable_names']);blocks.extend(['value']*34)
    if mode!='values':
        raw.append(data['observed_counts']/24);names.extend('count_fraction__'+s for s in data['variable_names']);blocks.extend(['count']*34)
    raw=np.concatenate(raw,axis=1);training=raw[mask];sources=data['source'][mask]
    selected=[j for j in range(raw.shape[1]) if all(np.isfinite(training[sources==s,j]).mean()>=threshold for s in ('A','B'))]
    med=np.array([np.median(training[np.isfinite(training[:,j]),j]) for j in selected])
    a=training[:,selected].copy()
    for j in range(a.shape[1]):a[~np.isfinite(a[:,j]),j]=med[j]
    mean=a.mean(0);scale=np.sqrt(np.mean((a-mean)**2,axis=0));keep=scale>0
    selected=np.array(selected)[keep];med=med[keep];mean=mean[keep];scale=scale[keep]
    weight=np.ones(len(selected))
    if mode=='combined':
        chosen_blocks=np.array(blocks)[selected]
        for block in ('value','count'):
            m=chosen_blocks==block;weight[m]=1/np.sqrt(m.sum())
    a=raw[:,selected].copy()
    for j in range(a.shape[1]):a[~np.isfinite(a[:,j]),j]=med[j]
    return (a-mean)/scale*weight,{'selected_indices':selected,'median':med,'mean':mean,'scale':scale,'weights':weight},np.array(names)[selected]

def predict(scores,centers):
    answer=np.empty(len(scores),int)
    for start in range(0,len(scores),1000):
        block=scores[start:start+1000]
        answer[start:start+len(block)]=np.argmin(np.sum((block[:,None,:]-centers[None,:,:])**2,axis=2),axis=1)
    return answer

def main():
    summary=json.loads((OUT/'summary.json').read_text());assert summary['status']=='complete'
    for rel,digest in summary['input_sha256'].items():assert sha(ROOT/rel)==digest,rel
    assert sha(ROOT/'scripts/extension_profiles.py')==summary['execution_code_sha256']
    record('Original inputs and execution code match their saved SHA-256 hashes',files=len(summary['input_sha256']))
    master={r['patient_id']:r for r in readcsv(ROOT/'reports/cohorts/patient_splits.csv')}
    audit=readcsv(ROOT/'reports/audit/patient_summary.csv');eligible=[]
    for p in audit:
        positive=int(p['first_positive_row']) if p['first_positive_row'] else None
        if p['time_valid']=='True' and p['label_valid']=='True' and int(p['hours'])>24 and (positive is None or positive>24):eligible.append(p['patient_id'])
    data=archive(D/'first_recorded.npz');assert set(eligible)==set(data['patient_id'])
    original=archive(ROOT/'derived/primary_features.npz');lookup={pid:i for i,pid in enumerate(data['patient_id'])}
    idx=[lookup[p] for p in original['patient_id']]
    for col in ('medians','observed_counts','outcome','future_hours'):
        np.testing.assert_allclose(data[col][idx],original[col],rtol=0,atol=0,equal_nan=True)
    for pid,source,split in zip(data['patient_id'],data['source'],data['split']):
        assert master[pid]['source']==source and master[pid]['split']==split
    record('Eligibility rederived from the full audit and master split preserved',patients=len(eligible),added=len(eligible)-len(idx),primary_excluded=0)
    rng=np.random.default_rng(812);common=set(original['patient_id']);samples=[]
    for source in ('A','B'):
        for added in (False,True):
            choices=[i for i,pid in enumerate(data['patient_id']) if (pid not in common)==added and data['source'][i]==source]
            samples.extend(rng.choice(choices,3,replace=False).tolist())
    raw_checks=[]
    for i in samples:
        pid=data['patient_id'][i];source=data['source'][i]
        with (ROOT/'data'/('training_set'+source)/(pid+'.psv')).open(encoding='utf-8',newline='') as f:
            rows=list(itertools.islice(csv.DictReader(f,delimiter='|'),24))
        assert len(rows)==24
        times=np.array([float(r['ICULOS']) for r in rows]);assert np.all(np.diff(times)==1)
        assert times[0]==data['window_start_iculos'][i] and times[-1]==data['window_end_iculos'][i]
        assert all(float(r['SepsisLabel'])==0 for r in rows)
        for j,v in enumerate(data['variable_names']):
            vals=np.array([float(r[v]) for r in rows]);vals=vals[np.isfinite(vals)]
            assert len(vals)==data['observed_counts'][i,j]
            med=np.median(vals) if len(vals) else np.nan
            np.testing.assert_allclose(med,data['medians'][i,j],rtol=0,atol=0,equal_nan=True)
        raw_checks.append({'patient_id':pid,'source':source,'window_start':times[0],'window_end':times[-1]})
    record('Twelve stratified raw-file checks rederive exactly 24 observed-row medians and counts without future data',records=raw_checks)
    assignment_tables={'original':{r['patient_id']:r for r in readcsv(ROOT/'reports/models/assignments.csv')}}
    for name,result in summary['variants'].items():
        data=archive(D/name/'input.npz');prepared=archive(D/name/'prepared.npz');pca=archive(D/name/'pca.npz');model=archive(D/name/'model.npz')
        pre=json.loads((OUT/name/'preprocessing.json').read_text());disc=data['split']=='discovery'
        for pid,source,split in zip(data['patient_id'],data['source'],data['split']):assert (source,split)==(master[pid]['source'],master[pid]['split'])
        x,pars,names=independently_prepare(data,result['mode'],result['coverage_threshold'],disc)
        for k,value in pars.items():np.testing.assert_allclose(value,pre[k],rtol=1e-12,atol=1e-12)
        assert list(names)==pre['selected_names'];np.testing.assert_allclose(x,prepared['X'],rtol=1e-11,atol=1e-11)
        covariance=np.cov(x[disc],rowvar=False,ddof=1);eigen=np.maximum(np.linalg.eigvalsh(covariance)[::-1],0)
        np.testing.assert_allclose(eigen,pca['explained_variance'],rtol=1e-10,atol=1e-12)
        count=np.searchsorted(np.cumsum(eigen/eigen.sum()),.8)+1;assert count==result['pca_components']
        scores=(x-pca['mean'])@pca['components'][:count].T
        np.testing.assert_allclose(scores,prepared['scores'],rtol=1e-10,atol=1e-10)
        np.testing.assert_array_equal(predict(scores,model['centers']),model['labels'])
        assignment_tables[name]={r['patient_id']:r for r in readcsv(OUT/name/'assignments.csv')}
        np.testing.assert_array_equal(model['labels'],[int(assignment_tables[name][p]['cluster']) for p in data['patient_id']])
        # Reproduce candidate choice directly from the three discovery criteria.
        metrics=result['candidate_metrics'];ranks={r['k']:[] for r in metrics}
        for criterion in ('silhouette','stability_median_ari','smallest_cluster_fraction'):
            for row in metrics:
                rank=1+sum(r[criterion]>row[criterion] for r in metrics)+(sum(r[criterion]==row[criterion] for r in metrics)-1)/2
                ranks[row['k']].append(rank)
        chosen=min(ranks,key=lambda k:(np.mean(ranks[k]),k));assert chosen==result['selected_k']
        stability=readcsv(OUT/name/'stability.csv');assert len(stability)==50
        for r in metrics:
            vals=[float(s['ari']) for s in stability if int(s['k'])==r['k']]
            assert np.isclose(np.median(vals),r['stability_median_ari'],rtol=0,atol=1e-14)
        checkpoint=D/name/'checkpoints'/result['signature'][:20]
        discovery_indices=np.flatnonzero(disc)
        candidates={k:archive(checkpoint/f'candidate_{k}.npz') for k in range(2,7)}
        for rep in range(10):
            idx=np.load(checkpoint/f'subsample_{rep}_indices.npy',allow_pickle=False)
            expected=np.sort(np.random.default_rng(1042+rep).choice(disc.sum(),int(.8*disc.sum()),replace=False))
            np.testing.assert_array_equal(idx,expected)
            mask=np.zeros(len(disc),bool);mask[discovery_indices[idx]]=True
            subx,subpars,_=independently_prepare(data,result['mode'],result['coverage_threshold'],mask)
            saved_subpre=json.loads((checkpoint/f'subsample_{rep}_preprocessing.json').read_text())
            for key,value in subpars.items():np.testing.assert_allclose(value,saved_subpre[key],rtol=1e-12,atol=1e-12)
            values=subx[mask];centered=values-values.mean(0)
            ev,vectors=np.linalg.eigh(centered.T@centered/(len(values)-1));order=np.argsort(ev)[::-1]
            ev=np.maximum(ev[order],0);components=vectors[:,order].T
            for component in components:
                if component[np.argmax(np.abs(component))]<0:component*=-1
            retained=int(np.searchsorted(np.cumsum(ev/ev.sum()),.8)+1)
            subscores=centered@components[:retained].T
            for k in range(2,7):
                submodel=archive(checkpoint/f'subsample_{rep}_k{k}.npz')
                np.testing.assert_array_equal(predict(subscores,submodel['centers']),submodel['labels'])
                row=next(r for r in stability if int(r['replicate'])==rep and int(r['k'])==k)
                assert np.isclose(ari(candidates[k]['labels'][idx],submodel['labels']),float(row['ari']),rtol=0,atol=1e-12)
        for sp in ('discovery','confirmation'):
            mask=data['split']==sp
            assert np.isclose(ari(model['labels'][mask],data['source'][mask]),result['source_ari'][sp],atol=1e-12)
            descriptions=[r for r in result['cluster_descriptions'] if r['split']==sp]
            assert sum(r['patients'] for r in descriptions)==mask.sum()
            for row in descriptions:
                m=mask&(model['labels']==row['cluster'])
                assert row['positive_count']==data['outcome'][m].sum()
                assert np.isclose(row['source_A_fraction'],np.mean(data['source'][m]=='A'))
        record('All-row preprocessing, PCA, frozen prediction and discovery-only rank choice reconstructed: '+name,
               patients=len(data['patient_id']),features=len(names),selected_k=chosen,subsample_models_verified=50)
    for row in readcsv(OUT/'pairwise_agreement.csv'):
        a,b=assignment_tables[row['a']],assignment_tables[row['b']]
        ids=[p for p in sorted(set(a)&set(b)) if a[p]['split']==row['split'] and (row['source']=='all' or a[p]['source']==row['source'])]
        assert len(ids)==int(row['common_patients'])
        assert np.isclose(ari([a[p]['cluster'] for p in ids],[b[p]['cluster'] for p in ids]),float(row['ari']),atol=1e-12)
    record('Every pooled/source-specific shared-patient assignment comparison independently recomputed')
    # A deterministic selected candidate refit is a practical reproducibility check.
    from numerics import fit_kmeans
    data=archive(D/'primary_values/input.npz');prepared=archive(D/'primary_values/prepared.npz');model=archive(D/'primary_values/model.npz')
    k=summary['variants']['primary_values']['selected_k'];fit=fit_kmeans(prepared['scores'][data['split']=='discovery'],k,seed=42,n_init=10)
    np.testing.assert_array_equal(fit['centers'],model['centers'])
    record('Same-seed primary values selected model reproduces exact centers',k=k,n_init=10)
    from threadpoolctl import threadpool_info
    info=threadpool_info();assert all(p['num_threads']==1 for p in info)
    record('Numerical libraries use one thread',libraries=info)
    output={'passed':True,'checks':CHECKS,'summary_sha256':sha(OUT/'summary.json'),'verifier_sha256':sha(__file__)}
    (OUT/'verification.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':True,'checks':len(CHECKS)}))

if __name__=='__main__':main()
