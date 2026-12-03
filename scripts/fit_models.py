"""Fit discovery PCA and K-means, freeze selection, then describe confirmation.

Run: python scripts/fit_models.py
Checkpoint reuse requires identical numerical code, inputs, and parameters.
"""
from __future__ import annotations
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from numerics import fit_pca, transform_pca, fit_kmeans, predict_kmeans, adjusted_rand, silhouette

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'models'
CACHE = ROOT / 'derived' / 'models'


def write_csv(path, rows):
    rows=list(rows)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['empty'])
        w.writeheader(); w.writerows(rows)


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [clean(v) for v in value]
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(np.bool_,)): return bool(value)
    if isinstance(value,(float,np.floating)): return float(value) if np.isfinite(value) else None
    return value


def save_json(path, value):
    path.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def fit_resample_preprocessing(raw, sources):
    observed=np.isfinite(raw)
    coverage=np.vstack([observed[sources==s].mean(0) for s in ('A','B')])
    selected=np.flatnonzero((coverage>=.70).all(0))
    values=raw[:,selected]
    medians=np.nanmedian(values,axis=0)
    filled=np.where(np.isfinite(values),values,medians)
    scale=filled.std(0)
    keep=scale>0
    filled=filled[:,keep]
    return (filled-filled.mean(0))/scale[keep]


def cache_fit(path, x, k):
    if path.exists():
        with np.load(path,allow_pickle=False) as z: return {key:z[key] for key in z.files}
    result=fit_kmeans(x,k,seed=42,n_init=20)
    np.savez_compressed(path,**result)
    return result


def proportion_interval(y, rng):
    if not len(y): return [None,None]
    draws=rng.binomial(len(y),np.mean(y),size=1000)/len(y)
    return np.quantile(draws,[.025,.975]).tolist()


def median_bootstrap_difference(a,b,rng):
    a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
    if not len(a) or not len(b): return (None,None,None)
    draws=np.empty(1000)
    for i in range(1000):
        draws[i]=np.median(a[rng.integers(len(a),size=len(a))])-np.median(b[rng.integers(len(b),size=len(b))])
    return float(np.median(a)-np.median(b)),*np.quantile(draws,[.025,.975]).tolist()


def main():
    OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
    files=[ROOT/'derived/primary_features.npz',ROOT/'derived/prepared.npz',ROOT/'reports/features/preprocessing.json',
           Path(__file__),Path(__file__).with_name('numerics.py')]
    digest=hashlib.sha256()
    for path in files: digest.update(path.read_bytes())
    signature=digest.hexdigest()
    signature_file=CACHE/'signature.txt'
    if signature_file.exists() and signature_file.read_text().strip()!=signature:
        raise RuntimeError('Model checkpoint input/code signature differs. Preserve old results and use a fresh derived/models directory.')
    signature_file.write_text(signature+'\n')
    with np.load(files[0],allow_pickle=False) as z: data={k:z[k] for k in z.files}
    with np.load(files[1],allow_pickle=False) as z: prepared={k:z[k] for k in z.files}
    pre=json.loads(files[2].read_text())
    assert np.array_equal(data['patient_id'],prepared['patient_id'])
    x=prepared['X']; disc=data['split']=='discovery'; conf=~disc
    assert set(data['split'])=={'discovery','confirmation'}
    assert np.isfinite(x).all()
    xd=x[disc]
    pca=fit_pca(xd); count=pca['n_components_80']
    scores=transform_pca(x,pca)
    np.savez_compressed(CACHE/'pca.npz',**pca)
    np.savez_compressed(CACHE/'scores.npz',patient_id=data['patient_id'],split=data['split'],scores=scores)
    write_csv(OUT/'pca_variance.csv',({'component':i+1,'variance':v,'ratio':r,'cumulative_ratio':c}
              for i,(v,r,c) in enumerate(zip(pca['explained_variance'],pca['explained_variance_ratio'],np.cumsum(pca['explained_variance_ratio'])))))
    write_csv(OUT/'pca_loadings.csv',({'component':i+1,'variable':name,'weight':pca['components'][i,j],
               'loading':pca['components'][i,j]*np.sqrt(pca['explained_variance'][i])}
              for i in range(x.shape[1]) for j,name in enumerate(prepared['selected_variables'])))
    sample=np.sort(np.random.default_rng(42).choice(len(xd),size=min(5000,len(xd)),replace=False))
    np.save(CACHE/'silhouette_sample_indices.npy',sample)
    fits={}; metrics=[]
    for k in range(2,7):
        model=cache_fit(CACHE/f'k{k}.npz',scores[disc,:count],k)
        fits[k]=model
        sizes=np.bincount(model['labels'],minlength=k)
        sil=silhouette(scores[disc,:count][sample],model['labels'][sample])
        metrics.append({'k':k,'silhouette':sil,'smallest_cluster_n':int(sizes.min()),
                        'smallest_cluster_fraction':sizes.min()/len(xd),'inertia':float(model['inertia']),
                        'converged_initializations':int(model['converged_initializations'])})
        print(f'Discovery k={k}: silhouette={sil:.4f}, sizes={sizes.tolist()}',flush=True)
    stability=[]
    for b in range(30):
        path=CACHE/f'stability_{b:02d}.json'
        if path.exists():
            batch=json.loads(path.read_text())
        else:
            idx=np.sort(np.random.default_rng(1042+b).choice(len(xd),size=int(np.floor(.8*len(xd))),replace=False))
            xs=fit_resample_preprocessing(data['medians'][disc][idx],data['source'][disc][idx])
            ps=fit_pca(xs); xs=transform_pca(xs,ps,ps['n_components_80'])
            batch=[]
            for k in range(2,7):
                ms=fit_kmeans(xs,k,seed=42,n_init=20)
                batch.append({'subsample':b,'k':k,'n_patients':len(idx),'n_components':xs.shape[1],
                              'ari':adjusted_rand(fits[k]['labels'][idx],ms['labels']),
                              'converged_initializations':ms['converged_initializations']})
            save_json(path,batch)
        stability.extend(batch)
        print(f'Stability subsample {b+1}/30 complete',flush=True)
    write_csv(OUT/'stability.csv',stability)
    for row in metrics:
        values=np.array([r['ari'] for r in stability if r['k']==row['k']])
        row.update({'stability_median_ari':np.median(values),'stability_p25':np.quantile(values,.25),
                    'stability_p75':np.quantile(values,.75),'stability_minimum':values.min()})
    # A predeclared, outcome-blind equal-rank aggregation of the three planned criteria.
    for key in ('silhouette','stability_median_ari','smallest_cluster_fraction'):
        ranks=rankdata(-np.array([r[key] for r in metrics]),method='average')
        for row,rank in zip(metrics,ranks): row[key+'_rank']=float(rank)
    for row in metrics:
        row['mean_selection_rank']=np.mean([row[key+'_rank'] for key in ('silhouette','stability_median_ari','smallest_cluster_fraction')])
    chosen=min(metrics,key=lambda r:(r['mean_selection_rank'],r['k']))['k']
    write_csv(OUT/'candidate_metrics.csv',metrics)
    model=fits[chosen]
    # Freeze model choice, centers, and profile-comparison variables before confirmation summaries.
    selected_indices=prepared['selected_indices'].astype(int)
    raw=data['medians'][:,selected_indices]
    discovery_profiles=np.vstack([np.nanmedian(raw[disc][model['labels']==k],axis=0) for k in range(chosen)])
    standardized_range=np.ptp(discovery_profiles,axis=0)/np.asarray(pre['scale'])
    contrast_indices=np.argsort(-standardized_range,kind='stable')[:3]
    reference=int(np.argmax(np.bincount(model['labels'],minlength=chosen)))
    freeze={'selected_k':chosen,'signature':signature,'n_components_80':count,
            'selection':'Minimum mean rank of descending silhouette, median subsample ARI, and smallest-cluster fraction; lower k breaks ties. No outcome used.',
            'contrast_variables':prepared['selected_variables'][contrast_indices].tolist(),
            'reference_cluster':reference,'bootstrap_replicates':1000,'bootstrap_seed':42}
    save_json(OUT/'frozen_selection.json',freeze)
    np.savez_compressed(CACHE/'frozen_cluster_model.npz',centers=model['centers'],**pca)
    labels=predict_kmeans(scores[:,:count],model['centers'])
    np.testing.assert_array_equal(labels[disc],model['labels'])
    write_csv(OUT/'assignments.csv',({'patient_id':pid,'source':src,'split':sp,'outcome':int(y),'cluster':int(l),
               'PC1':float(p[0]),'PC2':float(p[1])} for pid,src,sp,y,l,p in zip(data['patient_id'],data['source'],data['split'],data['outcome'],labels,scores)))
    rng=np.random.default_rng(42)
    profiles=[]; descriptions=[]
    for partition in ('discovery','confirmation'):
        for source in ('all','A','B'):
            for cluster in range(chosen):
                mask=(data['split']==partition)&(labels==cluster)
                if source!='all': mask &= data['source']==source
                if not mask.any(): continue
                y=data['outcome'][mask]
                lo,hi=proportion_interval(y,rng)
                descriptions.append({'split':partition,'source':source,'cluster':cluster,'patients':int(mask.sum()),
                    'positive_count':int(y.sum()),'positive_fraction':float(y.mean()),'positive_ci_low':lo,'positive_ci_high':hi,
                    'source_A_fraction':float(np.mean(data['source'][mask]=='A')),
                    'age_median':float(np.nanmedian(data['age'][mask])),
                    'recorded_gender_1_fraction':float(np.nanmean(data['gender'][mask])),
                    'future_hours_median':float(np.median(data['future_hours'][mask])),
                    'missing_selected_features_fraction':float(np.mean(~np.isfinite(raw[mask]))),
                    'unit1_recorded_fraction':float(np.mean(np.isfinite(data['unit1'][mask]))),
                    'unit1_positive_fraction_among_recorded':float(np.nanmean(data['unit1'][mask])),
                    'unit2_positive_fraction_among_recorded':float(np.nanmean(data['unit2'][mask])),
                    'any_standardized_value_above_abs5_fraction':float(np.mean((np.abs(x[mask])>5).any(1)))})
                for j,name in enumerate(prepared['selected_variables']):
                    observed=raw[mask,j]; finite=observed[np.isfinite(observed)]
                    profiles.append({'split':partition,'source':source,'cluster':cluster,'variable':name,'patients':int(mask.sum()),
                        'observed_patients':len(finite),'median':float(np.median(finite)) if len(finite) else None,
                        'p25':float(np.quantile(finite,.25)) if len(finite) else None,
                        'p75':float(np.quantile(finite,.75)) if len(finite) else None,
                        'missing_fraction':float(np.mean(~np.isfinite(observed))),
                        'mean_observed_hours':float(np.mean(data['observed_counts'][mask,selected_indices[j]]))})
    write_csv(OUT/'cluster_descriptions.csv',descriptions); write_csv(OUT/'cluster_profiles.csv',profiles)
    contrasts=[]
    for partition in ('discovery','confirmation'):
        for cluster in range(chosen):
            if cluster==reference: continue
            for j in contrast_indices:
                a=raw[(data['split']==partition)&(labels==cluster),j]
                b=raw[(data['split']==partition)&(labels==reference),j]
                point,lo,hi=median_bootstrap_difference(a,b,rng)
                contrasts.append({'split':partition,'cluster':cluster,'reference_cluster':reference,
                    'variable':prepared['selected_variables'][j],'median_difference':point,'ci_low':lo,'ci_high':hi})
    write_csv(OUT/'profile_contrasts.csv',contrasts)
    original=cache_fit(CACHE/'original_space.npz',xd,chosen)
    imputed=np.where(np.isfinite(raw),raw,np.asarray(pre['median_imputation']))
    robust_center=np.median(imputed[disc],axis=0)
    robust_scale=np.quantile(imputed[disc],.75,axis=0)-np.quantile(imputed[disc],.25,axis=0)
    robust_scale=np.where(robust_scale>0,robust_scale,1)
    rx=(imputed-robust_center)/robust_scale
    rp=fit_pca(rx[disc]); rs=transform_pca(rx,rp,rp['n_components_80'])
    robust=cache_fit(CACHE/'robust_scale.npz',rs[disc],chosen)
    sensitivity={
        'original_standardized_space':{'discovery_ari_to_primary':adjusted_rand(model['labels'],original['labels']),
            'discovery_cluster_sizes':np.bincount(original['labels'],minlength=chosen).tolist(),
            'silhouette':silhouette(xd[sample],original['labels'][sample]),
            'confirmation_ari_to_primary':adjusted_rand(labels[conf],predict_kmeans(x[conf],original['centers']))},
        'robust_scaling':{'discovery_ari_to_primary':adjusted_rand(model['labels'],robust['labels']),
            'discovery_cluster_sizes':np.bincount(robust['labels'],minlength=chosen).tolist(),
            'silhouette':silhouette(rs[disc][sample],robust['labels'][sample]),
            'confirmation_ari_to_primary':adjusted_rand(labels[conf],predict_kmeans(rs[conf],robust['centers'])),
            'n_components_80':rp['n_components_80'],'zero_IQR_features':prepared['selected_variables'][np.quantile(imputed[disc],.75,axis=0)==np.quantile(imputed[disc],.25,axis=0)].tolist()},
        'scope':'Same selected k, selected features and split; no second k search or stability search for sensitivities.'}
    save_json(OUT/'sensitivities.json',sensitivity)
    summary={'signature':signature,'discovery_patients':int(disc.sum()),'confirmation_patients':int(conf.sum()),
        'selected_variables':prepared['selected_variables'].tolist(),'pca_components_80':count,
        'pca_first_two_variance':float(pca['explained_variance_ratio'][:2].sum()),
        'pca_retained_variance':float(pca['explained_variance_ratio'][:count].sum()),'selected_k':chosen,
        'candidate_metrics':metrics,'silhouette_sample_size':len(sample),'stability_subsamples':30,
        'stability_all_converged_initializations':all(r['converged_initializations']==20 for r in stability),
        'bootstrap_replicates':1000,'selected_cluster_descriptions':[d for d in descriptions if d['source']=='all'],
        'confirmation_silhouette':silhouette(scores[conf,:count],labels[conf]),
        'confirmation_silhouette_note':'All confirmation patients; descriptive only, never used for selection.',
        'sensitivities':sensitivity}
    save_json(OUT/'summary.json',summary)
    save_json(OUT/'checks.json',{'finite_inputs':True,'frozen_discovery_assignments_reproduced':True,
        'no_outcome_used_for_model_selection':True,'rows_assigned_once':len(labels)==len(data['patient_id']),
        'discovery_zero_mean_max_absolute':float(np.abs(xd.mean(0)).max()),
        'discovery_unit_std_max_error':float(np.abs(xd.std(0)-1).max()),
        'all_candidate_initializations_converged':all(int(m['converged_initializations'])==20 for m in fits.values()),
        'stability_rows':len(stability)})
    print(json.dumps(clean(summary),indent=2),flush=True)


if __name__=='__main__': main()
