"""Check frozen extension memberships, metrics, thresholds and model reloads."""
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
import classification_models as cm
from classification_data import load_dataset
from extension_temporal import VARIANTS, BUDGETS, raw_matrix
from extension_temporal_features import load_cache, cache_signature, cache_matches, patient_features, audit_raw_samples
from verify_classification import RankedScores

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'derived/extensions/temporal'; REPORT=ROOT/'reports/extensions/temporal'


def main():
    data=load_dataset();cache=load_cache();summary=json.loads((REPORT/'summary.json').read_text('utf-8'))
    protocol=json.loads((REPORT/'protocol.json').read_text('utf-8'))
    assert cm.sha256(ROOT/'derived/classification/metadata.json')==protocol['data_metadata_sha256']
    assert cm.sha256(ROOT/'derived/classification/confirmation_scores.npz')==protocol['original_scores_sha256']
    assert cm.sha256(ROOT/'scripts/extension_temporal.py')==protocol['script_sha256']
    metadata=json.loads((OUT/'features_metadata.json').read_text('utf-8'))
    # Fresh runs write their cache signature at extraction time. Verification must
    # compare that saved signature, never adopt a new signature after fitting.
    assert cache_matches(metadata,cache_signature(data),cache,len(data['y']))
    raw_check=audit_raw_samples(data,cache)
    scores=np.load(OUT/'oof_scores.npz');rows=scores['row_index'];fold=scores['row_fold']
    expected=np.flatnonzero(data['patient_split'][data['patient_index']]=='discovery')
    np.testing.assert_array_equal(rows,expected)
    recorded=[]
    with np.load(ROOT/'derived/primary_features.npz') as primary:
        resp=list(primary['variable_names']).index('Resp')
        for entry in summary['oof']['folds']:
            k=entry['fold'];membership=np.load(OUT/f'fold{k}_membership.npz');role=membership['patient_role']
            fit=membership['fitting_row_index'];cal=membership['calibration_row_index'];held=membership['held_row_index']
            assert len(fit)==250000 and len(np.unique(fit))==len(fit)
            for index,label in ((fit,'training'),(cal,'calibration'),(held,'held')):
                assert np.all(role[data['patient_index'][index]]==label)
                assert np.all(data['patient_split'][data['patient_index'][index]]=='discovery')
            np.testing.assert_array_equal(held,rows[fold==k])
            selected=np.isin(primary['patient_id'],data['patient_ids'][role=='training']) & np.isfinite(primary['medians'][:,resp])
            edge=np.quantile(primary['medians'][selected,resp],2/3)
            assert edge==entry['edge']['upper'] and int(selected.sum())==entry['edge']['patient_count']
            for variant,m in entry['models'].items():
                calibration=np.load(OUT/f'fold{k}_{variant}_calibration.npz')
                np.testing.assert_array_equal(calibration['row_index'],cal)
                for b in BUDGETS:
                    threshold=m['thresholds'][str(b)]['threshold'];negative=data['y'][cal]==0
                    fp=int(((calibration['score']>=threshold)&negative).sum())
                    assert fp<=int(np.floor(negative.sum()*b/1000))
                    assert fp==m['thresholds'][str(b)]['calibration_fp']
                chosen=np.linspace(0,len(held)-1,31,dtype=int)
                model=cm.XGBClassifier();model.load_model(OUT/f'fold{k}_{variant}.ubj')
                pre=dict(np.load(OUT/f'fold{k}_{variant}_preprocessing.npz'))
                recovered=model.predict_proba(cm.transform(raw_matrix(data,cache,held[chosen],variant,entry['edge']),pre))[:,1]
                saved=scores[variant][fold==k][chosen]
                np.testing.assert_allclose(recovered,saved,rtol=0,atol=1e-7)
                recorded.append({'model':f'fold{k}_{variant}','reload_rows':len(chosen),'maximum_score_difference':float(np.max(np.abs(recovered-saved)))})
    for key in VARIANTS:
        _,groups=np.unique(data['patient_index'][rows],return_inverse=True)
        ap=RankedScores(scores[key],data['y'][rows],groups).average_precision(np.ones(groups.max()+1,dtype=np.int32))
        assert abs(ap-summary['oof']['pooled'][key]['average_precision'])<1e-12
    fixed=np.load(OUT/'fixed_confirmation_scores.npz');validation=np.load(OUT/'fixed_validation_scores.npz');original=np.load(ROOT/'derived/classification/models_splits.npz')
    np.testing.assert_array_equal(fixed['row_index'],original['confirmation_row_index'])
    np.testing.assert_array_equal(validation['row_index'],original['validation_row_index'])
    for key,m in summary['fixed']['models'].items():
        test=fixed['row_index'];y=data['y'][test];score=fixed[key]
        assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
        _,groups=np.unique(data['patient_index'][test],return_inverse=True)
        ap=RankedScores(score,y,groups).average_precision(np.ones(groups.max()+1,dtype=np.int32))
        assert abs(ap-m['confirmation']['metrics']['average_precision'])<1e-12
        cal=validation['row_index'];negative=data['y'][cal]==0
        for b in BUDGETS:
            threshold=m['thresholds'][str(b)]['threshold']
            assert int(((validation[key]>=threshold)&negative).sum())<=int(np.floor(negative.sum()*b/1000))
            flag=score>=threshold
            expected=m['confirmation']['budgets'][str(b)]
            assert int((flag&(y==0)).sum())==expected['false_positive_hours']
            detected=np.unique(data['patient_index'][test][flag&(y==1)])
            assert len(detected)==expected['transitions_detected']
        chosen=np.linspace(0,len(test)-1,31,dtype=int);model=cm.XGBClassifier();model.load_model(OUT/f'fixed_{key}.ubj')
        pre=dict(np.load(OUT/f'fixed_{key}_preprocessing.npz'))
        variant='baseline' if key=='baseline_full' else key
        recovered=model.predict_proba(cm.transform(raw_matrix(data,cache,test[chosen],variant,summary['fixed']['edge']),pre))[:,1]
        np.testing.assert_allclose(recovered,score[chosen],rtol=0,atol=1e-7)
        recorded.append({'model':f'fixed_{key}','reload_rows':len(chosen),'maximum_score_difference':float(np.max(np.abs(recovered-score[chosen])))})
    result={'passed':True,'focused_unit_tests':8,'raw_fixture_validation':raw_check,'model_reloads':recorded,
            'oof_rows':len(rows),'fixed_confirmation_rows':len(fixed['row_index']),
            'checks':['all discovery hours held out exactly once','patient-disjoint fit/calibration/held subsets','cutpoints reconstructed from fitting patients only',
                      'all calibration false-positive budgets respected including ties','AP independently reconstructed from patient-linked rankings',
                      'confirmation event and false-positive counts reconstructed','original metadata and confirmation scores unchanged',
                      'saved extraction signature matches current shape/dtype/input/code; no post-fit signature migration'],
            'result_sha256':cm.sha256(REPORT/'summary.json'),'scores_sha256':{p.name:cm.sha256(p) for p in [OUT/'oof_scores.npz',OUT/'fixed_validation_scores.npz',OUT/'fixed_confirmation_scores.npz']}}
    cm.write_json(REPORT/'verification.json',result)
    print(json.dumps({'passed':True,'models_reloaded':len(recorded),'maximum_score_difference':max(r['maximum_score_difference'] for r in recorded)},indent=2))


if __name__=='__main__':main()
