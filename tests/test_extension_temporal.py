import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extension_temporal_features import patient_features, pattern_feature, fit_resp_edge, cache_matches
from extension_temporal import budget_threshold, outer_folds, inner_roles


class TemporalExtensionTests(unittest.TestCase):
    def test_cache_rejects_changed_signature_or_shape(self):
        arrays={'trends':np.zeros((2,15),np.float32),'bins':np.zeros((2,4),np.float64),'full':np.ones(2,bool)}
        signature={'algorithm':'one','input':'one'}
        self.assertTrue(cache_matches({'cache_signature':signature},signature,arrays,2))
        self.assertFalse(cache_matches({'cache_signature':signature},{'algorithm':'two','input':'one'},arrays,2))
        self.assertFalse(cache_matches({'cache_signature':signature},signature,arrays,3))

    def test_past_only_and_future_perturbation(self):
        raw=np.arange(100,dtype=float).reshape(20,5)
        before=patient_features(raw)
        changed=raw.copy();changed[12:]=99999
        after=patient_features(changed)
        for a,b in zip(before,after):np.testing.assert_array_equal(a[:12],b[:12])

    def test_three_hour_bins_current_inclusive_and_no_partial_pattern(self):
        raw=np.zeros((13,5));raw[:,0]=np.arange(1,14)
        trends,bins,full=patient_features(raw)
        np.testing.assert_array_equal(bins[11],[2,5,8,11])
        np.testing.assert_array_equal(bins[12],[3,6,9,12])
        self.assertTrue(np.isnan(bins[:11]).all());self.assertEqual(full.sum(),2)

    def test_ols_uses_observed_time_coordinates_and_requires_three(self):
        raw=np.full((6,5),np.nan);raw[[0,2,5],0]=[1,5,11]
        trends,_,_=patient_features(raw)
        self.assertAlmostEqual(trends[-1,0],2)
        self.assertEqual(trends[-1,10],3)
        self.assertAlmostEqual(trends[-1,5],5)
        self.assertTrue(np.isnan(trends[2,0]))

    def test_frozen_pattern_positions_unknown_bins_and_strict_upper(self):
        bins=np.array([[21,21,21,np.nan],[np.nan,21,21,21],[21,np.nan,21,21],[20,21,21,0],[21,21,21,21]],float)
        result=pattern_feature(bins,[True,True,True,True,False],20)
        np.testing.assert_array_equal(result[:4],[1,1,0,0]);self.assertTrue(np.isnan(result[4]))

    def test_fold_only_patient_median_edges_ignore_held_values(self):
        ids=np.array([str(i) for i in range(40)]);medians=np.arange(40,dtype=float)
        fitted=fit_resp_edge(ids,medians,ids[:30]);changed=medians.copy();changed[30:]=1e9
        self.assertEqual(fitted,fit_resp_edge(ids,changed,ids[:30]))
        self.assertAlmostEqual(fitted['upper'],np.quantile(medians[:30],2/3))

    def test_budget_threshold_conservatively_excludes_ties(self):
        y=np.array([0,0,0,0,1]);s=np.array([.9,.8,.8,.1,.95])
        result=budget_threshold(y,s,500)
        self.assertEqual(result['calibration_fp'],1)
        self.assertGreater(result['threshold'],.8)
        self.assertTrue(s[-1]>=result['threshold'])
        zero=budget_threshold(y,s,0);self.assertEqual(zero['calibration_fp'],0)

    def test_outer_and_inner_splits_group_patients_and_exclude_confirmation(self):
        n=120;p=np.repeat(np.arange(n),3)
        source=np.repeat(['A','B'],60);split=np.tile(np.array(['discovery']*54+['confirmation']*6),2)
        event=np.tile(np.arange(60)%2,2)
        data={'patient_index':p,'patient_offsets':np.arange(n+1)*3,'y':np.repeat(event,3),
              'patient_split':split,'patient_source':source}
        fold,ev=outer_folds(data);self.assertTrue(np.all(fold[split=='confirmation']==-1))
        self.assertEqual(set(fold[split=='discovery']),{0,1,2})
        for held in range(3):
            role=inner_roles(data,fold,held,ev)
            self.assertTrue(np.all(role[fold==held]=='held'))
            self.assertTrue(np.all(role[split=='confirmation']=='excluded'))
            self.assertTrue(np.any(role=='training') and np.any(role=='calibration'))


if __name__=='__main__':unittest.main()
