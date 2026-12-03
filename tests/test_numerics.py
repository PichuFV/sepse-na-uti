import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from numerics import fit_pca, transform_pca, fit_kmeans, predict_kmeans, adjusted_rand, silhouette


class NumericalTests(unittest.TestCase):
    def test_pca_matches_independent_svd_and_reconstructs(self):
        x = np.random.default_rng(12).normal(size=(200, 5)) * [1, 2, 3, 4, 5]
        p = fit_pca(x)
        singular = np.linalg.svd(x-x.mean(0), compute_uv=False)
        np.testing.assert_allclose(p['explained_variance'], singular**2/199, rtol=1e-12)
        np.testing.assert_allclose(transform_pca(x,p)@p['components']+p['mean'],x,atol=1e-12)
        self.assertGreaterEqual(np.cumsum(p['explained_variance_ratio'])[p['n_components_80']-1],.8)

    def test_kmeans_known_solution_multiple_initializations(self):
        x = np.array([[0.],[1.],[2.],[10.],[11.],[12.]])
        m = fit_kmeans(x,2,n_init=20)
        np.testing.assert_allclose(np.sort(m['centers'].ravel()), [1,11])
        self.assertAlmostEqual(m['inertia'],4)
        self.assertEqual(adjusted_rand(m['labels'],[0,0,0,1,1,1]),1)
        np.testing.assert_array_equal(predict_kmeans(x,m['centers']),m['labels'])
        self.assertTrue(m['converged'])

    def test_silhouette_hand_computed(self):
        x=np.array([[0.],[1.],[9.],[10.]])
        expected=np.mean([(9.5-1)/9.5,(8.5-1)/8.5,(8.5-1)/8.5,(9.5-1)/9.5])
        self.assertAlmostEqual(silhouette(x,[0,0,1,1]),expected)
        self.assertIsNone(silhouette(x,[0,0,0,0]))

    def test_ari_known_cases(self):
        self.assertEqual(adjusted_rand([0,0,1,1],[3,3,2,2]),1)
        self.assertAlmostEqual(adjusted_rand([0,0,1,1],[0,1,0,1]),-.5,delta=1e-15)

    def test_pca_confirmation_uses_frozen_center(self):
        x=np.array([[0.,0.],[1.,0.],[2.,1.]])
        p=fit_pca(x); before=p['mean'].copy()
        transform_pca(np.full((20,2),1e9),p)
        np.testing.assert_array_equal(p['mean'],before)

if __name__ == '__main__': unittest.main()
