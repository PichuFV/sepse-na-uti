"""Meaningful split, preprocessing and threshold checks without clinical data."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from classification_models import (evaluate, fit_preprocessing, grouped_importance,
                                   sample_fit_rows, split_patients, threshold_curve, transform)


class ClassificationModelsTests(unittest.TestCase):
    def test_patient_roles_are_disjoint_stratified_and_confirmation_independent(self):
        source = np.array(["A"] * 12 + ["B"] * 12)
        split = np.array(["discovery"] * 10 + ["confirmation"] * 2)  # repeated by source
        split = np.tile(split, 2)
        event = np.tile([0] * 5 + [1] * 5 + [0, 1], 2)
        eligible = np.ones(24, dtype=bool)
        roles = split_patients(source, split, event, eligible)
        self.assertEqual(int((roles == "validation").sum()), 4)
        self.assertEqual(int((roles == "training").sum()), 16)
        self.assertTrue(np.all(roles[split == "confirmation"] == "confirmation"))
        changed_event = event.copy();changed_event[split == "confirmation"] ^= 1
        np.testing.assert_array_equal(roles, split_patients(source, split, changed_event, eligible))
        for src in ["A", "B"]:
            for target in [0, 1]:
                self.assertEqual(int(((roles == "validation") & (source == src) & (event == target)).sum()), 1)

    def test_sampling_is_bounded_unique_and_deterministic(self):
        eligible = np.arange(100, 200)
        a = sample_fit_rows(eligible, cap=20)
        np.testing.assert_array_equal(a, sample_fit_rows(eligible, cap=20))
        self.assertEqual(len(a), 20)
        self.assertEqual(len(set(a)), 20)
        self.assertTrue(set(a) <= set(eligible))
        np.testing.assert_array_equal(sample_fit_rows(eligible, cap=500), eligible)

    def test_training_only_medians_scaler_and_all_missing_column(self):
        raw = np.array([[1, np.nan, 3], [3, np.nan, 3], [np.nan, np.nan, 3]], dtype=np.float32)
        state, fitted = fit_preprocessing(raw, ["a", "b", "c"])
        np.testing.assert_allclose(state["medians"], [2, 0, 3])
        self.assertEqual(state["all_missing_indices"].tolist(), [1])
        self.assertEqual(fitted.shape, (3, 6))
        np.testing.assert_allclose(transform(raw, state), fitted, atol=1e-6)
        before = {k: v.copy() for k,v in state.items()}
        unseen = np.array([[1e6, 9, np.nan]], dtype=np.float32)
        transformed = transform(unseen, state)
        self.assertTrue(np.isfinite(transformed).all())
        for key in state:np.testing.assert_array_equal(before[key], state[key])
        self.assertEqual(transformed[0, 5], 1)  # a newly missing held-out column is represented

    def test_threshold_uses_validation_f1_and_inclusive_boundary(self):
        y = np.array([1, 0, 1, 0])
        scores = np.array([.9, .8, .7, .1])
        curve = threshold_curve(y, scores)
        self.assertEqual(curve["selected_threshold"], .7)
        result = evaluate(y, scores, curve["selected_threshold"])
        self.assertEqual(result["confusion"], {"tn":1,"fp":1,"fn":0,"tp":2})
        self.assertAlmostEqual(result["metrics"]["precision"], 2/3)
        self.assertAlmostEqual(result["metrics"]["recall"], 1)
        self.assertAlmostEqual(result["metrics"]["specificity"], .5)
        self.assertAlmostEqual(result["metrics"]["f1"], .8)
        self.assertAlmostEqual(result["metrics"]["roc_auc"], .75)
        self.assertAlmostEqual(result["metrics"]["average_precision"], 5/6)

    def test_ties_keep_highest_threshold_and_tied_scores_together(self):
        # F1=2/3 with just the first positive or with all four predictions.
        curve = threshold_curve([1,0,0,1],[.9,.8,.7,.6])
        self.assertEqual(curve["selected_threshold"], .9)
        tied = threshold_curve([1,0,1,0],[.8,.8,.2,.1])
        self.assertEqual(tied["threshold"].tolist(), [.8,.2,.1])
        self.assertEqual(tied["tp"].tolist(), [1,2,2])

    def test_missingness_grouping_and_zero_precision_definition(self):
        class Model:
            feature_importances_ = np.array([.2,.3,.1,.4])
        result = grouped_importance(Model(), "decision_tree", ["HR__current","HR__locf24h","missing__HR__current","Age"])
        self.assertEqual(result["grouped"][0]["variable"], "HR")
        self.assertAlmostEqual(result["grouped"][0]["importance"], .6)
        self.assertAlmostEqual(sum(r["importance"] for r in result["grouped"]), 1)
        metrics = evaluate([0,1], [.1,.2], .5)["metrics"]
        self.assertIsNone(metrics["precision"])
        self.assertEqual(metrics["f1"], 0)


if __name__ == "__main__":unittest.main()
