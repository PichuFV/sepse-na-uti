import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extension_alerts import budget_threshold, notifications, persistent_score, score_logit
from extension_matching import component_interval, respiratory_flags
from extension_conditional_ranking import same_time_concordance


class ExtensionsTest(unittest.TestCase):
    def test_cutoff_keeps_tied_negatives_together_and_can_admit_just_a_positive(self):
        y = np.array([0, 0, 1, 0, 1], dtype=bool)
        scores = np.array([.9, .9, .95, .8, .9])
        self.assertEqual(budget_threshold(scores, y, 400), .95)
        capped = np.ones(5, dtype=np.float32)
        self.assertFalse((capped >= budget_threshold(capped, y, 20)).any())

    def test_persistence_restarts_after_time_gap_and_record_boundary(self):
        pid = np.array([1, 1, 1, 2, 2])
        hour = np.array([1, 2, 5, 6, 7])
        score = np.array([.8, .7, .95, .9, .6])
        np.testing.assert_equal(persistent_score(score, pid, hour, 2), [-np.inf,.7,-np.inf,-np.inf,.6])

    def test_notification_spacing_uses_last_emitted_alert_and_resets_by_record(self):
        pid = np.repeat([0, 1], [8, 2])
        t = np.r_[np.arange(1,9), 1, 2]
        np.testing.assert_equal(notifications(np.ones(10), pid, t, .5, 6), [0, 6, 8])

    def test_clipped_logit_handles_exact_float32_endpoints(self):
        self.assertTrue(np.isfinite(score_logit(np.array([0,1], dtype=np.float32))).all())

    def test_pattern_requires_three_adjacent_observed_bins_strictly_above_edge(self):
        windows = np.full((4,12,5), np.nan)
        windows[:, :, 1] = np.repeat([[np.nan,20,20,20],[20,np.nan,20,20],
                                       [19,20,20,19],[20,20,20,np.nan]], 3, axis=1)
        matches, observable = respiratory_flags(windows, 19)
        np.testing.assert_equal(matches, [1,0,0,1])
        np.testing.assert_equal(observable, [1,0,1,1])

    def test_bootstrap_keeps_reused_patient_roles_together(self):
        pairs = [dict(source="A",case_id=c,control_id=k,case_pattern=1,control_pattern=0)
                 for c,k in [("a","b"),("b","c"),("x","y")]]
        result = component_interval(pairs)
        self.assertEqual(result["components"], 2)
        self.assertEqual(result["largest_component_pairs"], 2)
        self.assertEqual(result["interval"], [1.,1.])

    def test_concordance_credits_ties_and_skips_no_comparator_strata(self):
        label = np.array([1, 0, 0, 1], dtype=bool)
        score = np.array([.6, .5, .6, .1])
        parts = same_time_concordance(label, score, [(0,np.arange(3)),(1,np.array([3]))])
        self.assertEqual(parts, [(0, 1, .75)])
