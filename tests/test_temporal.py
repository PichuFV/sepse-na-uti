"""Boundary and independence checks for temporal mining."""

import unittest
from collections import Counter, defaultdict

import numpy as np

from scripts.mine_temporal import (
    Patient, VARIABLES, bin_medians, count_patterns, discretize, enumerate_patterns,
    extract_window, forward_fill_limited, match_cases, missingness_class,
    select_patterns, validate_edges,
)


class TemporalTests(unittest.TestCase):
    def record(self):
        data = np.ones((15, 7))
        data[:, 5] = np.arange(1, 16)
        data[:, 6] = 0
        data[12:, 6] = 1
        data[12:, :5] = 9999
        return data

    def test_window_excludes_reference_and_future(self):
        result = extract_window(self.record(), 13, "case")
        self.assertEqual(result.shape, (12, 5))
        np.testing.assert_array_equal(result, np.ones((12, 5)))

    def test_missing_and_gapped_hours_are_not_filled(self):
        data = self.record()
        data[0, 0] = np.nan
        result = extract_window(data, 13, "case")
        self.assertTrue(np.isnan(result[0, 0]))
        with self.assertRaises(ValueError):
            extract_window(np.delete(data, 5, axis=0), 13, "case")

    def test_control_reference_must_be_negative(self):
        with self.assertRaises(ValueError):
            extract_window(self.record(), 13, "control")

    def test_forward_fill_stops_two_hours_after_observation(self):
        data = np.full((7, 5), np.nan)
        data[1, 0] = 10
        data[6, 0] = 20
        filled = forward_fill_limited(data)
        self.assertTrue(np.isnan(filled[0, 0]))
        np.testing.assert_array_equal(filled[1:4, 0], [10, 10, 10])
        self.assertTrue(np.isnan(filled[4:6, 0]).all())
        self.assertTrue(np.isnan(data[2, 0]))

    def test_matching_never_reuses_controls_and_preserves_split(self):
        patients = [Patient(f"case{i}", "A", "discovery", 1, 22, 20, 20) for i in range(2)]
        patients += [Patient("control", "A", "discovery", 1, 22, None, None),
                     Patient("wrong_split", "A", "confirmation", 1, 22, None, None),
                     Patient("wrong_source", "B", "discovery", 1, 22, None, None)]
        pairs, logs = match_cases(patients)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["control_id"], "control")
        self.assertEqual(sum(r["reason"] == "no_unused_eligible_control" for r in logs), 1)

    def test_later_positive_control_is_allowed(self):
        patients = [Patient("early", "A", "discovery", 1, 25, 20, 20),
                    Patient("later", "A", "discovery", 1, 35, 30, 30)]
        pairs, _ = match_cases(patients)
        self.assertEqual(pairs[0]["control_id"], "later")
        self.assertTrue(pairs[0]["control_later_positive"])

    def test_delayed_start_uses_actual_icu_hours(self):
        patients = [Patient("case", "A", "discovery", 10, 30, 22, 13),
                    Patient("control", "A", "discovery", 10, 30, None, None)]
        pairs, _ = match_cases(patients)
        self.assertEqual(pairs[0]["window_start"], 10)
        self.assertEqual(pairs[0]["window_end"], 21)

    def test_edges_are_frozen_and_boundary_semantics_explicit(self):
        edges = validate_edges({v: [10, 20] for v in VARIABLES})
        original = edges.copy()
        data = np.array([[[10, 20, 21, np.nan, 9]], [[100, 200, 0, 15, 20]]])
        states = discretize(data, edges)
        np.testing.assert_array_equal(states[0, 0], [0, 1, 2, 3, 0])
        np.testing.assert_array_equal(edges, original)

    def test_consecutive_sequences_cannot_skip_middle_bin(self):
        states = np.zeros((3, 5), dtype=np.uint8)
        states[1] = 1
        states[2] = 2
        patterns = enumerate_patterns(states)
        self.assertIn((0, 1), patterns)
        self.assertIn((1, 2), patterns)
        self.assertNotIn((0, 2), patterns)
        self.assertIn((0, 1, 2), patterns)

    def test_patient_support_is_deduplicated(self):
        states = np.zeros((1, 4, 5), dtype=np.uint8)
        metadata = [{"split": "discovery", "role": "case", "source": "A", "patient_id": "p1"}]
        counts, denominators = count_patterns(states, metadata)
        self.assertEqual(counts[("discovery", "case", "all")][(0, 0)], 1)
        self.assertEqual(denominators[("discovery", "case", "all")], 1)
        with self.assertRaises(ValueError):
            count_patterns(np.repeat(states, 2, axis=0), metadata * 2)

    def test_selection_never_uses_confirmation_counts(self):
        counts = defaultdict(Counter)
        denom = Counter({("discovery", "case", "all"): 100, ("discovery", "control", "all"): 100})
        counts[("discovery", "case", "all")] = Counter({(0, 0): 40, (1, 1): 30, (3, 3): 60})
        counts[("discovery", "control", "all")] = Counter({(0, 0): 10, (1, 1): 20, (3, 3): 10})
        before = select_patterns(counts, denom)
        counts[("confirmation", "case", "all")] = Counter({(1, 1): 999999})
        after = select_patterns(counts, denom)
        self.assertEqual(before, after)
        self.assertEqual(before[1], [(0, 0), (1, 1)])
        self.assertEqual(before[2], [(3, 3)])
        self.assertEqual(before[3], 20)

    def test_unknown_events_are_separate_from_physiology(self):
        self.assertEqual(missingness_class((0, 4)), "fully_observed")
        self.assertEqual(missingness_class((0, 7)), "mixed_unknown")
        self.assertEqual(missingness_class((3, 7)), "all_unknown")

    def test_bins_use_observed_medians(self):
        values = np.full((1, 12, 5), np.nan)
        values[0, :3, 0] = [1, np.nan, 9]
        medians = bin_medians(values)
        self.assertEqual(medians[0, 0, 0], 5)
        self.assertTrue(np.isnan(medians[0, 1:, 0]).all())


if __name__ == "__main__":
    unittest.main()
