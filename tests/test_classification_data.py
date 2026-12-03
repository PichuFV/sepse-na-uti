"""Boundary and leakage tests for the hourly classification dataset."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from classification_data import (FEATURE_NAMES, INDEX, causal_features, load_master,
                                 target_indices, validate_record)


def record(hours=12, first_positive=None, start=1):
    values = np.full((hours, 41), np.nan)
    values[:, INDEX["ICULOS"]] = np.arange(start, start + hours)
    values[:, INDEX["SepsisLabel"]] = 0
    if first_positive is not None:
        values[first_positive:, INDEX["SepsisLabel"]] = 1
    values[:, INDEX["Age"]] = 50
    values[:, INDEX["Gender"]] = 1
    return values


class ClassificationDataTests(unittest.TestCase):
    def test_exact_next_hour_and_six_hour_boundaries(self):
        rows, y, future, distance = target_indices(16, 8)
        np.testing.assert_array_equal(rows, np.arange(8))
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(distance, [-1, -1, 6, 5, 4, 3, 2, 1])
        self.assertTrue((future[y == 0] >= 6).all())

    def test_truncated_positive_resolves_target_but_negative_does_not(self):
        rows, y, future, distance = target_indices(3, 2)
        np.testing.assert_array_equal(rows, [0, 1])
        np.testing.assert_array_equal(y, [1, 1])
        np.testing.assert_array_equal(future, [2, 1])
        np.testing.assert_array_equal(distance, [2, 1])
        self.assertEqual(len(target_indices(3, None)[0]), 0)
        np.testing.assert_array_equal(target_indices(7, None)[0], [0])
        self.assertEqual(len(target_indices(6, None)[0]), 0)

    def test_first_row_positive_and_post_positive_rows_excluded(self):
        self.assertEqual(len(target_indices(12, 0)[0]), 0)
        np.testing.assert_array_equal(target_indices(12, 1)[0], [0])
        self.assertTrue((target_indices(12, 5)[0] < 5).all())

    def test_future_values_and_labels_cannot_change_features(self):
        values = record(12, 10)
        values[:, 0] = np.arange(12) + 70
        values[0, 1] = 98
        original = causal_features(values)
        changed = values.copy()
        changed[6:, :39] = 1e8
        changed[:, INDEX["SepsisLabel"]] = 1
        np.testing.assert_equal(causal_features(changed)[:6], original[:6])
        np.testing.assert_equal(causal_features(values[:6]), original[:6])
        self.assertFalse(any(name in FEATURE_NAMES for name in ["SepsisLabel", "ICULOS", "source", "hours"]))

    def test_locf_recency_and_exact_carry_boundary(self):
        values = record(27)
        values[0, 0] = 80
        values[26, 0] = 99
        features = causal_features(values)
        self.assertEqual(features[24, 34], 80)
        self.assertTrue(np.isnan(features[25, 34]))
        self.assertEqual(features[24, 68], 24)
        self.assertEqual(features[25, 68], 24)
        self.assertEqual(features[26, 34], 99)
        self.assertEqual(features[26, 68], 0)
        self.assertTrue(np.isnan(features[:, 1]).all())
        self.assertTrue(np.isnan(features[:, 35]).all())
        self.assertTrue(np.isnan(features[:, 69]).all())
        self.assertEqual(features[0, 0], 80)
        self.assertTrue(np.isnan(features[1, 0]))

    def test_delayed_start_is_allowed_without_feature_clock_offset(self):
        early = record(10, start=1)
        late = record(10, start=42)
        early[0, 0] = late[0, 0] = 80
        validate_record(late)
        np.testing.assert_equal(causal_features(early), causal_features(late))

    def test_invalid_labels_and_time_fail(self):
        for column, position, value in [(39, 4, 7), (39, 4, np.nan), (40, 4, np.nan), (40, 4, 2)]:
            values = record()
            values[position, column] = value
            with self.assertRaises(ValueError):
                validate_record(values)
        values = record(first_positive=4)
        values[7, 40] = 0
        with self.assertRaises(ValueError):
            validate_record(values)

    def test_current_demographics_do_not_backfill(self):
        values = record(8)
        values[:2, INDEX["Age"]] = np.nan
        features = causal_features(values)
        self.assertTrue(np.isnan(features[:2, 102]).all())
        self.assertEqual(features[2, 102], 50)

    def test_master_split_reused_and_duplicate_patients_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            master = path / "splits.csv"
            audit = path / "audit.csv"
            master.write_text("patient_id,source,ever_positive,primary_cohort,split\np2,B,0,0,confirmation\np1,A,1,0,discovery\n", encoding="utf-8")
            audit.write_text("patient_id,source,hours,first_iculos,last_iculos,first_positive_row,time_valid,label_valid\np1,A,10,1,10,8,True,True\np2,B,10,2,11,,True,True\n", encoding="utf-8")
            loaded = load_master(master, audit)
            self.assertEqual([(r["patient_id"], r["split"]) for r in loaded], [("p1", "discovery"), ("p2", "confirmation")])
            master.write_text(master.read_text() + "p1,A,1,0,confirmation\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_master(master, audit)


if __name__ == "__main__":
    unittest.main()
