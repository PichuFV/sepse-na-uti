"""Boundary and leakage checks for the planned48-hour sensitivity."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_secondary_48h import horizon_exclusion, horizon_outcome, subset_primary_features
from prepare_data import fit_preprocessing, summarize_baseline
from audit_data import INDEX


def record(pid="p1", first=None, hours=48, start=1, source="A"):
    return {"patient_id": pid, "source": source, "time_valid": True, "label_valid": True,
            "first_iculos": start, "hours": hours, "first_positive_iculos": first,
            "ever_positive": first is not None}


class Horizon48Tests(unittest.TestCase):
    def test_observation_and_baseline_boundaries(self):
        self.assertEqual(horizon_exclusion(record(hours=47)), "fewer_than_48_recorded_hours")
        self.assertIsNone(horizon_exclusion(record(hours=48)))
        self.assertEqual(horizon_exclusion(record(start=2)), "record_starts_after_icu_hour_one")
        self.assertEqual(horizon_exclusion(record(first=24)), "positive_label_by_hour_24")
        # No explicit39-hour label cutoff: its absence is an observed data pattern.
        self.assertIsNone(horizon_exclusion(record(first=25)))

    def test_endpoint_is_inclusive_25_to_48_and_later_positive_is_negative(self):
        self.assertEqual(horizon_outcome(record(first=24)), 0)
        self.assertEqual(horizon_outcome(record(first=25)), 1)
        self.assertEqual(horizon_outcome(record(first=48)), 1)
        self.assertEqual(horizon_outcome(record(first=49, hours=60)), 0)
        self.assertEqual(horizon_outcome(record(first=None)), 0)

    def test_split_and_raw_medians_are_preserved_while_outcome_changes(self):
        records = [record("p1", first=49, hours=60), record("p2", first=48, source="B"), record("p3", hours=47)]
        primary = {"patient_id": np.array(["p1", "p2", "p3"]), "source": np.array(["A", "B", "A"]),
                   "split": np.array(["confirmation", "discovery", "discovery"]), "outcome": np.array([1, 1, 0]),
                   "medians": np.array([[1., np.nan], [2., 3.], [8., 9.]]),
                   "variable_names": np.array(["HR", "Temp"])}
        membership = dict(zip(primary["patient_id"], primary["split"]))
        result, _, positions = subset_primary_features(primary, records, membership)
        np.testing.assert_array_equal(result["outcome"], [0, 1])
        np.testing.assert_array_equal(result["primary_observed_outcome"], [1, 1])
        np.testing.assert_array_equal(result["split"], ["confirmation", "discovery"])
        np.testing.assert_array_equal(result["medians"], primary["medians"][positions])
        np.testing.assert_array_equal(primary["outcome"], [1, 1, 0])
        membership["p1"] = "discovery"
        with self.assertRaisesRegex(ValueError, "Global split mismatch"):
            subset_primary_features(primary, records, membership)

    def test_post_baseline_measurements_cannot_change_features(self):
        values = np.full((60, 41), np.nan)
        values[:, INDEX["ICULOS"]] = np.arange(1, 61)
        values[:, INDEX["SepsisLabel"]] = 0
        values[:24, INDEX["HR"]] = np.arange(24) + 60
        before = summarize_baseline(values)
        values[24:, :34] = 1e12
        values[48:, INDEX["SepsisLabel"]] = 1
        after = summarize_baseline(values)
        np.testing.assert_array_equal(before["medians"], after["medians"])
        np.testing.assert_array_equal(before["observed_counts"], after["observed_counts"])

    def test_confirmation_perturbation_does_not_change_preparation(self):
        names = np.array(["HR", "Resp", "MAP", "Temp", "O2Sat"])
        values = np.arange(100, dtype=float).reshape(20, 5)
        sources = np.array(["A", "B"] * 10)
        split = np.array(["discovery"] * 14 + ["confirmation"] * 6)
        _, before = fit_preprocessing(values, sources, split, names)
        values[14:] = np.nan
        _, after = fit_preprocessing(values, sources, split, names)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
