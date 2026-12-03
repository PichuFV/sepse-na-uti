"""Meaningful leakage, cohort-boundary, and immutable split checks."""
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_data import (PHYSIOLOGY, assign_splits, cohort_exclusion, fit_preprocessing,
                          summarize_baseline, write_immutable_manifest)


def patient(identifier="p1", source="A", hours=30, first_positive=None, first_iculos=1):
    return {"patient_id": identifier, "source": source, "hours": hours, "first_iculos": first_iculos,
            "time_valid": True, "label_valid": True, "first_positive_iculos": first_positive,
            "ever_positive": first_positive is not None}


class PreparationTests(unittest.TestCase):
    def test_cohort_boundaries(self):
        self.assertEqual(cohort_exclusion(patient(hours=24)), "no_later_observation")
        self.assertIsNone(cohort_exclusion(patient(hours=25)))
        self.assertEqual(cohort_exclusion(patient(first_positive=24)), "positive_label_by_baseline_end")
        self.assertIsNone(cohort_exclusion(patient(first_positive=25)))
        self.assertEqual(cohort_exclusion(patient(first_iculos=2)), "record_starts_after_icu_hour_one")
        self.assertEqual(cohort_exclusion({**patient(), "time_valid": False}), "invalid_time_or_label")

    def test_future_measurements_cannot_change_baseline(self):
        values = np.ones((30, 41))
        values[:, 39] = np.arange(1, 31)
        values[:, 40] = 0
        values[:24, 7] = np.nan
        baseline = summarize_baseline(values)
        changed = values.copy()
        changed[24:, :34] = 1e12
        changed[24:, 40] = 1
        np.testing.assert_equal(baseline["medians"], summarize_baseline(changed)["medians"])
        self.assertTrue(np.isnan(baseline["medians"][7]))
        self.assertEqual(baseline["observed_counts"][7], 0)
        changed[0, 39] = 2
        with self.assertRaises(ValueError):
            summarize_baseline(changed)

    def test_splits_are_disjoint_stable_and_primary_preserved(self):
        records = [patient(f"{source}{label}{i}", source, first_positive=25 if label else None)
                   for source in ("A", "B") for label in (0, 1) for i in range(15)]
        manifest, strata = assign_splits(records)
        primary_map = {r["patient_id"]: r["split"] for r in manifest}
        extended, _ = assign_splits(records + [patient(f"short{i}", hours=10) for i in range(20)])
        self.assertEqual(primary_map, {r["patient_id"]: r["split"] for r in extended if r["primary_cohort"]})
        self.assertEqual(manifest, assign_splits(list(reversed(records)))[0])
        self.assertTrue(all(r["confirmation"] == 5 for r in strata if r["patients"]))
        discovery = {r["patient_id"] for r in manifest if r["split"] == "discovery"}
        confirmation = {r["patient_id"] for r in manifest if r["split"] == "confirmation"}
        self.assertFalse(discovery & confirmation)
        self.assertEqual(len(discovery | confirmation), len(records))
        with self.assertRaises(ValueError):
            assign_splits(records + records[:1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            self.assertEqual(write_immutable_manifest(path, manifest), write_immutable_manifest(path, manifest))
            with self.assertRaises(RuntimeError):
                write_immutable_manifest(path, [{**manifest[0], "split": "different"}, *manifest[1:]])

    def test_confirmation_values_do_not_affect_preprocessing(self):
        rng = np.random.default_rng(4)
        values = rng.normal(size=(40, 34))
        source = np.array(["A"] * 20 + ["B"] * 20)
        split = np.array(["discovery"] * 10 + ["confirmation"] * 10 + ["discovery"] * 10 + ["confirmation"] * 10)
        discovery = split == "discovery"
        values[:3, 8] = np.nan  # exactly70% A discovery coverage: retained
        values[20:24, 9] = np.nan  #60% B discovery coverage: dropped
        values[discovery, 10] = 3  #zero discovery variance: dropped
        _, fit = fit_preprocessing(values, source, split, np.array(PHYSIOLOGY))
        changed = values.copy()
        changed[~discovery] = 1e9
        _, changed_fit = fit_preprocessing(changed, source, split, np.array(PHYSIOLOGY))
        self.assertEqual(fit, changed_fit)
        self.assertIn(8, fit["selected_indices"])
        self.assertNotIn(9, fit["selected_indices"])
        self.assertNotIn(10, fit["selected_indices"])
        expected = np.quantile(values[discovery, 0], [1/3, 2/3])
        np.testing.assert_allclose(expected, fit["tertile_edges"]["HR"])


if __name__ == "__main__":
    unittest.main()
