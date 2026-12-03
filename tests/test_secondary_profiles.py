"""Focused checks for isolated secondary profile preparation and modeling."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_data import INDEX
from run_secondary_profiles import observed_summary, extract_baseline
from secondary_models import fit_preprocessing, transform_preprocessing, outcome_description, choose_candidate, run_variant


class SecondaryProfilesTests(unittest.TestCase):
    def test_observed_time_slope_ignores_gaps_and_has_three_point_minimum(self):
        result = observed_summary([1, 2, 4, 10], [3, np.nan, 9, 21])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["slope_per_hour"], 2)
        self.assertEqual(result["slope_intercept"], 1)
        self.assertEqual(result["iqr"], 9)
        self.assertTrue(np.isnan(observed_summary([1, 2], [5, 6])["iqr"]))
        self.assertTrue(np.isnan(observed_summary([1, 1, 2], [3, 4, 5])["slope_per_hour"]))

    def test_baseline_accepts_exact24_and_ignores_future_values(self):
        values = np.full((25, 41), np.nan)
        values[:, INDEX["ICULOS"]] = np.arange(1, 26)
        values[:, INDEX["SepsisLabel"]] = 0
        values[:24, INDEX["HR"]] = np.arange(24)
        expected = extract_baseline(values[:24])
        values[24] = 1e99
        actual = extract_baseline(values)
        for key in ("medians", "extra", "observed_counts"):
            np.testing.assert_allclose(actual[key], expected[key], equal_nan=True)
        self.assertTrue(np.isnan(expected["medians"][INDEX["Temp"]]))
        self.assertEqual(expected["observed_counts"][INDEX["Temp"]], 0)

    def test_baseline_time_and_label_boundaries(self):
        values = np.zeros((24, 41))
        values[:, INDEX["ICULOS"]] = np.arange(1, 25)
        for alteration in ("short", "delayed", "duplicate", "positive24"):
            changed = values.copy()
            if alteration == "short":
                changed = changed[:23]
            elif alteration == "delayed":
                changed[:, INDEX["ICULOS"]] += 1
            elif alteration == "duplicate":
                changed[8, INDEX["ICULOS"]] = 8
            else:
                changed[23, INDEX["SepsisLabel"]] = 1
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                extract_baseline(changed)

    def test_coverage_requires_each_source_and_includes_exact70(self):
        raw = np.column_stack((np.arange(40, dtype=float), np.arange(40, dtype=float), np.ones(40)))
        raw[14:20, 0] = np.nan
        raw[34:40, 0] = np.nan
        raw[33:40, 1] = np.nan
        prep, _ = fit_preprocessing(raw, np.array(["A"] * 20 + ["B"] * 20), ["exact70", "pooled_only", "constant"])
        self.assertEqual(prep["selected_variables"], ["exact70"])
        self.assertEqual(prep["dropped_zero_variance_variables"], ["constant"])

    def test_confirmation_perturbation_cannot_change_fitted_parameters(self):
        rng = np.random.default_rng(1)
        raw = rng.normal(size=(80, 4))
        discovery = np.arange(80) < 40
        sources = np.array(["A", "B"] * 40)
        original, x = fit_preprocessing(raw[discovery], sources[discovery], ["a", "b", "c", "d"])
        raw[~discovery] = 1e19
        perturbed, y = fit_preprocessing(raw[discovery], sources[discovery], ["a", "b", "c", "d"])
        self.assertEqual(original, perturbed)
        np.testing.assert_array_equal(x, y)
        self.assertTrue((transform_preprocessing(raw[~discovery], original) > 1e15).all())

    def test_unknown_outcome_is_excluded_from_fraction(self):
        row = outcome_description([0, 1, np.nan, np.nan], np.random.default_rng(42), 20)
        self.assertEqual(row["positive_fraction_among_known"], .5)
        self.assertEqual(row["known_outcome_patients"], 2)
        self.assertEqual(row["unknown_outcome_patients"], 2)
        self.assertIsNone(outcome_description([np.nan])["positive_fraction_among_known"])

    def test_predeclared_rank_tie_selects_smaller_k(self):
        chosen, _ = choose_candidate([{"k": k, "silhouette": .1, "stability_median_ari": .9,
                                       "smallest_cluster_fraction": .4} for k in (3, 2)])
        self.assertEqual(chosen, 2)

    def test_full_engine_cache_reproduces_assignments_and_unknowns(self):
        rng = np.random.default_rng(4)
        data = {"patient_id": np.array([f"p{i:03}" for i in range(80)]),
                "source": np.array(["A", "B"] * 40),
                "split": np.array(["discovery"] * 60 + ["confirmation"] * 20),
                "features": rng.normal(size=(80, 4)), "feature_names": np.array(["a", "b", "c", "d"]),
                "outcome": np.array([0., 1., np.nan, 0.] * 20)}
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            out, cache = Path(td) / "out", Path(td) / "cache"
            kwargs = {"k_values": (2, 3), "n_init": 2, "stability_replicates": 2, "bootstrap_replicates": 20}
            first = run_variant("synthetic", data, out, cache, **kwargs)
            assignments = (out / "assignments.csv").read_bytes()
            second = run_variant("synthetic", data, out, cache, **kwargs)
            self.assertEqual(first, second)
            self.assertEqual(assignments, (out / "assignments.csv").read_bytes())
            self.assertEqual(first["outcomes"]["unknown_outcome_patients"], 20)
            checks = json.loads((out / "checks.json").read_text())
            self.assertTrue(checks["profile_denominators_reconcile"])
            self.assertEqual(checks["stability_rows"], 4)


if __name__ == "__main__":
    unittest.main()
