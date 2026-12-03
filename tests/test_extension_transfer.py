"""Focused tests for source-transfer feature partitions and operating points."""
import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extension_transfer import feature_view, fit_preprocessing, transform, choose_threshold

NAMES = [f"x{i}" for i in range(104)]


class TransferTests(unittest.TestCase):
    def test_observation_is_invariant_to_value_magnitude(self):
        x = np.arange(5 * 104, dtype=np.float32).reshape(5, 104)
        x[1, 4] = np.nan
        original, names = feature_view(x, NAMES, "observation")
        changed = x.copy(); changed[:, :68] *= 100
        changed[:, 102:] = -100
        np.testing.assert_equal(feature_view(changed, NAMES, "observation")[0], original)
        self.assertEqual(original.shape[1], 136)
        self.assertEqual(len(names), 136)

    def test_features_are_partitioned_and_demographics_excluded(self):
        x = np.ones((5, 104), dtype=np.float32)
        x[0, 2] = np.nan
        values, _ = feature_view(x, NAMES, "values")
        observation, _ = feature_view(x, NAMES, "observation")
        combined, _ = feature_view(x, NAMES, "combined")
        np.testing.assert_equal(np.column_stack((values, observation)), combined)
        self.assertEqual(values.shape[1], 68)
        self.assertEqual(combined.shape[1], 204)

    def test_fit_transform_agree_and_target_values_do_not_change_state(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(20, 104)).astype(np.float32)
        x[::3, ::4] = np.nan
        for variant in ("values", "observation", "combined"):
            state, trained = fit_preprocessing(x, NAMES, variant)
            snapshot = {k:v.copy() for k,v in state.items()}
            np.testing.assert_equal(trained, transform(x, NAMES, state))
            transform(np.full_like(x, 1e6), NAMES, state)
            for name in snapshot:
                np.testing.assert_equal(snapshot[name], state[name])

    def test_threshold_ties_are_not_split(self):
        selected = choose_threshold([1, 0], [.9, .9], budget=0)
        self.assertGreater(selected["threshold"], .9)
        self.assertEqual(selected["false_positive_hours"], 0)

    def test_threshold_matches_brute_force_budget(self):
        y = np.array([1, 0, 1, 0, 1, 0, 0], dtype=np.uint8)
        score = np.array([.9, .8, .7, .7, .5, .2, .1])
        for budget in (0, 250, 500, 1000):
            found = choose_threshold(y, score, budget)
            candidates = [np.nextafter(score.max(), np.inf), *sorted(set(score), reverse=True)]
            admissible = [t for t in candidates if ((score >= t) & (y == 0)).sum() <= int(budget * (y == 0).sum() / 1000)]
            expected = max(admissible, key=lambda t: (int(((score >= t) & (y == 1)).sum()), t))
            self.assertEqual(found["threshold"], expected)


if __name__ == "__main__":
    unittest.main()
