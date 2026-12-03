"""Focused tests of rule counts, temporal-independent inputs, and frozen selection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "mine_rules.py"
SPEC = importlib.util.spec_from_file_location("mine_rules", MODULE_PATH)
rules = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rules
SPEC.loader.exec_module(rules)


class RuleTests(unittest.TestCase):
    def test_hand_counted_metrics(self):
        x = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
        y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
        counts = rules.contingency(x, y)
        self.assertEqual(counts, (2, 2, 1, 5))
        result = rules.metrics(counts)
        self.assertEqual(result["n"], 10)
        self.assertEqual(result["antecedent_count"], 4)
        self.assertAlmostEqual(result["support"], 0.2)
        self.assertAlmostEqual(result["confidence"], 0.5)
        self.assertAlmostEqual(result["lift"], 5 / 3)

    def test_missing_medians_generate_no_value_item_and_boundary_ties_are_explicit(self):
        values = np.array([[np.nan], [0.0], [1.0], [2.0], [3.0]])
        _, matrix = rules.value_items(values, ["HR"], [0], {"HR": [1.0, 2.0]})
        np.testing.assert_array_equal(matrix, [[False, False, False], [True, False, False],
                                              [True, False, False], [False, True, False], [False, False, True]])
        _, observation = rules.observation_items(values, ["HR"])
        np.testing.assert_array_equal(observation[:, 0], [True, False, False, False, False])

    def test_apriori_pair_support_and_distinct_variable_constraint(self):
        items = [rules.Item(0, "HR", "lower"), rules.Item(0, "HR", "upper"),
                 rules.Item(1, "Temp", "upper")]
        # Deliberately overlapping same-variable masks test the explicit constraint.
        matrix = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=bool)
        outcome = np.array([1, 1, 1, 0], dtype=bool)
        candidates, _ = rules.mine_candidates(items, matrix, outcome, "physiology", 2)
        self.assertEqual(len(candidates), 5)
        for candidate in candidates:
            self.assertEqual(len(candidate.variable_indices), len(set(candidate.variable_indices)))
        pair = next(rule for rule in candidates if rule.antecedent == "HR=lower AND Temp=upper")
        self.assertEqual(pair.counts, (2, 0, 1, 1))

    def test_pair_redundancy_is_exact_and_no_lift_cutoff(self):
        single_a = rules.Rule("physiology", (0,), "A=upper", (0,), (3, 3, 1, 3))
        single_b = rules.Rule("physiology", (1,), "B=upper", (1,), (2, 2, 2, 4))
        tied_pair = rules.Rule("physiology", (0, 1), "A=upper AND B=upper", (0, 1), (1, 1, 3, 5))
        low_lift = rules.Rule("physiology", (2,), "C=lower", (2,), (1, 4, 3, 2))
        selected, decisions = rules.select_rules([single_a, single_b, tied_pair, low_lift], 10)
        self.assertNotIn(tied_pair, selected)
        self.assertIn(low_lift, selected)
        self.assertEqual(next(row for row in decisions if row["rule_id"] == tied_pair.rule_id)["selection_status"],
                         "redundant_pair")

    def test_bootstrap_determinism_and_joint_prevalence(self):
        first = rules.bootstrap_intervals((20, 30, 10, 40), 300, 17)
        self.assertEqual(first, rules.bootstrap_intervals((20, 30, 10, 40), 300, 17))
        self.assertEqual(first["lift_bootstrap_valid"], 300)
        self.assertLess(first["outcome_prevalence_ci_low"], 0.3)
        self.assertGreater(first["outcome_prevalence_ci_high"], 0.3)
        zero_outcome = rules.bootstrap_intervals((0, 10, 0, 20), 50, 17)
        self.assertIsNone(zero_outcome["lift_ci_low"])
        self.assertEqual(zero_outcome["lift_bootstrap_valid"], 0)

    def test_empty_or_absent_antecedent_is_explicit(self):
        result = rules.metrics((0, 0, 3, 7))
        self.assertEqual(result["support"], 0.0)
        self.assertIsNone(result["confidence"])
        self.assertIsNone(result["lift"])
        self.assertIsNone(rules.metrics((0, 0, 0, 0))["support"])

    def test_support_threshold(self):
        self.assertEqual(rules.minimum_joint_count(3999), 20)
        self.assertEqual(rules.minimum_joint_count(4001), 21)

    def test_no_qualifying_rules_does_not_relax_threshold(self):
        items = [rules.Item(0, "HR", "upper")]
        matrix = np.ones((100, 1), dtype=bool)
        outcome = np.array([1] * 19 + [0] * 81, dtype=bool)
        candidates, summary = rules.mine_candidates(items, matrix, outcome, "physiology", 20)
        chosen, decisions = rules.select_rules(candidates, 10)
        self.assertEqual(candidates, [])
        self.assertEqual(chosen, [])
        self.assertEqual(decisions, [])
        self.assertEqual(summary["qualifying_candidates"], 0)

    def test_complete_case_denominator_and_prevalence_change_together(self):
        # The last three rows lack A. They cannot satisfy the antecedent but
        # belong to the full population, including two later-positive records.
        medians = np.array([[2.0], [2.0], [0.0], [np.nan], [np.nan], [np.nan]])
        _, masks = rules.value_items(medians, ["A"], [0], {"A": [0.5, 1.5]})
        outcome = np.array([1, 0, 0, 1, 1, 0], dtype=bool)
        full = rules.metrics(rules.contingency(masks[:, 2], outcome))
        complete = np.isfinite(medians[:, 0])
        measured = rules.metrics(rules.contingency(masks[complete, 2], outcome[complete]))
        self.assertEqual(full["n"], 6)
        self.assertEqual(measured["n"], 3)
        self.assertEqual(full["confidence"], measured["confidence"])
        self.assertEqual(full["support"], 1 / 6)
        self.assertEqual(measured["support"], 1 / 3)
        self.assertEqual(measured["outcome_count"], 1)
        self.assertEqual(full["lift"], 1.0)
        self.assertEqual(measured["lift"], 1.5)

    def test_confirmation_perturbation_cannot_change_frozen_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.column_stack([np.tile([0.0, 1.0, 2.0], 80), np.tile([2.0, 1.0, 0.0], 80)])
            split = np.array(["discovery"] * 180 + ["confirmation"] * 60)
            outcome = (values[:, 0] == 2).astype(int)
            data = {"medians": values, "observed_counts": np.ones_like(values, dtype=int),
                    "variable_names": np.array(["HR", "Temp"]), "patient_id": np.array([f"p{i}" for i in range(240)]),
                    "source": np.tile(["A", "B"], 120), "split": split, "outcome": outcome}
            metadata = {"selected_indices": [0, 1], "selected_variables": ["HR", "Temp"],
                        "tertile_edges": {"HR": [0.5, 1.5], "Temp": [0.5, 1.5]}}
            prep = root / "preprocessing.json"
            prep.write_text(json.dumps(metadata), encoding="utf-8")
            features = root / "features.npz"
            np.savez(features, **data)
            rules.run(features, prep, root / "first", replicates=20, top_n=10)
            data["medians"][180:] = -999
            data["outcome"][180:] = 1 - data["outcome"][180:]
            np.savez(features, **data)
            rules.run(features, prep, root / "second", replicates=20, top_n=10)
            for filename in ("frozen_selected.csv", "selection_decisions.csv", "discovery_candidates.csv", "discovery.csv"):
                self.assertEqual((root / "first" / filename).read_bytes(), (root / "second" / filename).read_bytes())
            self.assertNotEqual((root / "first" / "confirmation.csv").read_bytes(),
                                (root / "second" / "confirmation.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
