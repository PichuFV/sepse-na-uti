"""Mine and confirm descriptive patient-level rules without imputed value items.

Run from the project root: python scripts/mine_rules.py
Requires only NumPy and the standard library. Discovery determines every rule
selection. Confirmation evaluates the frozen selection without filtering it.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
from typing import Sequence

import numpy as np


BIN_NAMES = ("lower", "middle", "upper")
METRICS = ("support", "confidence", "lift", "outcome_prevalence")


@dataclass(frozen=True)
class Item:
    variable_index: int
    variable: str
    state: str

    @property
    def label(self) -> str:
        return f"{self.variable}={self.state}"


@dataclass(frozen=True)
class Rule:
    family: str
    item_indices: tuple[int, ...]
    antecedent: str
    variable_indices: tuple[int, ...]
    counts: tuple[int, int, int, int]

    @property
    def rule_id(self) -> str:
        return hashlib.sha256(f"{self.family}:{self.antecedent}".encode()).hexdigest()[:16]


def value_items(medians: np.ndarray, names: Sequence[str], selected: Sequence[int],
                edges: dict[str, Sequence[float]]) -> tuple[list[Item], np.ndarray]:
    """Use raw observed medians; a missing value belongs to no value bin."""
    items, masks = [], []
    for index in selected:
        name = str(names[index])
        cutpoints = np.asarray(edges[name], dtype=float)
        if cutpoints.shape != (2,) or not np.isfinite(cutpoints).all() or cutpoints[0] > cutpoints[1]:
            raise ValueError(f"Invalid discovery tertile boundaries for {name}: {cutpoints}")
        values = medians[:, index]
        observed = np.isfinite(values)
        bins = np.searchsorted(cutpoints, values, side="left")
        for number, state in enumerate(BIN_NAMES):
            items.append(Item(int(index), name, state))
            masks.append(observed & (bins == number))
    matrix = np.column_stack(masks) if masks else np.empty((len(medians), 0), dtype=bool)
    return items, matrix


def observation_items(medians: np.ndarray, names: Sequence[str]) -> tuple[list[Item], np.ndarray]:
    """Keep observation-practice rules separate from physiological value rules."""
    items, masks = [], []
    for index, name in enumerate(names):
        observed = np.isfinite(medians[:, index])
        for state, mask in (("missing", ~observed), ("observed", observed)):
            items.append(Item(index, str(name), state))
            masks.append(mask)
    return items, np.column_stack(masks)


def contingency(antecedent: np.ndarray, outcome: np.ndarray) -> tuple[int, int, int, int]:
    """Return X&Y, X&!Y, !X&Y, !X&!Y in a fixed, documented order."""
    x, y = np.asarray(antecedent, dtype=bool), np.asarray(outcome, dtype=bool)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Antecedent and outcome must be equally sized one-dimensional arrays")
    joint = int(np.count_nonzero(x & y))
    nx, ny, n = int(x.sum()), int(y.sum()), len(x)
    return joint, nx - joint, ny - joint, n - nx - ny + joint


def metrics(counts: Sequence[int]) -> dict:
    a, b, c, d = map(int, counts)
    if min(a, b, c, d) < 0:
        raise ValueError("Contingency counts cannot be negative")
    n, nx, ny = a + b + c + d, a + b, a + c
    confidence = a / nx if nx else None
    prevalence = ny / n if n else None
    return {
        "n": n, "antecedent_count": nx, "joint_count": a, "outcome_count": ny,
        "antecedent_negative_count": b, "nonantecedent_positive_count": c,
        "nonantecedent_negative_count": d,
        "support": a / n if n else None, "confidence": confidence,
        "lift": confidence / prevalence if confidence is not None and prevalence else None,
        "outcome_prevalence": prevalence,
    }


def bootstrap_intervals(counts: Sequence[int], replicates: int, seed: int) -> dict:
    """Multinomial resampling is equivalent to an iid patient bootstrap here.

    Each replicate jointly resamples the four X/Y cells. Thus confidence and lift
    use the SAME resampled antecedent, joint count, and outcome prevalence.
    """
    cells = np.asarray(counts, dtype=np.int64)
    n = int(cells.sum())
    result = {"bootstrap_replicates": replicates}
    if replicates < 1:
        raise ValueError("At least one bootstrap replicate is required")
    if n == 0:
        for key in METRICS:
            result.update({f"{key}_ci_low": None, f"{key}_ci_high": None,
                           f"{key}_bootstrap_valid": 0})
        return result
    draws = np.random.default_rng(seed).multinomial(n, cells / n, size=replicates)
    a, b, c, _ = draws.T
    nx, ny = a + b, a + c
    confidence = np.divide(a, nx, out=np.full(replicates, np.nan), where=nx > 0)
    prevalence = ny / n
    lift = np.divide(confidence, prevalence, out=np.full(replicates, np.nan), where=ny > 0)
    for key, values in {"support": a / n, "confidence": confidence,
                        "lift": lift, "outcome_prevalence": prevalence}.items():
        finite = values[np.isfinite(values)]
        low, high = np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else (None, None)
        result.update({f"{key}_ci_low": low, f"{key}_ci_high": high,
                       f"{key}_bootstrap_valid": len(finite)})
    return result


def minimum_joint_count(n: int) -> int:
    return max(20, math.ceil(0.005 * n))


def mine_candidates(items: Sequence[Item], masks: np.ndarray, outcome: np.ndarray,
                    family: str, minimum_joint: int) -> tuple[list[Rule], dict]:
    """Apriori constrained to consequent Y and at most two distinct-variable items.

    A qualifying pair X1&X2&Y requires both X1&Y and X2&Y to meet support,
    so singleton joint support safely prunes the pair search.
    """
    if masks.shape != (len(outcome), len(items)):
        raise ValueError("Item matrix shape does not match outcome and item definitions")
    if minimum_joint < 1:
        raise ValueError("Minimum joint count must be positive")
    candidates, eligible = [], []

    def add(indices: tuple[int, ...], mask: np.ndarray) -> bool:
        counts = contingency(mask, outcome)
        if counts[0] < minimum_joint:
            return False
        ordered = tuple(sorted(indices, key=lambda i: items[i].label))
        candidates.append(Rule(family, ordered, " AND ".join(items[i].label for i in ordered),
                               tuple(items[i].variable_index for i in ordered), counts))
        return True

    for index in range(len(items)):
        if add((index,), masks[:, index]):
            eligible.append(index)
    pair_tests = 0
    for left, right in itertools.combinations(eligible, 2):
        if items[left].variable_index == items[right].variable_index:
            continue
        pair_tests += 1
        add((left, right), masks[:, left] & masks[:, right])
    candidates.sort(key=lambda rule: (len(rule.item_indices), rule.antecedent))
    return candidates, {
        "items_tested": len(items), "qualifying_singletons": len(eligible),
        "pairs_tested_after_apriori_pruning": pair_tests,
        "qualifying_pairs": sum(len(rule.item_indices) == 2 for rule in candidates),
        "qualifying_candidates": len(candidates),
    }


def select_rules(candidates: Sequence[Rule], top_n: int) -> tuple[list[Rule], list[dict]]:
    """Remove pairs that fail to improve on either subset, then freeze a ranking."""
    singletons = {rule.item_indices[0]: rule for rule in candidates if len(rule.item_indices) == 1}
    redundant, retained = {}, []
    for rule in candidates:
        reasons = []
        if len(rule.item_indices) == 2:
            pair_joint, pair_negative, _, _ = rule.counts
            pair_n = pair_joint + pair_negative
            for index in rule.item_indices:
                subset = singletons[index]
                subset_joint, subset_negative, _, _ = subset.counts
                # Integer cross-products preserve exact comparison, including ties.
                if pair_joint * (subset_joint + subset_negative) <= subset_joint * pair_n:
                    reasons.append(subset.antecedent)
        if reasons:
            redundant[rule.rule_id] = reasons
        else:
            retained.append(rule)
    # All mined rules have positive outcome and antecedent counts.
    retained.sort(key=lambda rule: (-metrics(rule.counts)["lift"], -rule.counts[0], rule.antecedent))
    selected = retained[:top_n]
    ranks = {rule.rule_id: rank for rank, rule in enumerate(selected, start=1)}
    decisions = []
    for rule in candidates:
        if rule.rule_id in redundant:
            status, reason = "redundant_pair", "Confidence did not exceed subset(s): " + "; ".join(redundant[rule.rule_id])
        elif rule.rule_id in ranks:
            status, reason = "selected", "Selected by discovery lift, joint count, then antecedent name"
        else:
            status, reason = "not_in_top_n", "Nonredundant but outside the frozen top-N discovery ranking"
        decisions.append({"family": rule.family, "rule_id": rule.rule_id, "antecedent": rule.antecedent,
                          "selection_status": status, "selection_rank": ranks.get(rule.rule_id),
                          "selection_reason": reason})
    return selected, decisions


def rule_mask(rule: Rule, masks: np.ndarray) -> np.ndarray:
    return masks[:, rule.item_indices].all(axis=1)


def stable_seed(seed: int, *labels: str) -> int:
    payload = json.dumps([seed, *labels], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def evaluate(rule: Rule, masks: np.ndarray, outcome: np.ndarray, subset: np.ndarray,
             split: str, source: str, scope: str, replicates: int, seed: int) -> dict:
    counts = contingency(rule_mask(rule, masks)[subset], outcome[subset])
    row = {"family": rule.family, "rule_id": rule.rule_id, "antecedent": rule.antecedent,
           "consequent": "later_observed_positive", "antecedent_items": len(rule.item_indices),
           "split": split, "source": source, "scope": scope, **metrics(counts)}
    row.update(bootstrap_intervals(counts, replicates,
                                  stable_seed(seed, rule.rule_id, split, source, scope)))
    return row


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], empty_fields: Sequence[str] = ()) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row)) or list(empty_fields)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(features_path: Path, preprocessing_path: Path, output_dir: Path,
        replicates: int = 1000, seed: int = 42, top_n: int = 10) -> dict:
    if top_n < 1 or replicates < 1:
        raise ValueError("top_n and bootstrap replicate count must be positive")
    with np.load(features_path, allow_pickle=False) as data:
        medians = np.asarray(data["medians"], dtype=float)
        names = data["variable_names"].astype(str).tolist()
        patient_ids, sources = data["patient_id"].astype(str), data["source"].astype(str)
        outcome, split = data["outcome"].copy(), data["split"].astype(str)
        observed_counts = data["observed_counts"].copy()
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    selected = [int(value) for value in preprocessing["selected_indices"]]
    selected_names = preprocessing["selected_variables"]
    edges = preprocessing["tertile_edges"]
    n = len(outcome)
    if medians.shape != (n, len(names)) or observed_counts.shape != medians.shape:
        raise ValueError("Invalid feature-table dimensions")
    if len(patient_ids) != n or len(sources) != n or len(split) != n:
        raise ValueError("Patient metadata dimensions do not match feature rows")
    if len(set(zip(sources.tolist(), patient_ids.tolist()))) != n:
        raise ValueError("Each source/patient identifier must occur exactly once")
    if not np.isin(outcome, [0, 1]).all() or not np.isin(split, ["discovery", "confirmation"]).all():
        raise ValueError("Outcome must be binary and every row must have a known split")
    if not np.isin(sources, ["A", "B"]).all():
        raise ValueError("Expected source labels A and B")
    if np.isinf(medians).any() or (observed_counts < 0).any():
        raise ValueError("Invalid median or observation count")
    if not np.array_equal(np.isfinite(medians), observed_counts > 0):
        raise ValueError("Observed-value medians and measurement counts disagree")
    if [names[index] for index in selected] != selected_names or len(set(selected)) != len(selected):
        raise ValueError("Selected feature names/indices are not aligned")
    discovery = split == "discovery"
    if not discovery.any():
        raise ValueError("No discovery patients available")
    threshold = minimum_joint_count(int(discovery.sum()))
    outcome = outcome.astype(bool)
    families = {
        "physiology": value_items(medians, names, selected, edges),
        "observation_process": observation_items(medians, names),
    }
    all_candidates, all_decisions, frozen_rows, evaluations, item_rows, family_summary = [], [], [], [], [], {}
    output_dir.mkdir(parents=True, exist_ok=True)

    # Freeze BOTH branches before any confirmation outcome evaluation.
    frozen = {}
    for family, (items, masks) in families.items():
        candidates, search_summary = mine_candidates(items, masks[discovery], outcome[discovery], family, threshold)
        chosen, decisions = select_rules(candidates, top_n)
        frozen[family] = chosen
        by_id = {row["rule_id"]: row for row in decisions}
        for rule in candidates:
            all_candidates.append({**by_id[rule.rule_id], "antecedent_items": len(rule.item_indices),
                                   "consequent": "later_observed_positive", **metrics(rule.counts)})
        all_decisions.extend(decisions)
        for rank, rule in enumerate(chosen, start=1):
            frozen_rows.append({"family": family, "rule_id": rule.rule_id, "selection_rank": rank,
                                "antecedent": rule.antecedent, "consequent": "later_observed_positive",
                                "antecedent_items": len(rule.item_indices), **metrics(rule.counts)})
        for index, item in enumerate(items):
            item_rows.append({"family": family, "item": item.label, "variable": item.variable,
                              "state": item.state, "discovery_count": int(masks[discovery, index].sum()),
                              "discovery_positive_count": int((masks[discovery, index] & outcome[discovery]).sum())})
        family_summary[family] = {**search_summary, "selected": len(chosen),
                                 "redundant_pairs_removed": sum(row["selection_status"] == "redundant_pair" for row in decisions),
                                 "no_qualifying_rules": not bool(candidates)}
    write_csv(output_dir / "frozen_selected.csv", frozen_rows, ["family", "rule_id", "selection_rank", "antecedent"])
    frozen_hash = sha256_file(output_dir / "frozen_selected.csv")

    for family, (_, masks) in families.items():
        for rule in frozen[family]:
            complete = np.isfinite(medians[:, rule.variable_indices]).all(axis=1)
            for split_name in ("discovery", "confirmation"):
                for source in ("all", "A", "B"):
                    subset = (split == split_name) & ((sources == source) if source != "all" else True)
                    evaluations.append(evaluate(rule, masks, outcome, subset, split_name, source,
                                                "all_patients", replicates, seed))
                    if family == "physiology":
                        evaluations.append(evaluate(rule, masks, outcome, subset & complete, split_name, source,
                                                    "antecedent_complete_case", replicates, seed))
    evaluation_fields = ["family", "rule_id", "antecedent", "split", "source", "scope", "n", *METRICS]
    write_csv(output_dir / "discovery_candidates.csv", all_candidates, ["family", "rule_id", "antecedent", "selection_status"])
    write_csv(output_dir / "selection_decisions.csv", all_decisions, ["family", "rule_id", "antecedent", "selection_status"])
    write_csv(output_dir / "item_counts.csv", item_rows)
    write_csv(output_dir / "evaluations.csv", evaluations, evaluation_fields)
    for split_name in ("discovery", "confirmation"):
        write_csv(output_dir / f"{split_name}.csv", [row for row in evaluations if row["split"] == split_name
                  and row["source"] == "all" and row["scope"] == "all_patients"], evaluation_fields)
    write_csv(output_dir / "source_estimates.csv", [row for row in evaluations if row["source"] != "all"
              and row["scope"] == "all_patients"], evaluation_fields)
    write_csv(output_dir / "complete_case_estimates.csv", [row for row in evaluations
              if row["scope"] == "antecedent_complete_case"], evaluation_fields)
    cohort_counts = []
    for split_name in ("discovery", "confirmation"):
        for source in ("all", "A", "B"):
            subset = (split == split_name) & ((sources == source) if source != "all" else True)
            cohort_counts.append({"split": split_name, "source": source, "patients": int(subset.sum()),
                                  "positive": int(outcome[subset].sum())})
    summary = {
        "method": "Apriori with a fixed positive consequent and at most two distinct-variable antecedent items",
        "cohort": "First ICU day baseline, at least one later recorded hour, no positive label by hour 24",
        "outcome": "Positive label observed later in the available record; unequal follow-up, not fixed-horizon risk",
        "cohort_counts": cohort_counts, "minimum_discovery_joint_count": threshold,
        "minimum_support_formula": "max(20, ceil(0.005 * discovery_N))",
        "selected_physiological_variables": selected_names,
        "tertile_edges": {name: edges[name] for name in selected_names},
        "tertile_boundary_rule": "lower: x <= q1; middle: q1 < x <= q2; upper: x > q2; ties may leave a bin empty",
        "missing_values": "Missing raw medians produce no physiological value item; no imputed item is used",
        "observation_process_variables": names,
        "observation_process_items": "missing or observed for each of all physiological variables, in a separate search",
        "selection": {"top_n_per_family": top_n,
                      "redundancy_filter": "Remove a pair when its discovery confidence is no greater than either singleton subset",
                      "ranking": ["discovery lift descending", "discovery joint count descending", "antecedent name ascending"],
                      "minimum_lift": None, "confirmation_filters": None,
                      "frozen_selection_sha256": frozen_hash},
        "bootstrap": {"replicates": replicates, "seed": seed, "interval": "95% percentile",
                      "method": "Multinomial resampling of four joint antecedent/outcome cells, equivalent to iid patient bootstrap",
                      "undefined_draws": "Omit undefined confidence/lift draws and report valid draw counts",
                      "scope": "Intervals condition on frozen item boundaries and selection; discovery intervals do not adjust for the rule search"},
        "complete_case_definition": "Restrict denominator and outcome prevalence to patients with all antecedent variables observed",
        "families": family_summary,
        "limitations": ["Observed-record associations depend on follow-up and measurement availability",
                        "Confirmation is internal to the public A/B data, not an unseen-hospital validation",
                        "Multiple discovery rules are screened; these are descriptive estimates, not multiplicity-adjusted hypothesis tests",
                        "No relaxed support threshold is used when rules do not qualify"],
        "inputs": {"features": {"path": str(features_path), "sha256": sha256_file(features_path)},
                   "preprocessing": {"path": str(preprocessing_path), "sha256": sha256_file(preprocessing_path)}},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    # Preserve audit provenance when the preparation metadata exposes it.
    for key in ("source_manifest_sha256", "source_manifest_hash", "audit_source_manifest_sha256",
                "raw_source_manifest_sha256", "patient_split_sha256"):
        if key in preprocessing:
            summary[key] = preprocessing[key]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("derived/primary_features.npz"))
    parser.add_argument("--preprocessing", type=Path, default=Path("reports/features/preprocessing.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/rules"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()
    summary = run(args.features, args.preprocessing, args.output, args.bootstrap, args.seed, args.top_n)
    print(json.dumps({"minimum_discovery_joint_count": summary["minimum_discovery_joint_count"],
                      "families": summary["families"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
