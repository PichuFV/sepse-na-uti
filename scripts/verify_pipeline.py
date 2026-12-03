"""Independently verify saved pipeline evidence against raw data and definitions.

Run: python scripts/verify_pipeline.py
Reads all raw files for byte-preservation verification, but independently checks
feature extraction on a seeded sample rather than rerunning every extraction.
Does not import the preparation, modeling, rules, or temporal implementations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy.spatial.distance import cdist


class Evidence:
    def __init__(self):
        self.checks = []

    def record(self, name, **details):
        self.checks.append({"check": name, "status": "passed", "evidence": details})
        print(f"PASS {name}", flush=True)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, rtol=1e-10, atol=1e-10):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True, err_msg=message)


def load_csv(path, delimiter=","):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boolean(text):
    require(str(text).lower() in ("true", "false", "0", "1"), f"Invalid boolean {text}")
    return str(text).lower() in ("true", "1")


def number(text):
    return float(text) if text not in (None, "") else None


def verify_raw(root, audit, evidence, workers):
    paths = []
    for source in ("A", "B"):
        paths.extend(sorted((root / "data" / f"training_set{source}").rglob("*.psv")))
    require(len(paths) == 40336 == audit["files_discovered"], "Raw file inventory changed")
    manifest = hashlib.sha256()
    total_bytes = 0

    def hash_one(path):
        raw = path.read_bytes()
        return path.relative_to(root / "data").as_posix(), hashlib.sha256(raw).hexdigest(), len(raw)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(paths), 256):
            for relative, sha, size in executor.map(hash_one, paths[start:start + 256]):
                manifest.update(f"{relative}\t{sha}\n".encode())
                total_bytes += size
    require(manifest.hexdigest() == audit["source_manifest_sha256"], "Raw file contents or names changed since audit")
    require(total_bytes == audit["total_source_bytes"], "Raw byte total differs from audit")
    evidence.record("raw_byte_preservation", files=len(paths), bytes=total_bytes, sha256=manifest.hexdigest(),
                    method="Fresh ordered SHA256 of every raw file and its relative path")


def verify_cohorts(root, audit_rows, manifest, raw, prepared, pre, evidence):
    keys = [(r["source"], r["patient_id"]) for r in audit_rows]
    split_keys = [(r["source"], r["patient_id"]) for r in manifest]
    require(len(keys) == len(set(keys)) == 40336, "Duplicate audit records")
    require(len(split_keys) == len(set(split_keys)) == 40336, "Duplicate manifest records")
    require(set(keys) == set(split_keys), "Global manifest and audited records differ")
    require(len({r["patient_id"] for r in manifest}) == 40336, "Patient filename IDs repeat across sources")
    assignments = {key: r["split"] for key, r in zip(split_keys, manifest)}
    require(set(assignments.values()) == {"discovery", "confirmation"}, "Unknown split label")
    audit_map = dict(zip(keys, audit_rows))
    eligible = {}
    reasons = Counter()
    for key, row in audit_map.items():
        first, last, hours = float(row["first_iculos"]), float(row["last_iculos"]), int(row["hours"])
        label = number(row["first_positive_iculos"])
        if not boolean(row["time_valid"]) or not boolean(row["label_valid"]):
            reason = "invalid_time_or_label"
        elif first != 1:
            reason = "record_starts_after_icu_hour_one"
        elif hours < 24:
            reason = "insufficient_recorded_hours"
        elif label is not None and label <= 24:
            reason = "positive_label_by_baseline_end"
        elif hours == 24:
            reason = "no_later_observation"
        else:
            reason = "included"
            require(last >= 25 and hours == last - first + 1, "Primary time coverage is inconsistent")
            eligible[key] = row
        reasons[("all", reason)] += 1
        reasons[(key[0], reason)] += 1
    require(len(eligible) == 23216, "Primary eligibility count differs from 23,216")
    positive = sum(boolean(row["ever_positive"]) for row in eligible.values())
    require(positive == 1154, "Primary later-positive count differs from 1,154")
    for row in manifest:
        key = row["source"], row["patient_id"]
        require(boolean(row["primary_cohort"]) == (key in eligible), "Manifest cohort flag differs from audited eligibility")
        require(boolean(row["ever_positive"]) == boolean(audit_map[key]["ever_positive"]), "Manifest outcome differs from audit")
    for row in load_csv(root / "reports/cohorts/primary_cohort_flow.csv"):
        require(int(row["patients"]) == reasons[(row["source"], row["reason"])], "Cohort exclusion-flow count differs")
    primary_keys = list(zip(raw["source"].tolist(), raw["patient_id"].tolist()))
    require(len(primary_keys) == len(set(primary_keys)) and set(primary_keys) == set(eligible), "NPZ cohort membership differs")
    for i, key in enumerate(primary_keys):
        require(raw["split"][i] == assignments[key], "Primary split differs from global manifest")
        require(int(raw["outcome"][i]) == int(boolean(eligible[key]["ever_positive"])), "Primary outcome differs from audit")
        require(int(raw["future_hours"][i]) == int(eligible[key]["hours"]) - 24, "Remaining observation hours differ")
    for name in ("patient_id", "source", "split", "outcome", "age", "gender", "unit1", "unit2", "future_hours"):
        if raw[name].dtype.kind in "US":
            require(np.array_equal(raw[name], prepared[name]), f"Prepared metadata mismatch: {name}")
        else:
            close(raw[name], prepared[name], f"Prepared metadata mismatch: {name}")
    # Reconstruct assignment without calling the preparation implementation.
    rng = np.random.default_rng(42)
    for primary in (True, False):
        for source in ("A", "B"):
            for outcome in (False, True):
                group = sorted(key for key in keys if (key in eligible) == primary and key[0] == source
                               and boolean(audit_map[key]["ever_positive"]) == outcome)
                confirmation_n = math.floor(0.3 * len(group) + 0.5)
                positions = set(rng.permutation(len(group))[:confirmation_n])
                for position, key in enumerate(group):
                    expected = "confirmation" if position in positions else "discovery"
                    require(assignments[key] == expected, "Seeded split allocation cannot be reproduced")
    split_hash = digest(root / "reports/cohorts/patient_splits.csv")
    require(split_hash == pre["patient_split_sha256"], "Preprocessing split provenance differs")
    evidence.record("cohort_and_global_split", global_records=len(keys), primary_records=len(eligible), later_positive=positive,
                    discovery=int(np.sum(raw["split"] == "discovery")), confirmation=int(np.sum(raw["split"] == "confirmation")),
                    deterministic_allocation="All global assignments independently reproduced from audited strata and seed 42",
                    split_sha256=split_hash)
    return audit_map, assignments


def verify_preprocessing(root, raw, prepared, pre, evidence):
    medians, names = raw["medians"], raw["variable_names"].tolist()
    discovery = raw["split"] == "discovery"
    require(medians.shape == (23216, 34), "Unexpected raw-median matrix dimensions")
    require(np.array_equal(np.isnan(medians), raw["observed_counts"] == 0), "Missing medians and observation counts disagree")
    require(np.all((raw["observed_counts"] >= 0) & (raw["observed_counts"] <= 24)), "Baseline counts outside 0..24")
    coverage = {s: np.isfinite(medians[discovery & (raw["source"] == s)]).mean(axis=0) for s in ("A", "B")}
    for source in ("A", "B"):
        close(coverage[source], [pre["discovery_coverage_by_source"][source][v] for v in names], "Discovery coverage mismatch")
    selected = np.flatnonzero((coverage["A"] >= 0.7) & (coverage["B"] >= 0.7))
    imputation = np.nanmedian(medians[discovery][:, selected], axis=0)
    imputed = np.where(np.isfinite(medians[:, selected]), medians[:, selected], imputation)
    mean, scale = imputed[discovery].mean(axis=0), imputed[discovery].std(axis=0, ddof=0)
    keep = np.isfinite(scale) & (scale > 0)
    selected, imputation, mean, scale = selected[keep], imputation[keep], mean[keep], scale[keep]
    imputed = imputed[:, keep]
    require(np.array_equal(selected, pre["selected_indices"]), "Selected features differ from discovery coverage and variance")
    require(np.array_equal(selected, prepared["selected_indices"]), "Prepared selected indices differ")
    require([names[i] for i in selected] == pre["selected_variables"] == prepared["selected_variables"].tolist(), "Feature names differ")
    close(imputation, pre["median_imputation"], "Discovery imputation differs")
    close(mean, pre["mean"], "Discovery scaling mean differs")
    close(scale, pre["scale"], "Discovery scaling SD differs")
    reconstructed = (imputed - mean) / scale
    close(reconstructed, prepared["X"], "Scaled matrix cannot be reconstructed for all patients")
    for group_name in ("tertile_edges", "temporal_edges"):
        for variable, edges in pre[group_name].items():
            values = medians[discovery, names.index(variable)]
            expected = np.quantile(values[np.isfinite(values)], [1 / 3, 2 / 3])
            close(edges, expected, f"Frozen {group_name} differs for {variable}")
    sample_indices = []
    rng = np.random.default_rng(20261026)
    for source in ("A", "B"):
        for split in ("discovery", "confirmation"):
            for outcome in (0, 1):
                available = np.flatnonzero((raw["source"] == source) & (raw["split"] == split) & (raw["outcome"] == outcome))
                sample_indices.append(int(rng.choice(available)))
    sample_records = []
    for i in sample_indices:
        patient, source = str(raw["patient_id"][i]), str(raw["source"][i])
        rows = load_csv(root / "data" / f"training_set{source}" / f"{patient}.psv", "|")
        baseline = [r for r in rows if 1 <= float(r["ICULOS"]) <= 24]
        require([int(float(r["ICULOS"])) for r in baseline] == list(range(1, 25)), "Raw spot check lacks exact first-day hours")
        require(all(float(r["SepsisLabel"]) == 0 for r in baseline), "Raw spot check has baseline positive label")
        for j, name in enumerate(names):
            observed = [float(r[name]) for r in baseline if math.isfinite(float(r[name]))]
            expected_median = statistics.median(observed) if observed else np.nan
            close(raw["medians"][i, j], expected_median, f"Raw median differs for {patient}/{name}")
            require(raw["observed_counts"][i, j] == len(observed), f"Raw measurement count differs for {patient}/{name}")
        require(int(raw["outcome"][i]) == int(any(float(r["SepsisLabel"]) == 1 for r in rows)), "Raw outcome spot check differs")
        sample_records.append({"source": source, "patient_id": patient, "split": str(raw["split"][i]), "outcome": int(raw["outcome"][i])})
    evidence.record("discovery_only_preprocessing", variables=len(selected), rows_reconstructed=len(reconstructed),
                    max_absolute_scaled_error=float(np.max(np.abs(reconstructed - prepared["X"]))),
                    coverage="Independently recomputed for all 34 variables by discovery source",
                    imputation_scaling_tertiles="Recomputed from discovery observed medians only")
    evidence.record("raw_first_day_feature_spot_checks", seed=20261026, records=sample_records,
                    values_checked=len(sample_indices) * 34, extraction="stdlib CSV and statistics.median over ICU hours 1..24 only")


def verify_temporal(root, audit_map, assignments, pre, evidence):
    pairs = load_csv(root / "reports/temporal/matched_pairs.csv")
    metadata = load_csv(root / "reports/temporal/window_metadata.csv")
    saved = load_npz(root / "derived/temporal_windows.npz")
    summary = load_json(root / "reports/temporal/summary.json")
    require(len(pairs) == 1636 and len(metadata) == 2 * len(pairs), "Temporal matched sample count differs")
    require(len({p["pair_id"] for p in pairs}) == len(pairs), "Duplicate temporal pair IDs")
    pair_lookup = {p["pair_id"]: p for p in pairs}
    seen_controls, seen_cases = set(), set()
    for pair in pairs:
        source, split, reference = pair["source"], pair["split"], int(pair["reference_hour"])
        case_key, control_key = (source, pair["case_id"]), (source, pair["control_id"])
        require(case_key != control_key and case_key not in seen_cases and control_key not in seen_controls, "Temporal self-match or role reuse")
        seen_cases.add(case_key)
        seen_controls.add(control_key)
        case, control = audit_map[case_key], audit_map[control_key]
        require(assignments[case_key] == split == assignments[control_key], "Temporal match crosses global splits")
        require(number(case["first_positive_iculos"]) == reference, "Case reference differs from first positive hour")
        require(float(case["first_iculos"]) <= reference - 12 and int(case["first_positive_row"]) >= 13, "Case lacks pre-reference history")
        require(float(control["first_iculos"]) <= reference - 12 and float(control["last_iculos"]) >= reference, "Control lacks matched time coverage")
        control_positive = number(control["first_positive_iculos"])
        require(control_positive is None or control_positive > reference, "Control has a positive label through reference")
        require(int(pair["window_start"]) == reference - 12 and int(pair["window_end"]) == reference - 1, "Temporal window includes wrong hours")
    seen_windows = set()
    for i, meta in enumerate(metadata):
        require(meta["role"] in ("case", "control"), "Unknown temporal role")
        require(meta["pair_id"] in pair_lookup, "Unknown temporal pair")
        pair = pair_lookup[meta["pair_id"]]
        key = meta["pair_id"], meta["role"]
        require(key not in seen_windows, "Duplicate pair-role window")
        seen_windows.add(key)
        require(meta["patient_id"] == pair[f"{meta['role']}_id"], "Temporal window ID differs from pair")
        require(assignments[(meta["source"], meta["patient_id"])] == meta["split"], "Window split differs from global manifest")
        for column in meta:
            expected = int(meta[column]) if column in ("reference_hour", "window_start", "window_end") else meta[column]
            require(saved[column][i] == expected, f"Window NPZ metadata differs: {column}")
    require(saved["values"].shape == (len(metadata), 12, 5), "Wrong saved temporal array shape")
    variables = saved["variables"].tolist()
    require(variables == ["HR", "Resp", "MAP", "Temp", "O2Sat"], "Wrong temporal variable order")
    edges = np.asarray([pre["temporal_edges"][v] for v in variables])
    close(saved["frozen_edges"], edges, "Temporal thresholds differ from preprocessing")
    raw_windows = saved["values"]
    raw_finite = np.isfinite(raw_windows)
    bin_values = np.full((len(metadata), 4, 5), np.nan)
    for i in range(len(metadata)):
        for b in range(4):
            for v in range(5):
                values = raw_windows[i, b * 3:b * 3 + 3, v]
                values = values[np.isfinite(values)]
                if len(values):
                    bin_values[i, b, v] = statistics.median(values.tolist())
    expected_states = np.full(bin_values.shape, 3, dtype=np.uint8)
    for v in range(5):
        observed = np.isfinite(bin_values[:, :, v])
        expected_states[:, :, v][observed & (bin_values[:, :, v] <= edges[v, 0])] = 0
        expected_states[:, :, v][observed & (bin_values[:, :, v] > edges[v, 0]) & (bin_values[:, :, v] <= edges[v, 1])] = 1
        expected_states[:, :, v][observed & (bin_values[:, :, v] > edges[v, 1])] = 2
    require(np.array_equal(saved["states_12h_observed"], expected_states), "Temporal observed states differ from raw window medians")
    rng = np.random.default_rng(3042)
    sample = []
    for source in ("A", "B"):
        for split in ("discovery", "confirmation"):
            for role in ("case", "control"):
                indices = [i for i, m in enumerate(metadata) if (m["source"], m["split"], m["role"]) == (source, split, role)]
                sample.append(int(rng.choice(indices)))
    sample_records = []
    for i in sample:
        meta = metadata[i]
        reference = int(meta["reference_hour"])
        rows = load_csv(root / "data" / f"training_set{meta['source']}" / f"{meta['patient_id']}.psv", "|")
        window = [r for r in rows if reference - 12 <= float(r["ICULOS"]) < reference]
        require([int(float(r["ICULOS"])) for r in window] == list(range(reference - 12, reference)), "Raw temporal window hours differ")
        independent = np.array([[float(r[v]) for v in variables] for r in window])
        close(independent, raw_windows[i], "Raw temporal values differ")
        at_reference = [r for r in rows if float(r["ICULOS"]) == reference]
        require(len(at_reference) == 1 and int(float(at_reference[0]["SepsisLabel"])) == (meta["role"] == "case"), "Raw reference label differs")
        require(all(float(r["SepsisLabel"]) == 0 for r in rows if float(r["ICULOS"]) < reference), "Raw history contains earlier positive label")
        sample_records.append({"source": meta["source"], "patient_id": meta["patient_id"], "role": meta["role"], "reference": reference})
    # Check frozen sequence supports by scanning consecutive-bin predicates, not
    # by invoking the miner's sequence enumeration or counters.
    selected = load_csv(root / "reports/temporal/selected_patterns_12h_observed.csv")
    selected += load_csv(root / "reports/temporal/observation_patterns_12h_observed.csv")
    states_by_name = {name: i for i, name in enumerate(("lower", "middle", "upper", "unknown"))}
    meta_split = np.array([m["split"] for m in metadata])
    meta_role = np.array([m["role"] for m in metadata])
    for row in selected:
        events = [event.split("=") for event in row["pattern"].split(" -> ")]
        occurs = np.zeros(len(metadata), dtype=bool)
        for start in range(5 - len(events)):
            match = np.ones(len(metadata), dtype=bool)
            for offset, (variable, state) in enumerate(events):
                match &= expected_states[:, start + offset, variables.index(variable)] == states_by_name[state]
            occurs |= match
        for split in ("discovery", "confirmation"):
            for role in ("case", "control"):
                mask = (meta_split == split) & (meta_role == role)
                require(int(row[f"{split}_{role}_count"]) == int(np.sum(mask & occurs)), "Frozen temporal support count differs")
                require(int(row[f"{split}_{role}_n"]) == int(mask.sum()), "Temporal support denominator differs")
                close(float(row[f"{split}_{role}_support"]), np.mean(occurs[mask]), "Temporal support differs")
    require(summary["global_split_sha256"] == digest(root / "reports/cohorts/patient_splits.csv"), "Temporal split provenance differs")
    require(summary["preprocessing_sha256"] == digest(root / "reports/features/preprocessing.json"), "Temporal preprocessing provenance differs")
    evidence.record("temporal_pairs_and_windows", matched_pairs=len(pairs), windows=len(metadata),
                    controls_reused=0, global_split_discrepancies=0, raw_spot_checks=sample_records,
                    all_observed_bin_states_recomputed=True, frozen_pattern_supports_recomputed=len(selected),
                    raw_observed_cells=int(raw_finite.sum()))


def numeric_equal(text, value, label):
    if value is None:
        require(text == "", f"Undefined metric should be blank: {label}")
    else:
        close(float(text), value, label)


def verify_rules(root, raw, pre, evidence):
    frozen = load_csv(root / "reports/rules/frozen_selected.csv")
    frozen_ids = {row["rule_id"] for row in frozen}
    require(len(frozen) == len(frozen_ids) == 20, "Expected 20 distinct frozen rules")
    names = raw["variable_names"].tolist()
    outcome = raw["outcome"].astype(bool)
    masks, complete_masks = {}, {}
    for row in frozen:
        antecedent = np.ones(len(outcome), dtype=bool)
        complete = np.ones(len(outcome), dtype=bool)
        seen_variables = set()
        for item in row["antecedent"].split(" AND "):
            variable, state = item.split("=")
            require(variable not in seen_variables, "Rule repeats a variable")
            seen_variables.add(variable)
            values = raw["medians"][:, names.index(variable)]
            finite = np.isfinite(values)
            complete &= finite
            if state == "missing":
                item_mask = ~finite
            elif state == "observed":
                item_mask = finite
            else:
                lo, hi = pre["tertile_edges"][variable]
                require(state in ("lower", "middle", "upper"), "Unknown rule item state")
                item_mask = finite & ((values <= lo) if state == "lower" else (values > hi) if state == "upper" else ((values > lo) & (values <= hi)))
            antecedent &= item_mask
        require(1 <= len(seen_variables) <= 2, "Rule exceeds antecedent length limit")
        masks[row["rule_id"]], complete_masks[row["rule_id"]] = antecedent, complete

    def check_row(row):
        require(row["rule_id"] in frozen_ids, "Evaluation includes a nonfrozen rule")
        split, source, scope = row.get("split", "discovery"), row.get("source", "all"), row.get("scope", "all_patients")
        mask = raw["split"] == split
        if source != "all":
            mask &= raw["source"] == source
        require(scope in ("all_patients", "antecedent_complete_case"), "Unknown rule denominator scope")
        if scope == "antecedent_complete_case":
            mask &= complete_masks[row["rule_id"]]
        x = masks[row["rule_id"]]
        n, nx, nxy, ny = int(mask.sum()), int(np.sum(mask & x)), int(np.sum(mask & x & outcome)), int(np.sum(mask & outcome))
        counts = {"n": n, "antecedent_count": nx, "joint_count": nxy, "outcome_count": ny,
                  "antecedent_negative_count": nx - nxy, "nonantecedent_positive_count": ny - nxy,
                  "nonantecedent_negative_count": n - nx - ny + nxy}
        for key, value in counts.items():
            require(int(row[key]) == value, f"Rule {row['rule_id']} {split}/{source}/{scope} {key} differs")
        metrics = {"support": nxy / n if n else None, "confidence": nxy / nx if nx else None,
                   "lift": nxy * n / (nx * ny) if nx and ny else None, "outcome_prevalence": ny / n if n else None}
        for key, value in metrics.items():
            numeric_equal(row[key], value, f"Rule metric {key} differs")

    for row in frozen:
        check_row(row)
        require(int(row["joint_count"]) >= max(20, math.ceil(.005 * np.sum(raw["split"] == "discovery"))), "Frozen rule fails discovery support threshold")
    total = 0
    for filename in ("evaluations.csv", "discovery.csv", "confirmation.csv", "source_estimates.csv", "complete_case_estimates.csv"):
        rows = load_csv(root / "reports/rules" / filename)
        for row in rows:
            check_row(row)
        total += len(rows)
    summary = load_json(root / "reports/rules/summary.json")
    require(summary["selection"]["frozen_selection_sha256"] == digest(root / "reports/rules/frozen_selected.csv"), "Frozen rule selection hash differs")
    for item in summary["inputs"].values():
        require(digest(root / item["path"]) == item["sha256"], "Rule input provenance differs")
    evidence.record("frozen_rule_metrics", frozen_rules=len(frozen), evaluation_rows_recomputed=total,
                    metrics=["all contingency-cell counts", "support", "confidence", "lift", "outcome prevalence"],
                    scopes="Pooled, source A/B, discovery/confirmation, antecedent complete-case",
                    missingness="Masks reconstructed from raw observed medians, without imputed rule items",
                    bootstrap_scope="Point estimates verified; bootstrap interval Monte Carlo draws were not rerun")


def silhouette_independent(points, labels):
    groups = np.unique(labels)
    sizes = {int(g): int(np.sum(labels == g)) for g in groups}
    total = 0.0
    for start in range(0, len(points), 128):
        end = min(start + 128, len(points))
        distances = cdist(points[start:end], points)
        scores = np.zeros(end - start)
        for local, global_i in enumerate(range(start, end)):
            own = labels[global_i]
            if sizes[int(own)] == 1:
                continue
            a = distances[local, labels == own].sum() / (sizes[int(own)] - 1)
            b = min(distances[local, labels == other].mean() for other in groups if other != own)
            scores[local] = (b - a) / max(a, b) if max(a, b) else 0
        total += scores.sum()
    return total / len(points)


def descending_average_ranks(values):
    values = np.asarray(values)
    return np.array([1 + np.sum(values > value) + (np.sum(values == value) - 1) / 2 for value in values])


def verify_models(root, raw, prepared, pre, evidence):
    out, cache = root / "reports/models", root / "derived/models"
    summary, frozen = load_json(out / "summary.json"), load_json(out / "frozen_selection.json")
    signature = hashlib.sha256()
    for relative in ("derived/primary_features.npz", "derived/prepared.npz", "reports/features/preprocessing.json", "scripts/fit_models.py", "scripts/numerics.py"):
        signature.update((root / relative).read_bytes())
    require(signature.hexdigest() == summary["signature"] == frozen["signature"] == (cache / "signature.txt").read_text().strip(), "Current model input/code provenance differs")
    # Public reproduction starts from fresh outputs. The current input/code
    # signature and the independent numerical checks below replace the one-off
    # reporting-migration receipt used during the original development session.
    x = prepared["X"]
    discovery = raw["split"] == "discovery"
    confirmation = raw["split"] == "confirmation"
    pca = load_npz(cache / "pca.npz")
    mean = x[discovery].mean(axis=0)
    covariance = np.cov(x[discovery], rowvar=False, ddof=1)
    values = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
    close(pca["mean"], mean, "PCA discovery mean differs")
    close(pca["explained_variance"], values, "PCA eigenvalues differ")
    close(pca["components"] @ pca["components"].T, np.eye(x.shape[1]), "PCA components are not orthonormal")
    close(pca["components"] @ covariance @ pca["components"].T, np.diag(values), "PCA components do not diagonalize discovery covariance")
    ratio = values / values.sum()
    count = int(np.searchsorted(np.cumsum(ratio), 0.8) + 1)
    close(pca["explained_variance_ratio"], ratio, "PCA variance ratios differ")
    require(int(pca["n_components_80"]) == count == summary["pca_components_80"], "PCA retained component count differs")
    scores = (x - mean) @ pca["components"].T
    saved_scores = load_npz(cache / "scores.npz")
    close(saved_scores["scores"], scores, "PCA projections differ for all rows")
    require(np.array_equal(saved_scores["patient_id"], raw["patient_id"]), "Score patient order differs")
    metrics = load_csv(out / "candidate_metrics.csv")
    require(sorted(int(r["k"]) for r in metrics) == [2, 3, 4, 5, 6], "Wrong candidate k values")
    stability = load_csv(out / "stability.csv")
    require(len(stability) == 150 and {(int(r["subsample"]), int(r["k"])) for r in stability} == {(b, k) for b in range(30) for k in range(2, 7)}, "Stability design is not 30 by 5")
    expected_subsample_n = int(np.floor(.8 * discovery.sum()))
    for row in stability:
        require(int(row["n_patients"]) == expected_subsample_n and int(row["converged_initializations"]) == 20, "Stability sample size or initialization count differs")
        require(-1 <= float(row["ari"]) <= 1, "Invalid stability ARI")
    for b in range(30):
        cached = load_json(cache / f"stability_{b:02d}.json")
        table = [r for r in stability if int(r["subsample"]) == b]
        for c, row in zip(sorted(cached, key=lambda r: r["k"]), sorted(table, key=lambda r: int(r["k"]))):
            require(c["k"] == int(row["k"]), "Stability cache k differs")
            close(c["ari"], float(row["ari"]), "Stability report differs from checkpoint")
    sample = np.load(cache / "silhouette_sample_indices.npy", allow_pickle=False)
    expected_sample = np.sort(np.random.default_rng(42).choice(discovery.sum(), size=min(5000, discovery.sum()), replace=False))
    require(np.array_equal(sample, expected_sample), "Silhouette discovery sample differs from seed 42")
    labels_by_k = {}
    for row in metrics:
        k = int(row["k"])
        model = load_npz(cache / f"k{k}.npz")
        require(int(model["n_init"]) == int(model["converged_initializations"]) == 20, "Candidate initialization count differs")
        distances = np.sum((scores[discovery, :count, None] - model["centers"].T[None, :, :]) ** 2, axis=1)
        labels = distances.argmin(axis=1)
        require(np.array_equal(labels, model["labels"]), "Candidate discovery assignments differ from nearest centers")
        labels_by_k[k] = labels
        sizes = np.bincount(labels, minlength=k)
        require(int(row["smallest_cluster_n"]) == sizes.min(), "Candidate cluster sizes differ")
        close(float(row["smallest_cluster_fraction"]), sizes.min() / discovery.sum(), "Candidate minimum cluster fraction differs")
        close(float(row["inertia"]), distances[np.arange(len(labels)), labels].sum(), "Candidate inertia differs", rtol=1e-9, atol=1e-7)
        aris = np.array([float(r["ari"]) for r in stability if int(r["k"]) == k])
        for column, value in (("stability_median_ari", np.median(aris)), ("stability_p25", np.quantile(aris, .25)),
                              ("stability_p75", np.quantile(aris, .75)), ("stability_minimum", aris.min())):
            close(float(row[column]), value, f"Candidate {column} differs")
        silhouette = silhouette_independent(scores[discovery, :count][sample], labels[sample])
        close(float(row["silhouette"]), silhouette, "Candidate silhouette differs", atol=1e-9)
    rank_columns = []
    for criterion in ("silhouette", "stability_median_ari", "smallest_cluster_fraction"):
        ranks = descending_average_ranks([float(r[criterion]) for r in metrics])
        close(ranks, [float(r[f"{criterion}_rank"]) for r in metrics], "Model selection rank differs")
        rank_columns.append(ranks)
    means = np.mean(rank_columns, axis=0)
    close(means, [float(r["mean_selection_rank"]) for r in metrics], "Mean selection rank differs")
    chosen_position = min(range(len(metrics)), key=lambda i: (means[i], int(metrics[i]["k"])))
    chosen = int(metrics[chosen_position]["k"])
    require(chosen == summary["selected_k"] == frozen["selected_k"], "Outcome-free model selection cannot be reproduced")
    model = load_npz(cache / "frozen_cluster_model.npz")
    close(model["centers"], load_npz(cache / f"k{chosen}.npz")["centers"], "Frozen centers differ from selected candidate")
    distances = np.sum((scores[:, :count, None] - model["centers"].T[None, :, :]) ** 2, axis=1)
    labels = distances.argmin(axis=1)
    assignments = load_csv(out / "assignments.csv")
    require(len(assignments) == len(labels), "Wrong assignment table length")
    for i, row in enumerate(assignments):
        require(row["patient_id"] == raw["patient_id"][i] and row["source"] == raw["source"][i] and row["split"] == raw["split"][i], "Assignment metadata order differs")
        require(int(row["cluster"]) == labels[i] and int(row["outcome"]) == raw["outcome"][i], "Assignment or descriptive outcome differs")
        close([float(row["PC1"]), float(row["PC2"])], scores[i, :2], "Assignment projection differs")
    for row in load_csv(out / "cluster_descriptions.csv"):
        mask = (raw["split"] == row["split"]) & (labels == int(row["cluster"]))
        if row["source"] != "all":
            mask &= raw["source"] == row["source"]
        require(int(row["patients"]) == mask.sum() and int(row["positive_count"]) == raw["outcome"][mask].sum(), "Cluster descriptive counts differ")
        close(float(row["positive_fraction"]), raw["outcome"][mask].mean(), "Cluster label fraction differs")
    confirmation_silhouette = silhouette_independent(scores[confirmation, :count], labels[confirmation])
    close(confirmation_silhouette, summary["confirmation_silhouette"], "All-patient confirmation silhouette differs", atol=1e-9)
    evidence.record("pca_and_frozen_clustering", covariance_rows=int(discovery.sum()), components_for_80pct=count,
                    retained_variance=float(ratio[:count].sum()), assignments_recomputed=len(labels), selected_k=chosen,
                    discovery_silhouette_sample=len(sample), confirmation_silhouette_patients=int(confirmation.sum()),
                    confirmation_silhouette=confirmation_silhouette,
                    selection="Recomputed ranks from silhouette, subsample ARI, and minimum cluster fraction; no outcome supplied",
                    stability="150 distinct rows, 30 subsamples for each of five k values; aggregates recomputed; refits not rerun",
                    initialization_evidence="All five candidate checkpoints store n_init=20 and 20 converged initializations; all stability rows store 20 converged initializations",
                    current_input_code_signature=signature.hexdigest(), checkpoint_validation="current signature and independently recomputed parameters/assignments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "reports/validation"
    out.mkdir(parents=True, exist_ok=True)
    evidence = Evidence()
    failure = None
    try:
        audit = load_json(root / "reports/audit/summary.json")
        pre = load_json(root / "reports/features/preprocessing.json")
        raw = load_npz(root / "derived/primary_features.npz")
        prepared = load_npz(root / "derived/prepared.npz")
        audit_rows = load_csv(root / "reports/audit/patient_summary.csv")
        manifest = load_csv(root / "reports/cohorts/patient_splits.csv")
        verify_raw(root, audit, evidence, args.workers)
        require(pre["raw_source_manifest_sha256"] == audit["source_manifest_sha256"], "Preprocessing raw provenance differs")
        feature_summary = load_json(root / "reports/features/summary.json")
        for relative, expected in feature_summary["artifacts"].items():
            require(digest(root / relative) == expected, "Derived feature artifact hash differs from preparation")
        evidence.record("preparation_artifact_provenance", artifacts=len(feature_summary["artifacts"]), raw_manifest=pre["raw_source_manifest_sha256"])
        audit_map, assignments = verify_cohorts(root, audit_rows, manifest, raw, prepared, pre, evidence)
        verify_preprocessing(root, raw, prepared, pre, evidence)
        verify_temporal(root, audit_map, assignments, pre, evidence)
        verify_rules(root, raw, pre, evidence)
        verify_models(root, raw, prepared, pre, evidence)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        evidence.checks.append({"check": "pipeline_integrity", "status": "failed", "error": failure})
    result = {"status": "failed" if failure else "passed", "python_version": sys.version.split()[0],
              "numpy_version": np.__version__, "verifier_sha256": digest(Path(__file__)),
              "checks": evidence.checks,
              "scope": "Independent recomputation from raw files, audit inventory, NPZ arrays, and reported model parameters; no pipeline implementation modules imported",
              "limits": ["Raw feature extraction was independently recomputed for eight primary and eight temporal records; all raw files were byte-hashed.",
                         "All selected rule point estimates and primary displayed temporal supports were recomputed; Monte Carlo bootstrap intervals were not rerun.",
                         "PCA, nearest-center assignments, silhouettes, selection ranks, and stability aggregates were recomputed; the 150 stability refits were not rerun."]}
    (out / "evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Pipeline integration verification", "", f"Status: **{result['status'].upper()}**.", "",
             "The verifier independently reconstructs results from saved arrays and raw records. It does not import the analysis implementation modules or accept their pass flags as evidence.", ""]
    for check in evidence.checks:
        lines.append(f"- {check['status'].upper()}: `{check['check']}`")
    lines.extend(["", "## Scope", "", *[f"- {limit}" for limit in result["limits"]], "",
                  "Detailed counts, sample identifiers, input hashes, and errors are recorded in `evidence.json`.", "",
                  "Reproduce with `python scripts/verify_pipeline.py`."])
    if failure:
        lines.extend(["", "## Failure", "", failure])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if failure:
        raise AssertionError(failure)
    print(f"Verified {len(evidence.checks)} evidence groups. Report: {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
