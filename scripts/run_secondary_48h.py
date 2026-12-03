"""Execute the planned 48-hour population-and-endpoint sensitivity.

All output stays under derived/secondary/horizon48 and reports/secondary/horizon48.
The original patient split, raw files, and primary results are read-only inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import mine_rules
from prepare_data import fit_preprocessing, load_patients


ROOT = Path(__file__).resolve().parents[1]
OUTCOME = "first_positive_label_in_icu_hours_25_to_48"
EXCLUSION_ORDER = (
    "invalid_time_or_label", "record_starts_after_icu_hour_one",
    "fewer_than_48_recorded_hours", "positive_label_by_hour_24", "included",
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows, fields=()):
    mine_rules.write_csv(path, rows, fields)


def horizon_exclusion(record):
    if not record["time_valid"] or not record["label_valid"]:
        return "invalid_time_or_label"
    if record["first_iculos"] != 1:
        return "record_starts_after_icu_hour_one"
    if record["hours"] < 48:
        return "fewer_than_48_recorded_hours"
    first = record["first_positive_iculos"]
    if first is not None and first <= 24:
        return "positive_label_by_hour_24"
    return None


def horizon_outcome(record):
    first = record["first_positive_iculos"]
    return int(first is not None and 24 < first <= 48)


def source_split_groups(source, split):
    for subset in ("all", "discovery", "confirmation"):
        for origin in ("all", "A", "B"):
            mask = np.ones(len(source), dtype=bool)
            if subset != "all":
                mask &= split == subset
            if origin != "all":
                mask &= source == origin
            yield subset, origin, mask


def subset_primary_features(primary, records, memberships):
    """Subset already verified first-day summaries without reading future values."""
    lookup = {str(pid): i for i, pid in enumerate(primary["patient_id"])}
    eligible = [record for record in records if horizon_exclusion(record) is None]
    indices = []
    for record in eligible:
        pid = record["patient_id"]
        if pid not in lookup:
            raise ValueError(f"48-hour eligible patient missing from primary baseline table: {pid}")
        i = lookup[pid]
        if str(primary["source"][i]) != record["source"]:
            raise ValueError(f"Source mismatch for {pid}")
        if str(primary["split"][i]) != memberships[pid]:
            raise ValueError(f"Global split mismatch for {pid}")
        if int(primary["outcome"][i]) != int(record["ever_positive"]):
            raise ValueError(f"Primary observed-label mismatch for {pid}")
        indices.append(i)
    indices = np.asarray(indices, dtype=int)
    result = {name: value[indices].copy() for name, value in primary.items() if name != "variable_names"}
    result["variable_names"] = primary["variable_names"].copy()
    result["primary_observed_outcome"] = result["outcome"].copy()
    result["outcome"] = np.asarray([horizon_outcome(r) for r in eligible], dtype=np.int8)
    result["first_positive_iculos"] = np.asarray([
        np.nan if r["first_positive_iculos"] is None else r["first_positive_iculos"] for r in eligible])
    result["recorded_hours"] = np.asarray([r["hours"] for r in eligible], dtype=np.int32)
    return result, eligible, indices


def protected_hashes(root):
    paths = []
    for folder in ("audit", "cohorts", "features", "models", "rules", "temporal"):
        paths.extend(p for p in (root / "reports" / folder).rglob("*") if p.is_file())
    paths.extend(p for p in (root / "derived" / "models").rglob("*") if p.is_file())
    paths.extend(root / "derived" / name for name in ("primary_features.npz", "prepared.npz", "temporal_windows.npz"))
    return {str(path.relative_to(root)): mine_rules.sha256_file(path) for path in sorted(paths)}


def verify_protected(root, expected):
    changed = [name for name, value in expected.items()
               if not (root / name).is_file() or mine_rules.sha256_file(root / name) != value]
    if changed:
        raise RuntimeError(f"Protected scientific input changed: {changed}")
    return {"protected_primary_files": len(expected), "all_protected_hashes_unchanged": True}


def prepare(root):
    output = root / "reports/secondary/horizon48"
    derived = root / "derived/secondary/horizon48"
    output.mkdir(parents=True, exist_ok=True)
    derived.mkdir(parents=True, exist_ok=True)
    protected = protected_hashes(root)
    write_json(output / "protected_inputs.json", protected)
    audit = json.loads((root / "reports/audit/summary.json").read_text(encoding="utf-8"))
    if audit["anomaly_counts"]:
        raise RuntimeError("Resolve audit anomalies before the sensitivity")
    records = load_patients(root / "reports/audit/patient_summary.csv")
    manifest = read_csv(root / "reports/cohorts/patient_splits.csv")
    memberships = {row["patient_id"]: row["split"] for row in manifest}
    with np.load(root / "derived/primary_features.npz", allow_pickle=False) as archive:
        primary = {key: archive[key].copy() for key in archive.files}
    data, eligible, indices = subset_primary_features(primary, records, memberships)
    if len(eligible) != 7797 or int(data["outcome"].sum()) != 142:
        raise RuntimeError("48-hour counts differ from the reviewed audit (7797 patients, 142 positives)")
    np.savez_compressed(derived / "features.npz", **data)
    np.save(derived / "primary_row_indices.npy", indices)
    x, metadata = fit_preprocessing(data["medians"], data["source"], data["split"], data["variable_names"])
    metadata.update({"seed": 42, "outcome_definition": OUTCOME,
                     "population_definition": "Consecutive ICU hours starting at 1, recorded through hour 48, no positive label through hour 24",
                     "raw_source_manifest_sha256": audit["source_manifest_sha256"],
                     "patient_split_sha256": mine_rules.sha256_file(root / "reports/cohorts/patient_splits.csv"),
                     "original_split_preserved": True,
                     "discovery_patients": int((data["split"] == "discovery").sum()),
                     "confirmation_patients": int((data["split"] == "confirmation").sum())})
    write_json(output / "preprocessing.json", metadata)
    np.savez_compressed(derived / "prepared.npz", X=x, patient_id=data["patient_id"],
                        selected_indices=np.asarray(metadata["selected_indices"]),
                        selected_variables=np.asarray(metadata["selected_variables"]))
    classifications = [{"patient_id": r["patient_id"], "source": r["source"], "split": memberships[r["patient_id"]],
                        "exclusion": horizon_exclusion(r) or "included", "ever_positive": int(r["ever_positive"]),
                        "first_positive_iculos": r["first_positive_iculos"], "recorded_hours": r["hours"],
                        "horizon_positive": horizon_outcome(r)} for r in records]
    save_csv(output / "cohort_classification.csv", classifications)
    flow = []
    for subset in ("all", "discovery", "confirmation"):
        for source in ("all", "A", "B"):
            pool = [r for r in classifications if (subset == "all" or r["split"] == subset)
                    and (source == "all" or r["source"] == source)]
            remaining = len(pool)
            for reason in EXCLUSION_ORDER:
                members = [r for r in pool if r["exclusion"] == reason]
                if reason != "included":
                    remaining -= len(members)
                flow.append({"split": subset, "source": source, "reason": reason, "patients": len(members),
                             "records_remaining": remaining, "ever_positive": sum(r["ever_positive"] for r in members),
                             "first_positive_25_to_48": sum(r["horizon_positive"] for r in members)})
    save_csv(output / "cohort_flow.csv", flow)
    counts = []
    for subset, source, mask in source_split_groups(data["source"], data["split"]):
        n = int(mask.sum())
        counts.append({"split": subset, "source": source, "patients": n,
                       "horizon_positive": int(data["outcome"][mask].sum()),
                       "horizon_negative": int(n - data["outcome"][mask].sum()),
                       "positive_after_hour_48": int(((data["first_positive_iculos"] > 48) & mask).sum()),
                       "no_positive_in_entire_record": int(((data["primary_observed_outcome"] == 0) & mask).sum()),
                       "any_later_observed_positive": int(data["primary_observed_outcome"][mask].sum()),
                       "horizon_positive_fraction": float(data["outcome"][mask].mean()) if n else None})
    save_csv(output / "counts_by_source_split.csv", counts)
    timing = []
    primary_ids = set(primary["patient_id"].astype(str))
    for source in ("all", "A", "B"):
        for label, low, high in (("25_to_38", 25, 38), ("39_to_48", 39, 48), ("after_48", 49, np.inf)):
            group = [r for r in records if r["patient_id"] in primary_ids and (source == "all" or r["source"] == source)
                     and r["first_positive_iculos"] is not None and low <= r["first_positive_iculos"] <= high]
            timing.append({"source": source, "first_positive_hours": label, "primary_records": len(group),
                           "included_horizon48": sum(horizon_exclusion(r) is None for r in group),
                           "excluded_before_hour48": sum(r["hours"] < 48 for r in group)})
    save_csv(output / "positive_timing_selection.csv", timing)
    checks = {"expected_cohort_count": len(eligible) == 7797,
              "expected_horizon_positive_count": int(data["outcome"].sum()) == 142,
              "original_split_preserved": all(memberships[str(pid)] == str(sp) for pid, sp in zip(data["patient_id"], data["split"])),
              "baseline_medians_exactly_reused": bool(np.array_equal(data["medians"], primary["medians"][indices], equal_nan=True)),
              "first_positive_25_to_38_included": int(np.count_nonzero((data["first_positive_iculos"] >= 25) & (data["first_positive_iculos"] <= 38))),
              "maximum_positive_rows_in_full_audit": max(r["positive_hours"] for r in records),
              **verify_protected(root, protected)}
    write_json(output / "checks.json", checks)
    summary = {"analysis": "48-hour population-and-endpoint sensitivity", "status": "prepared",
               "outcome_definition": OUTCOME, "counts": counts, "selected_variables": metadata["selected_variables"],
               "negative_definition": "No first positive label in hours 25–48; includes patients first positive after hour 48",
               "selection_limitation": "All positive records have at most 10 positive rows. Requiring observation through hour48 excludes first positives in hours25–38 in these data; the audit does not establish why records end.",
               "comparison_limitation": "Both population and endpoint change; this is not a definitive replication test of the primary observed-record associations.",
               "split": "Original global assignment reused unchanged; no new horizon-outcome stratification",
               "raw_source_manifest_sha256": audit["source_manifest_sha256"],
               "patient_split_sha256": metadata["patient_split_sha256"],
               "code_sha256": mine_rules.sha256_file(Path(__file__)),
               "input_feature_sha256": mine_rules.sha256_file(root / "derived/primary_features.npz"),
               "features_sha256": mine_rules.sha256_file(derived / "features.npz"),
               "preprocessing_sha256": mine_rules.sha256_file(output / "preprocessing.json"),
               "models_summary": "reports/secondary/horizon48/models/summary.json",
               "fresh_rules_summary": "reports/secondary/horizon48/rules/fresh/summary.json",
               "frozen_primary_rules": "reports/secondary/horizon48/rules/frozen_primary_evaluations.csv"}
    write_json(output / "summary.json", summary)
    decisions = """# 48-hour sensitivity implementation decisions

This executes the secondary population-and-endpoint comparison already specified in the analysis plan. Primary results and the global patient assignment remain unchanged.

- Eligibility requires valid consecutive timing starting at ICU hour1, at least48 recorded hours, and no positive label through hour24. The endpoint is the first positive label in hours25–48. Positives after48 are negative within this horizon.
- Baseline medians and observed counts are exact subsets of the verified primary hours1–24 table. No future measurement contributes to a feature. Discovery coverage70% in each source, imputation, scaling and empirical tertiles are refitted on the restricted discovery subset.
- The original global split is reused, without re-stratifying on the new endpoint. Source and split outcome counts are shown explicitly.
- The full PCA/K-means workflow uses the shared secondary engine: PCA80%, k2..6,20 initializations,30 patient subsamples and the predeclared equal-rank selection. Confirmation uses the frozen discovery model. Common-patient ARI describes assignment agreement with the primary partition.
- Fresh rules use the unchanged support formula max(20,ceil(0.005*discovery N)), at most two distinct-variable antecedent items, and natural prevalence. Both physiological and observation-process branches are kept separate. If no rule qualifies, no threshold is relaxed. Candidate selection and top10-per-family ranking use discovery only.
- The original10 frozen physiological rules receive no new selection or bin boundaries. Three explicitly named scenarios separate the original population/endpoint, the restricted population with the original endpoint, and the restricted population with the48-hour endpoint. For each scenario, counts, prevalence, lift and joint patient-bootstrap intervals use its own denominator. This is descriptive, not a significance test of changes between scenarios.
- Bootstrap intervals use1000 replicates, seed42, and fixed boundaries/selection. They do not adjust for a large rule search; undefined estimates remain missing with valid-bootstrap counts disclosed.
- The observed maximum of10 positive rows means this restricted cohort contains no first positives in hours25–38. This is selection on recorded duration, not proof of clinical survival, discharge, or event-driven truncation. Results cannot establish fixed-horizon incidence in all admitted patients.
"""
    (output / "decisions.md").write_text(decisions, encoding="utf-8")
    print(json.dumps({"stage": "prepared", "counts": counts, "selected_variables": metadata["selected_variables"]}, indent=2), flush=True)
    return summary


def normalize_fresh_rule_output(directory):
    """Adapt generic existing-rule report labels to this distinct endpoint."""
    for path in directory.glob("*.csv"):
        rows = read_csv(path)
        if rows and "consequent" in rows[0]:
            for row in rows:
                row["consequent"] = OUTCOME
            save_csv(path, rows)
    path = directory / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["cohort"] = "Consecutive ICU hours1..48 recorded, label0 through24; baseline features use only hours1..24"
    summary["outcome"] = OUTCOME
    summary["limitations"] = [
        "The cohort selects longer recorded stays and excludes first positives in hours25–38 because positive records contain at most10 positive rows",
        "The endpoint and population differ from the primary analysis; later positives beyond48 count as horizon-negative",
        "Internal confirmation and exploratory percentile intervals do not establish external validity or multiplicity-adjusted significance",
        "No discovery threshold is relaxed when no rule qualifies",
    ]
    summary["selection"]["frozen_selection_sha256"] = mine_rules.sha256_file(directory / "frozen_selected.csv")
    write_json(path, summary)
    return summary


def evaluate_original_rules(root, restricted, output):
    selected = [row for row in read_csv(root / "reports/rules/frozen_selected.csv") if row["family"] == "physiology"]
    if len(selected) != 10:
        raise RuntimeError("Expected all10 original frozen physiological rules")
    pre = json.loads((root / "reports/features/preprocessing.json").read_text(encoding="utf-8"))
    with np.load(root / "derived/primary_features.npz", allow_pickle=False) as archive:
        primary = {key: archive[key].copy() for key in archive.files}
    scenarios = (
        ("original_primary_any_later", primary, primary["outcome"]),
        ("restricted_any_later", restricted, restricted["primary_observed_outcome"]),
        ("restricted_horizon25_48", restricted, restricted["outcome"]),
    )
    evaluations = []
    for scenario, data, outcomes in scenarios:
        items, masks = mine_rules.value_items(data["medians"], data["variable_names"], pre["selected_indices"], pre["tertile_edges"])
        item_lookup = {item.label: index for index, item in enumerate(items)}
        for original in selected:
            indices = tuple(item_lookup[label] for label in original["antecedent"].split(" AND "))
            rule = mine_rules.Rule("physiology", indices, original["antecedent"],
                                  tuple(items[i].variable_index for i in indices), (0, 0, 0, 0))
            if rule.rule_id != original["rule_id"]:
                raise RuntimeError("Original frozen rule identity changed")
            complete = np.isfinite(data["medians"][:, rule.variable_indices]).all(axis=1)
            for subset, source, mask in source_split_groups(data["source"], data["split"]):
                if subset == "all":
                    continue
                for scope, eligible in (("all_patients", mask), ("antecedent_complete_case", mask & complete)):
                    row = mine_rules.evaluate(rule, masks, outcomes.astype(bool), eligible, subset, source, scope, 1000, 42)
                    row.update({"scenario": scenario, "selection_rank": int(original["selection_rank"]),
                                "consequent": OUTCOME if scenario == "restricted_horizon25_48" else "later_observed_positive",
                                "bin_boundaries": "original_primary_discovery_tertiles"})
                    evaluations.append(row)
    save_csv(output / "frozen_primary_evaluations.csv", evaluations)
    pooled = [r for r in evaluations if r["split"] == "confirmation" and r["source"] == "all" and r["scope"] == "all_patients"]
    save_csv(output / "frozen_primary_confirmation.csv", pooled)
    return {"original_frozen_rules_evaluated": len(selected), "scenarios": [row[0] for row in scenarios],
            "confirmation_rows": pooled,
            "no_reselection": True, "original_bin_boundaries_preserved": True}


def run_rules(root):
    output = root / "reports/secondary/horizon48"
    derived = root / "derived/secondary/horizon48"
    protected = json.loads((output / "protected_inputs.json").read_text(encoding="utf-8"))
    verify_protected(root, protected)
    fresh_dir = output / "rules/fresh"
    mine_rules.run(derived / "features.npz", output / "preprocessing.json", fresh_dir,
                   replicates=1000, seed=42, top_n=10)
    fresh = normalize_fresh_rule_output(fresh_dir)
    with np.load(derived / "features.npz", allow_pickle=False) as archive:
        restricted = {key: archive[key].copy() for key in archive.files}
    fixed = evaluate_original_rules(root, restricted, output / "rules")
    write_json(output / "rules/frozen_primary_summary.json", fixed)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    summary.update({"fresh_rule_search": {"minimum_discovery_joint_count": fresh["minimum_discovery_joint_count"],
                                           "families": fresh["families"]},
                    "original_rules_evaluation": {key: value for key, value in fixed.items() if key != "confirmation_rows"},
                    "rules_complete": True, **verify_protected(root, protected)})
    write_json(output / "summary.json", summary)
    print(json.dumps({"stage": "rules_complete", "fresh_rule_search": summary["fresh_rule_search"]}, indent=2), flush=True)


def run_models(root):
    from secondary_models import run_variant
    output = root / "reports/secondary/horizon48"
    derived = root / "derived/secondary/horizon48"
    protected = json.loads((output / "protected_inputs.json").read_text(encoding="utf-8"))
    verify_protected(root, protected)
    with np.load(derived / "features.npz", allow_pickle=False) as archive:
        raw = {key: archive[key].copy() for key in archive.files}
    data = {key: raw[key] for key in ("patient_id", "source", "split", "outcome", "observed_counts", "age", "gender", "future_hours")}
    data.update({"features": raw["medians"], "feature_names": raw["variable_names"]})
    metadata = json.loads((output / "preprocessing.json").read_text(encoding="utf-8"))
    model = run_variant("horizon48", data, output / "models", derived / "models", feature_coverage=.70,
                        seed=42, stability_replicates=30, primary_assignments=root / "reports/models/assignments.csv",
                        metadata={"outcome_definition": OUTCOME, "raw_source_manifest_sha256": metadata["raw_source_manifest_sha256"],
                                  "patient_split_sha256": metadata["patient_split_sha256"]})
    model_pre_path = output / "models/preprocessing.json"
    model_pre = json.loads(model_pre_path.read_text(encoding="utf-8"))
    for key in ("selected_indices", "selected_variables", "tertile_edges"):
        if model_pre[key] != metadata[key]:
            raise RuntimeError(f"Fresh rule preparation and model engine disagree: {key}")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    summary.update({"model_results": model, "models_complete": True,
                    "model_rule_preprocessing_equal": True, **verify_protected(root, protected)})
    summary["status"] = "complete" if summary.get("rules_complete") else "models_complete"
    write_json(output / "summary.json", summary)
    print(json.dumps({"stage": "models_complete", "summary": str(output / "summary.json")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("all", "prepare", "rules", "models"), default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage in ("all", "prepare"):
        prepare(root)
    if args.stage in ("all", "rules"):
        run_rules(root)
    if args.stage in ("all", "models"):
        run_models(root)


if __name__ == "__main__":
    main()
