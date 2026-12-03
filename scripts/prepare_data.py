"""Build immutable patient splits and discovery-fitted first-day features.

Run after scripts/audit_data.py. No raw observations are edited or clipped.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

from audit_data import COLUMNS, INDEX

SEED = 42
EXPECTED_MANIFEST = "15703baf9b00003e3bbbc814c7bd78e95f85761cc29a93ace4ae66b38d95c241"
PHYSIOLOGY = COLUMNS[:34]
TEMPORAL_VARIABLES = ["HR", "Resp", "MAP", "Temp", "O2Sat"]


def load_patients(path):
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for key in ("hours", "first_positive_row", "positive_hours"):
                row[key] = int(row[key]) if row[key] else None
            for key in ("first_iculos", "last_iculos", "first_positive_iculos"):
                row[key] = float(row[key]) if row[key] else None
            for key in ("ever_positive", "time_valid", "label_valid"):
                if row[key] not in ("True", "False"):
                    raise ValueError(f"Invalid Boolean {key}: {row[key]}")
                row[key] = row[key] == "True"
            records.append(row)
    return sorted(records, key=lambda p: (p["source"], p["patient_id"]))


def cohort_exclusion(patient):
    if not patient["time_valid"] or not patient["label_valid"]:
        return "invalid_time_or_label"
    if patient["first_iculos"] != 1:
        return "record_starts_after_icu_hour_one"
    if patient["hours"] < 24:
        return "insufficient_recorded_hours"
    first = patient["first_positive_iculos"]
    if first is not None and first <= 24:
        return "positive_label_by_baseline_end"
    if patient["hours"] == 24:
        return "no_later_observation"
    return None


def assign_splits(records, seed=SEED):
    """Freeze primary strata first; nonprimary allocation cannot change them."""
    ids = [p["patient_id"] for p in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate patient identifiers must be resolved before splitting")
    ordered = sorted(records, key=lambda p: (p["source"], p["patient_id"]))
    rng = np.random.default_rng(seed)
    assignments = {}
    strata = []
    for primary in (True, False):
        for source in ("A", "B"):
            for outcome in (0, 1):
                members = [p for p in ordered if (cohort_exclusion(p) is None) == primary
                           and p["source"] == source and int(p["ever_positive"]) == outcome]
                count = len(members)
                n_confirmation = int(math.floor(0.30 * count + 0.5))
                confirmation_positions = set(rng.permutation(count)[:n_confirmation].tolist())
                for i, p in enumerate(members):
                    assignments[p["patient_id"]] = "confirmation" if i in confirmation_positions else "discovery"
                strata.append({"primary_cohort": int(primary), "source": source, "ever_positive": outcome,
                               "patients": count, "discovery": count - n_confirmation,
                               "confirmation": n_confirmation})
    manifest = [{"patient_id": p["patient_id"], "source": p["source"],
                 "ever_positive": int(p["ever_positive"]), "primary_cohort": int(cohort_exclusion(p) is None),
                 "split": assignments[p["patient_id"]]} for p in ordered]
    return manifest, strata


def csv_text(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def write_immutable_manifest(path, rows):
    content = csv_text(rows)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError(f"Existing split manifest differs; refusing to replace {path}")
    else:
        path.write_text(content, encoding="utf-8", newline="")
    return hashlib.sha256(content.encode()).hexdigest()


def summarize_baseline(values):
    if values.ndim != 2 or values.shape[1] != 41 or len(values) < 25:
        raise ValueError("Primary features require 41 columns and at least 25 recorded rows")
    if not np.array_equal(values[:24, INDEX["ICULOS"]], np.arange(1, 25)):
        raise ValueError("Baseline must contain ICU hours 1 through 24")
    if not np.all(values[:24, INDEX["SepsisLabel"]] == 0):
        raise ValueError("Positive baseline label is ineligible")
    baseline = values[:24, :34]
    if np.isinf(baseline).any():
        raise ValueError("Infinity requires explicit review before feature construction")
    counts = np.isfinite(baseline).sum(axis=0)
    medians = np.full(34, np.nan)
    measured = counts > 0
    medians[measured] = np.nanmedian(baseline[:, measured], axis=0)
    return {
        "medians": medians, "observed_counts": counts,
        "age": float(values[0, INDEX["Age"]]), "gender": float(values[0, INDEX["Gender"]]),
        "unit1": float(values[0, INDEX["Unit1"]]), "unit2": float(values[0, INDEX["Unit2"]]),
        "future_hours": len(values) - 24,
    }


def extract_one(item):
    patient, data_dir = item
    path = data_dir / f"training_set{patient['source']}" / f"{patient['patient_id']}.psv"
    values = np.loadtxt(io.BytesIO(path.read_bytes()), delimiter="|", skiprows=1, ndmin=2)
    result = summarize_baseline(values)
    if len(values) != patient["hours"]:
        raise ValueError(f"Record changed since audit: {patient['patient_id']}")
    return result


def extract_features(records, data_dir):
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(records), 128):
            batch = records[start:start + 128]
            rows.extend(pool.map(extract_one, [(p, data_dir) for p in batch]))
            if start and start % 5120 == 0:
                print(f"Prepared {min(start + 128, len(records)):,} baseline records", flush=True)
    return {"medians": np.asarray([r["medians"] for r in rows], dtype=np.float64),
            "observed_counts": np.asarray([r["observed_counts"] for r in rows], dtype=np.int16),
            **{name: np.asarray([r[name] for r in rows], dtype=np.float64)
               for name in ("age", "gender", "unit1", "unit2", "future_hours")}}


def fit_preprocessing(medians, source, split, variable_names, coverage_threshold=0.70):
    discovery = split == "discovery"
    if not discovery.any():
        raise ValueError("No discovery patients")
    coverage = {}
    for name in ("A", "B"):
        mask = discovery & (source == name)
        if not mask.any():
            raise ValueError(f"No discovery patients in source {name}")
        coverage[name] = np.isfinite(medians[mask]).mean(axis=0)
    eligible = np.flatnonzero((coverage["A"] >= coverage_threshold) & (coverage["B"] >= coverage_threshold))
    if not len(eligible):
        raise ValueError("No physiological features meet coverage requirements")
    raw = medians[:, eligible]
    imputation = np.nanmedian(raw[discovery], axis=0)
    filled = np.where(np.isfinite(raw), raw, imputation)
    means = filled[discovery].mean(axis=0)
    scales = filled[discovery].std(axis=0, ddof=0)
    keep = np.isfinite(scales) & (scales > 0)
    selected = eligible[keep]
    if not len(selected):
        raise ValueError("No selected features have discovery variation")
    filled, imputation, means, scales = filled[:, keep], imputation[keep], means[keep], scales[keep]
    x = (filled - means) / scales
    variables = [str(variable_names[i]) for i in selected]
    edges = {}
    for i, variable in enumerate(variable_names):
        observed = medians[discovery, i]
        observed = observed[np.isfinite(observed)]
        if len(observed):
            edges[str(variable)] = np.quantile(observed, [1 / 3, 2 / 3]).tolist()
    missing_temporal = [v for v in TEMPORAL_VARIABLES if v not in edges]
    if missing_temporal:
        raise ValueError(f"Temporal variables lack discovery observations: {missing_temporal}")
    metadata = {
        "coverage_threshold": coverage_threshold,
        "coverage_definition": "fraction of discovery patients with at least one finite baseline measurement, separately per source",
        "selected_indices": selected.tolist(), "selected_variables": variables,
        "median_imputation": imputation.tolist(), "mean": means.tolist(), "scale": scales.tolist(),
        "tertile_edges": {v: edges[v] for v in variables},
        "temporal_edges": {v: edges[v] for v in TEMPORAL_VARIABLES},
        "tertile_definition": "linear quantiles at 1/3 and 2/3 of observed discovery patient medians; never imputed values",
        "tertile_boundary_convention": "lower x<=edge1; middle edge1<x<=edge2; upper x>edge2; equal cutpoints can produce empty middle bins",
        "standard_deviation_ddof": 0,
        "dropped_zero_variance_variables": [str(variable_names[i]) for i in eligible[~keep]],
        "discovery_coverage_by_source": {s: dict(zip(map(str, variable_names), values.tolist())) for s, values in coverage.items()},
    }
    return x, metadata


def groups(source, outcome, split):
    yield "all", "all", "all", np.ones(len(source), dtype=bool)
    for subset in ("discovery", "confirmation"):
        for src in ("all", "A", "B"):
            for status in ("all", "0", "1"):
                mask = split == subset
                if src != "all":
                    mask &= source == src
                if status != "all":
                    mask &= outcome == int(status)
                yield src, status, subset, mask


def distribution(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    out = {"patients": len(values), "observed_patients": len(finite), "missing_patients": len(values) - len(finite)}
    labels = ("minimum", "p01", "p25", "median", "p75", "p99", "maximum")
    quantiles = np.quantile(finite, [0, .01, .25, .5, .75, .99, 1]) if len(finite) else [None] * 7
    out.update({name: float(value) if value is not None else None for name, value in zip(labels, quantiles)})
    return out


def save_csv(path, rows):
    path.write_text(csv_text(rows), encoding="utf-8", newline="")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    cohort_dir, feature_dir, derived = root / "reports/cohorts", root / "reports/features", root / "derived"
    for directory in (cohort_dir, feature_dir, derived):
        directory.mkdir(parents=True, exist_ok=True)
    audit = json.loads((root / "reports/audit/summary.json").read_text(encoding="utf-8"))
    if audit["source_manifest_sha256"] != EXPECTED_MANIFEST:
        raise RuntimeError("Raw input manifest differs from the reviewed dataset")
    if audit["anomaly_counts"]:
        raise RuntimeError("Resolve reported audit anomalies before preparing data")
    records = load_patients(root / "reports/audit/patient_summary.csv")
    manifest, strata = assign_splits(records)
    split_hash = write_immutable_manifest(cohort_dir / "patient_splits.csv", manifest)
    save_csv(cohort_dir / "split_counts.csv", strata)
    memberships = {row["patient_id"]: row["split"] for row in manifest}
    primary = [p for p in records if cohort_exclusion(p) is None]
    if len(records) != 40336 or len(primary) != 23216 or sum(p["ever_positive"] for p in primary) != 1154:
        raise RuntimeError("Cohort counts differ from audited definitions")
    metadata = {
        "patient_id": np.asarray([p["patient_id"] for p in primary]),
        "source": np.asarray([p["source"] for p in primary]),
        "outcome": np.asarray([int(p["ever_positive"]) for p in primary], dtype=np.int8),
        "split": np.asarray([memberships[p["patient_id"]] for p in primary]),
    }
    features = extract_features(primary, root / "data")
    variable_names = np.asarray(PHYSIOLOGY)
    np.savez_compressed(derived / "primary_features.npz", **metadata, variable_names=variable_names, **features)
    x, preprocessing = fit_preprocessing(features["medians"], metadata["source"], metadata["split"], variable_names)
    preprocessing.update({"seed": SEED, "raw_source_manifest_sha256": EXPECTED_MANIFEST,
                          "patient_split_sha256": split_hash,
                          "primary_definition": "ICU hours1..24, no positive label through24, at least one later recorded hour",
                          "discovery_patients": int((metadata["split"] == "discovery").sum()),
                          "confirmation_patients": int((metadata["split"] == "confirmation").sum()),
                          "python_version": sys.version.split()[0], "numpy_version": np.__version__})
    np.savez_compressed(derived / "prepared.npz", **metadata, X=x,
                        selected_indices=np.asarray(preprocessing["selected_indices"], dtype=np.int16),
                        selected_variables=np.asarray(preprocessing["selected_variables"]),
                        **{k: features[k] for k in ("age", "gender", "unit1", "unit2", "future_hours")})
    save_json(feature_dir / "preprocessing.json", preprocessing)
    coverage_rows, distribution_rows, descriptor_rows = [], [], []
    selected_set = set(preprocessing["selected_variables"])
    for source, outcome, split, mask in groups(metadata["source"], metadata["outcome"], metadata["split"]):
        for i, variable in enumerate(PHYSIOLOGY):
            observed = np.isfinite(features["medians"][mask, i])
            coverage_rows.append({"source": source, "outcome": outcome, "split": split, "variable": variable,
                                  "patients": int(mask.sum()), "patients_with_measurement": int(observed.sum()),
                                  "patient_coverage": float(observed.mean()) if len(observed) else None,
                                  "selected_primary": int(variable in selected_set)})
            distribution_rows.append({"source": source, "outcome": outcome, "split": split,
                                      "variable": variable, "statistic": "observed baseline patient median",
                                      **distribution(features["medians"][mask, i])})
        for variable in ("age", "gender", "unit1", "unit2", "future_hours"):
            descriptor_rows.append({"source": source, "outcome": outcome, "split": split, "variable": variable,
                                    **distribution(features[variable][mask])})
    save_csv(feature_dir / "coverage.csv", coverage_rows)
    save_csv(feature_dir / "distribution_summary.csv", distribution_rows)
    save_csv(feature_dir / "descriptor_summary.csv", descriptor_rows)
    flow_rows = []
    reasons = ["invalid_time_or_label", "record_starts_after_icu_hour_one", "insufficient_recorded_hours",
               "positive_label_by_baseline_end", "no_later_observation", "included"]
    for source in ("all", "A", "B"):
        subset = [p for p in records if source == "all" or p["source"] == source]
        for reason in reasons:
            patients = [p for p in subset if (cohort_exclusion(p) or "included") == reason]
            flow_rows.append({"source": source, "reason": reason, "patients": len(patients),
                              "ever_positive_patients": sum(p["ever_positive"] for p in patients)})
    save_csv(cohort_dir / "primary_cohort_flow.csv", flow_rows)
    cleaning = {
        "source_files_modified": 0, "hourly_values_clipped": 0, "zero_values_changed_to_missing": 0,
        "unit_conversions": 0, "hourly_imputed_values": 0,
        "parsing": "Numeric PSV values parsed as float64; literal NaN remains missing",
        "baseline_aggregation": "Observed-value median over ICU hours1..24; all-missing variables remain NaN",
        "baseline_hourly_cells": int(len(primary) * 24 * 34),
        "baseline_missing_hourly_cells": int(len(primary) * 24 * 34 - features["observed_counts"].sum()),
        "unmeasured_patient_variable_medians": int(np.isnan(features["medians"]).sum()),
        "imputed_selected_patient_medians": int(np.isnan(features["medians"][:, preprocessing["selected_indices"]]).sum()),
        "record_exclusions": "See reports/cohorts/primary_cohort_flow.csv; counts are mutually exclusive in audit order",
        "future_data": "Later records determine descriptive outcome and followup duration only; never feature values",
    }
    save_json(feature_dir / "cleaning_log.json", cleaning)
    checks = {
        "all_patient_manifest_rows": len(manifest), "unique_manifest_ids": len({r["patient_id"] for r in manifest}),
        "primary_patients": len(primary), "primary_later_positive": int(metadata["outcome"].sum()),
        "split_disjoint": not bool(set(metadata["patient_id"][metadata["split"] == "discovery"]) & set(metadata["patient_id"][metadata["split"] == "confirmation"])),
        "all_scaled_values_finite": bool(np.isfinite(x).all()),
        "max_abs_discovery_scaled_mean": float(np.abs(x[metadata["split"] == "discovery"].mean(axis=0)).max()),
        "max_abs_discovery_scaled_std_minus_one": float(np.abs(x[metadata["split"] == "discovery"].std(axis=0) - 1).max()),
        "raw_observed_counts_consistent": bool(np.array_equal(features["observed_counts"] == 0, np.isnan(features["medians"]))),
        "source_manifest_verified": audit["source_manifest_sha256"] == EXPECTED_MANIFEST,
        "future_hours_minimum": float(features["future_hours"].min()),
    }
    if not all(checks[k] for k in ("split_disjoint", "all_scaled_values_finite", "raw_observed_counts_consistent", "source_manifest_verified")):
        raise RuntimeError("Preparation integrity check failed")
    save_json(feature_dir / "checks.json", checks)
    summary = {"primary_patients": len(primary), "selected_features": preprocessing["selected_variables"],
               "discovery_patients": preprocessing["discovery_patients"], "confirmation_patients": preprocessing["confirmation_patients"],
               "seed": SEED, "confirmation_rounding": "floor(0.30 * stratum_n + 0.5), nearest integer with half-up ties",
               "split_order": "primary first then nonprimary, within each sourceA/B and outcome0/1; sorted patient IDs; one NumPy default_rng42 stream",
               "raw_source_manifest_sha256": EXPECTED_MANIFEST, "patient_split_sha256": split_hash,
               "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "artifacts": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in (derived / "primary_features.npz", derived / "prepared.npz")}}
    save_json(feature_dir / "summary.json", summary)
    save_json(cohort_dir / "split_metadata.json", {k: summary[k] for k in ("seed", "confirmation_rounding", "split_order", "raw_source_manifest_sha256", "patient_split_sha256")})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
