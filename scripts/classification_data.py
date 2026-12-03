"""Construct past-only hourly examples for an observed label-transition task.

The target is the first observed 0->1 SepsisLabel transition in the NEXT six
recorded hours. It is not a direct clinical-onset timestamp. This module does
not impute or fit a preprocessing transformation; model fitting must do that
within discovery. All NPY arrays can be loaded with allow_pickle=False.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import platform

import numpy as np

from audit_data import COLUMNS, INDEX

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 6
MAX_CARRY_HOURS = 24
PHYSIOLOGY = COLUMNS[:34]
FEATURE_NAMES = ([f"{v}__current" for v in PHYSIOLOGY]
                 + [f"{v}__locf24h" for v in PHYSIOLOGY]
                 + [f"{v}__recency24h" for v in PHYSIOLOGY]
                 + ["Age", "Gender"])
ARRAY_NAMES = ["X", "y", "patient_index", "current_iculos", "recorded_row",
               "observed_future_hours", "transition_distance", "patient_ids",
               "patient_source", "patient_split", "patient_ever_positive",
               "patient_first_positive_row", "patient_offsets"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_record(values):
    """Fail on ambiguous time or label ordering, rather than filling gaps."""
    if values.ndim != 2 or values.shape[1] != len(COLUMNS) or not len(values):
        raise ValueError("Expected at least one row and all 41 source columns")
    if np.isinf(values).any():
        raise ValueError("Infinite source value")
    times = values[:, INDEX["ICULOS"]]
    if not (np.isfinite(times).all() and (times >= 1).all()
            and np.equal(times, np.floor(times)).all()
            and np.equal(np.diff(times), 1).all()):
        raise ValueError("ICULOS must be consecutive positive integer hours")
    labels = values[:, INDEX["SepsisLabel"]]
    if not np.isin(labels, [0, 1]).all() or (np.diff(labels) < 0).any():
        raise ValueError("Labels must be observed binary values with no reversal")


def target_indices(hours, first_positive_index, horizon=HORIZON):
    """Return eligible zero-based t, target and observed follow-up duration.

    An event at t+1..t+horizon is sufficient to establish a positive target,
    even when the file ends before t+horizon. A negative needs every hour
    through t+horizon observed. Rows at/after the first positive are excluded.
    First-row positives do not establish an observed transition.
    """
    if hours < 1 or horizon < 1:
        raise ValueError("Record length and horizon must be positive")
    if first_positive_index is not None and not 0 <= first_positive_index < hours:
        raise ValueError("First-positive index outside record")
    if first_positive_index == 0:
        return (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16))
    risk_end = hours if first_positive_index is None else first_positive_index
    rows = np.arange(risk_end, dtype=np.int32)
    future = hours - rows - 1
    distance = np.full(len(rows), -1, dtype=np.int16)
    positive = np.zeros(len(rows), dtype=bool)
    if first_positive_index is not None:
        positive = first_positive_index - rows <= horizon
        distance[positive] = first_positive_index - rows[positive]
    eligible = positive | (future >= horizon)
    return rows[eligible], positive[eligible].astype(np.uint8), future[eligible], distance[eligible]


def causal_features(values, max_carry_hours=MAX_CARRY_HOURS):
    """Use current measurements and earlier measurements, never future rows.

    LOCF retains observations whose age is at most 24 hours, including an
    observation exactly 24 hours old. Recency is capped at 24 hours; it remains
    NaN until the variable is first observed. Age/Gender use their current-row
    source values, with no backward fill. No label is read here.
    """
    if values.ndim != 2 or values.shape[1] != len(COLUMNS):
        raise ValueError("Features require the original 41-column layout")
    if max_carry_hours < 0:
        raise ValueError("Carry horizon must be nonnegative")
    observed = values[:, :34]
    measured = np.isfinite(observed)
    positions = np.arange(len(values), dtype=np.int32)[:, None]
    latest = np.maximum.accumulate(np.where(measured, positions, -1), axis=0)
    safe_latest = np.maximum(latest, 0)
    times = values[:, INDEX["ICULOS"]]
    age = times[:, None] - times[safe_latest]
    locf = observed[safe_latest, np.arange(34)[None, :]].copy()
    locf[(latest < 0) | (age > max_carry_hours)] = np.nan
    recency = np.minimum(age, max_carry_hours)
    recency[latest < 0] = np.nan
    return np.column_stack((observed, locf, recency,
                            values[:, INDEX["Age"]], values[:, INDEX["Gender"]])).astype(np.float32)


def load_master(split_path, audit_path):
    with Path(split_path).open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    with Path(audit_path).open(encoding="utf-8", newline="") as handle:
        audit = {r["patient_id"]: r for r in csv.DictReader(handle)}
    ids = [r["patient_id"] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(audit):
        raise ValueError("Master split and audit must contain the same unique patients")
    result = []
    for row in sorted(records, key=lambda r: (r["source"], r["patient_id"])):
        detail = audit[row["patient_id"]]
        if row["source"] != detail["source"] or row["split"] not in {"discovery", "confirmation"}:
            raise ValueError("Invalid source or split membership")
        if detail["time_valid"] != "True" or detail["label_valid"] != "True":
            raise ValueError("Resolve structural audit failures before classification")
        first = int(detail["first_positive_row"]) - 1 if detail["first_positive_row"] else None
        if int(row["ever_positive"]) != int(first is not None):
            raise ValueError("Outcome discrepancy between audit and master manifest")
        result.append({**row, "hours": int(detail["hours"]), "first_positive_index": first,
                       "first_iculos": float(detail["first_iculos"]),
                       "last_iculos": float(detail["last_iculos"])})
    return result


def extract_patient(item):
    record, data_dir = item
    relative = f"training_set{record['source']}/{record['patient_id']}.psv"
    raw = (data_dir / relative).read_bytes()
    if raw.splitlines()[0].decode("utf-8-sig").strip().split("|") != COLUMNS:
        raise ValueError(f"Unexpected header: {relative}")
    values = np.loadtxt(io.BytesIO(raw), delimiter="|", skiprows=1, ndmin=2)
    validate_record(values)
    positive = np.flatnonzero(values[:, INDEX["SepsisLabel"]] == 1)
    first = int(positive[0]) if len(positive) else None
    if len(values) != record["hours"] or first != record["first_positive_index"]:
        raise ValueError(f"Raw record differs from audited eligibility: {relative}")
    if values[0, INDEX["ICULOS"]] != record["first_iculos"] or values[-1, INDEX["ICULOS"]] != record["last_iculos"]:
        raise ValueError(f"Raw time range differs from audit: {relative}")
    rows, target, future, distance = target_indices(len(values), first)
    features = causal_features(values)[rows]
    return {"relative_path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
            "rows": rows, "y": target, "future": future, "distance": distance,
            "X": features, "current_iculos": values[rows, INDEX["ICULOS"]]}


def load_dataset(cache_dir=None, mmap_mode="r"):
    """Load raw arrays. Patient split/source metadata index by patient_index."""
    cache_dir = Path(cache_dir) if cache_dir is not None else ROOT / "derived/classification"
    result = {name: np.load(cache_dir / f"{name}.npy", mmap_mode=mmap_mode, allow_pickle=False)
              for name in ARRAY_NAMES}
    result["feature_names"] = json.loads((cache_dir / "feature_names.json").read_text(encoding="utf-8"))
    result["metadata"] = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    if result["X"].shape[1] != len(result["feature_names"]):
        raise ValueError("Feature names do not match cached matrix")
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def build_dataset(root=ROOT, workers=8):
    root = Path(root)
    cache = root / "derived/classification"
    report = root / "reports/classification"
    cache.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    split_path = root / "reports/cohorts/patient_splits.csv"
    audit_path = root / "reports/audit/patient_summary.csv"
    audit_summary_path = root / "reports/audit/summary.json"
    audit_summary = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    records = load_master(split_path, audit_path)
    plan = [target_indices(r["hours"], r["first_positive_index"]) for r in records]
    offsets = np.concatenate(([0], np.cumsum([len(t[0]) for t in plan], dtype=np.int64)))
    n = int(offsets[-1])
    print(f"Preparing {n:,} hourly examples from {len(records):,} patients; {len(FEATURE_NAMES)} raw features", flush=True)
    arrays = {}
    specifications = {"X": (np.float32, (n, len(FEATURE_NAMES))), "y": (np.uint8, (n,)),
                      "patient_index": (np.int32, (n,)), "current_iculos": (np.float32, (n,)),
                      "recorded_row": (np.int32, (n,)), "observed_future_hours": (np.int32, (n,)),
                      "transition_distance": (np.int16, (n,))}
    for name, (dtype, shape) in specifications.items():
        arrays[name] = np.lib.format.open_memmap(cache / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
    patient_arrays = {
        "patient_ids": np.array([r["patient_id"] for r in records]),
        "patient_source": np.array([r["source"] for r in records]),
        "patient_split": np.array([r["split"] for r in records]),
        "patient_ever_positive": np.array([int(r["ever_positive"]) for r in records], dtype=np.uint8),
        "patient_first_positive_row": np.array([0 if r["first_positive_index"] is None else r["first_positive_index"] + 1 for r in records], dtype=np.int32),
        "patient_offsets": offsets,
    }
    for name, values in patient_arrays.items():
        np.save(cache / f"{name}.npy", values, allow_pickle=False)
    groups = {"all": Counter(), "discovery": Counter(), "confirmation": Counter(),
              "A": Counter(), "B": Counter(), **{f"{s}_{o}": Counter() for s in ("discovery", "confirmation") for o in ("A", "B")}}
    finite_counts = {k: np.zeros(len(FEATURE_NAMES), dtype=np.int64) for k in groups}
    patient_report = []
    manifest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(records), 128):
            batch = records[start:start + 128]
            extracted = pool.map(extract_patient, [(record, root / "data") for record in batch])
            for index, (record, item) in enumerate(zip(batch, extracted), start=start):
                expected = plan[index]
                if not all(np.array_equal(actual, wanted) for actual, wanted in zip(
                        (item["rows"], item["y"], item["future"], item["distance"]), expected)):
                    raise AssertionError("Parsed raw targets differ from audited planning")
                manifest.update(f"{item['relative_path']}\t{item['sha256']}\n".encode())
                lo, hi = map(int, offsets[index:index + 2])
                arrays["X"][lo:hi] = item["X"]
                arrays["y"][lo:hi] = item["y"]
                arrays["patient_index"][lo:hi] = index
                arrays["current_iculos"][lo:hi] = item["current_iculos"]
                arrays["recorded_row"][lo:hi] = item["rows"] + 1
                arrays["observed_future_hours"][lo:hi] = item["future"]
                arrays["transition_distance"][lo:hi] = item["distance"]
                positive_rows = int(item["y"].sum())
                partial_positive = int(((item["y"] == 1) & (item["future"] < HORIZON)).sum())
                first = record["first_positive_index"]
                at_risk = first if first is not None else record["hours"]
                stats = {"master_patients": 1, "eligible_patients": int(hi > lo),
                         "observable_transition_patients": int(first is not None and first > 0),
                         "first_row_positive_patients_excluded": int(first == 0),
                         "no_eligible_example_patients": int(hi == lo),
                         "hourly_examples": hi - lo, "positive_examples": positive_rows,
                         "negative_examples": hi - lo - positive_rows,
                         "positive_examples_with_incomplete_six_hour_followup": partial_positive,
                         "positive_examples_with_complete_six_hour_followup": positive_rows - partial_positive,
                         "at_risk_rows_excluded_incomplete_future_without_observed_transition": at_risk - (hi - lo),
                         "rows_at_or_after_first_positive_excluded": record["hours"] - at_risk,
                         "raw_rows": record["hours"]}
                key_list = ["all", record["split"], record["source"], f"{record['split']}_{record['source']}"]
                measured = np.isfinite(item["X"]).sum(axis=0)
                for key in key_list:
                    groups[key].update(stats)
                    finite_counts[key] += measured
                patient_report.append({"patient_index": index, "patient_id": record["patient_id"],
                    "source": record["source"], "split": record["split"], "hours": record["hours"],
                    "first_iculos": record["first_iculos"], "first_positive_row": "" if first is None else first + 1,
                    "observable_transition": int(first is not None and first > 0),
                    "eligible_rows": hi - lo, "positive_rows": positive_rows,
                    "negative_rows": hi - lo - positive_rows, "partial_followup_positive_rows": partial_positive})
            if start // 5000 != (start + len(batch)) // 5000:
                print(f"Parsed {start + len(batch):,}/{len(records):,} patients", flush=True)
    actual_manifest = manifest.hexdigest()
    if actual_manifest != audit_summary["source_manifest_sha256"]:
        raise AssertionError("Raw-source manifest changed since the audit")
    for values in arrays.values():
        values.flush()
    negative = arrays["y"] == 0
    positive = ~negative
    assert np.all(arrays["observed_future_hours"][negative] >= HORIZON)
    assert np.all((arrays["transition_distance"][positive] >= 1) & (arrays["transition_distance"][positive] <= HORIZON))
    assert np.all(arrays["transition_distance"][negative] == -1)
    assert len(set(patient_arrays["patient_ids"])) == len(records)
    assert all(groups[k]["positive_examples"] + groups[k]["negative_examples"] == groups[k]["hourly_examples"] for k in groups)
    with (report / "data_patients.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(patient_report[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(patient_report)
    with (report / "data_feature_coverage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", "feature", "observed_rows", "hourly_examples", "observed_fraction"], lineterminator="\n")
        writer.writeheader()
        for key, counts in finite_counts.items():
            denominator = groups[key]["hourly_examples"]
            for feature, count in zip(FEATURE_NAMES, counts):
                writer.writerow({"group": key, "feature": feature, "observed_rows": int(count),
                                 "hourly_examples": denominator, "observed_fraction": float(count / denominator) if denominator else 0})
    write_json(cache / "feature_names.json", FEATURE_NAMES)
    for counts in groups.values():
        counts["positive_example_fraction"] = counts["positive_examples"] / counts["hourly_examples"] if counts["hourly_examples"] else 0
    metadata = {
        "schema_version": 1, "task": "First observed 0-to-1 label transition within the next six recorded hours",
        "horizon_hours": HORIZON, "max_carry_hours": MAX_CARRY_HOURS,
        "shape": [n, len(FEATURE_NAMES)], "feature_names": FEATURE_NAMES,
        "feature_blocks": {"current_physiology": [0, 34], "locf_up_to_24_hours": [34, 68], "recency_capped_at_24_hours": [68, 102], "current_age_gender": [102, 104]},
        "missing_values": "NaN; no imputation or preprocessing fitted in dataset construction",
        "features_exclude": ["SepsisLabel", "source", "ICULOS", "recorded_row", "final_record_length", "future_followup", "transition_distance", "Unit1", "Unit2", "HospAdmTime"],
        "row_order": "source, patient_id, recorded hour; patient_index maps to master patient arrays",
        "target_policy": {
            "positive": "At-risk row t with first observed transition at t+1 through t+6, inclusive",
            "negative": "At-risk row t with all next six consecutive hours observed and no transition in those hours",
            "incomplete_followup": "An observed positive transition resolves the target immediately; otherwise an incomplete six-hour future is excluded",
            "first_row_positive": "Excluded: no observed 0-to-1 transition; all post-positive rows also excluded",
            "delayed_record_starts": "Allowed when observed ICU hours are consecutive; features never backfill unobserved history",
            "label_timing": "SepsisLabel is the challenge's operational label, already shifted relative to its defined sepsis onset; this is label-transition prediction",
        },
        "provenance": {"raw_source_manifest_sha256": actual_manifest,
            "patient_split_sha256": sha256(split_path), "audit_patient_summary_sha256": sha256(audit_path),
            "builder_sha256": sha256(Path(__file__)), "numpy": np.__version__, "python": platform.python_version()},
        "groups": {key: dict(counts) for key, counts in groups.items()},
        "arrays": {name: {"path": f"derived/classification/{name}.npy", "sha256": sha256(cache / f"{name}.npy")}
                   for name in ARRAY_NAMES},
        "limitations": [
            "Positive endpoints can be identified with shorter follow-up than negative endpoints; the counts are reported explicitly.",
            "Hourly examples within patients are correlated; all model validation and resampling must group by patient.",
            "Negative labels mean no observed transition within this six-hour window; the patient may have a transition later.",
            "Recency and missingness can encode differences in measurement practices between sources.",
        ],
    }
    write_json(cache / "metadata.json", metadata)
    write_json(report / "data_summary.json", metadata)
    checks = {"status": "passed", "raw_manifest_matches_audit": True,
              "split_manifest_reused_unchanged": True, "patients_unique_and_disjoint": True,
              "all_negatives_have_six_observed_future_hours": True,
              "positive_transition_distance_range": [int(arrays["transition_distance"][positive].min()), int(arrays["transition_distance"][positive].max())],
              "target_rows_match_audited_first_positive_timing": True,
              "metadata_only_arrays_not_in_feature_matrix": metadata["features_exclude"],
              "groups": metadata["groups"], "matrix_sha256": metadata["arrays"]["X"]["sha256"]}
    write_json(report / "data_checks.json", checks)
    print(json.dumps(metadata["groups"], indent=2), flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    build_dataset(arguments.root, arguments.workers)
