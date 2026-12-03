"""Audit every local PhysioNet 2019 PSV without modifying source files.

Run from the project root: python scripts/audit_data.py
Requires NumPy. Outputs are deterministic for unchanged inputs and NumPy version.
All variable summaries describe recorded values, before clinical range filtering.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np


COLUMNS = "HR O2Sat Temp SBP MAP DBP Resp EtCO2 BaseExcess HCO3 FiO2 pH PaCO2 SaO2 AST BUN Alkalinephos Calcium Chloride Creatinine Bilirubin_direct Glucose Lactate Magnesium Phosphate Potassium Bilirubin_total TroponinI Hct Hgb PTT WBC Fibrinogen Platelets Age Gender Unit1 Unit2 HospAdmTime ICULOS SepsisLabel".split()
INDEX = {name: i for i, name in enumerate(COLUMNS)}


class Variables:
    def __init__(self):
        self.patients = 0
        self.hours = 0
        self.missing = np.zeros(41, dtype=np.int64)
        self.nonfinite_nonmissing = np.zeros(41, dtype=np.int64)
        self.entirely_missing = np.zeros(41, dtype=np.int64)
        self.any_finite = np.zeros(41, dtype=np.int64)
        self.finite = np.zeros(41, dtype=np.int64)
        self.sums = np.zeros(41)
        self.minimum = np.full(41, np.inf)
        self.maximum = np.full(41, -np.inf)

    def add(self, values):
        self.patients += 1
        self.hours += len(values)
        missing = np.isnan(values)
        finite = np.isfinite(values)
        self.missing += missing.sum(axis=0)
        self.nonfinite_nonmissing += (~finite & ~missing).sum(axis=0)
        self.entirely_missing += missing.all(axis=0)
        self.any_finite += finite.any(axis=0)
        self.finite += finite.sum(axis=0)
        self.sums += np.where(finite, values, 0).sum(axis=0)
        self.minimum = np.minimum(self.minimum, np.where(finite, values, np.inf).min(axis=0))
        self.maximum = np.maximum(self.maximum, np.where(finite, values, -np.inf).max(axis=0))

    def rows(self, source, status):
        for i, variable in enumerate(COLUMNS):
            yield {
                "source": source, "ever_positive_status": status, "variable": variable,
                "patients_denominator": self.patients, "hours_denominator": self.hours,
                "missing_hours": int(self.missing[i]),
                "missing_hour_fraction": float(self.missing[i] / self.hours) if self.hours else None,
                "entirely_missing_patients": int(self.entirely_missing[i]),
                "entirely_missing_patient_fraction": float(self.entirely_missing[i] / self.patients) if self.patients else None,
                "patients_with_any_finite_value": int(self.any_finite[i]),
                "patient_finite_coverage_fraction": float(self.any_finite[i] / self.patients) if self.patients else None,
                "finite_hours": int(self.finite[i]),
                "infinite_hours": int(self.nonfinite_nonmissing[i]),
                "minimum_recorded": float(self.minimum[i]) if self.finite[i] else None,
                "maximum_recorded": float(self.maximum[i]) if self.finite[i] else None,
                "mean_recorded": float(self.sums[i] / self.finite[i]) if self.finite[i] else None,
            }


def quantiles(values):
    if not values:
        return {k: None for k in ("minimum", "p25", "median", "p75", "maximum")}
    return dict(zip(("minimum", "p25", "median", "p75", "maximum"),
                    (float(v) for v in np.percentile(values, [0, 25, 50, 75, 100]))))


def finite_number(value):
    return float(value) if np.isfinite(value) else None


def cohort_counts(records, window, followup=None, reference="icu", require_later_observation=False):
    out = Counter()
    for p in records:
        out["patients_screened"] += 1
        if not p["time_valid"] or not p["label_valid"]:
            out["excluded_invalid_time_or_label"] += 1
            continue
        if reference == "icu" and p["first_iculos"] != 1:
            out["excluded_record_starts_after_icu_hour_one"] += 1
            continue
        if p["hours"] < (followup or window):
            out["excluded_insufficient_recorded_hours"] += 1
            continue
        first = p["first_positive_iculos"] if reference == "icu" else p["first_positive_row"]
        if first is not None and first <= window:
            out["excluded_positive_label_by_window_end"] += 1
            continue
        if require_later_observation and p["hours"] <= window:
            out["excluded_no_later_observation"] += 1
            continue
        out["eligible_patients"] += 1
        if p["ever_positive"]:
            out["eligible_ever_positive"] += 1
        else:
            out["eligible_never_positive"] += 1
        if followup:
            if first is not None and window < first <= followup:
                out["positive_in_followup_window"] += 1
            else:
                out["negative_in_followup_window"] += 1
                if first is not None and first > followup:
                    out["negative_in_followup_but_positive_later"] += 1
    keys = ["patients_screened", "excluded_invalid_time_or_label", "excluded_record_starts_after_icu_hour_one", "excluded_insufficient_recorded_hours",
            "excluded_positive_label_by_window_end", "eligible_patients", "eligible_ever_positive", "eligible_never_positive"]
    if followup:
        keys += ["positive_in_followup_window", "negative_in_followup_window", "negative_in_followup_but_positive_later"]
    if require_later_observation:
        keys += ["excluded_no_later_observation"]
    return {"baseline_window_hours": window, "required_followup_hour": followup,
            "requires_at_least_one_later_observed_hour": require_later_observation,
            "time_reference": "ICU hour" if reference == "icu" else "recorded row (first observation is row1)",
            "exclusion_order": "invalid time or label, starts after ICU hour one (ICU-reference only), insufficient hours, positive label by baseline end, no later observation (when required)",
            **{key: out[key] for key in keys}}


def summarize(records):
    positive = [p for p in records if p["ever_positive"]]
    hours = sum(p["hours"] for p in records)
    positive_hours = sum(p["positive_hours"] for p in records)
    first = [p["first_positive_iculos"] for p in positive if p["first_positive_iculos"] is not None]
    first_counts = Counter()
    for p in positive:
        t = p["first_positive_iculos"]
        if t is None:
            key = "unknown_iculos"
        elif t == 1:
            key = "hour_1"
        elif t <= 6:
            key = "hours_2_to_6"
        elif t <= 12:
            key = "hours_7_to_12"
        elif t <= 24:
            key = "hours_13_to_24"
        elif t <= 48:
            key = "hours_25_to_48"
        else:
            key = "after_hour_48"
        first_counts[key] += 1
    return {
        "patients": len(records), "hours": hours,
        "ever_positive_patients": len(positive), "never_positive_patients": len(records) - len(positive),
        "ever_positive_patient_fraction": len(positive) / len(records) if records else None,
        "positive_hours": positive_hours,
        "positive_hour_fraction": positive_hours / hours if hours else None,
        "recorded_hours_per_patient": quantiles([p["hours"] for p in records]),
        "recorded_hours_ever_positive": quantiles([p["hours"] for p in positive]),
        "recorded_hours_never_positive": quantiles([p["hours"] for p in records if not p["ever_positive"]]),
        "first_positive_iculos": quantiles(first),
        "positive_on_first_observed_row": sum(p["first_positive_row"] == 1 for p in positive),
        "records_starting_after_icu_hour_one": sum(p["first_iculos"] > 1 for p in records if p["first_iculos"] is not None),
        "first_recorded_iculos": quantiles([p["first_iculos"] for p in records if p["first_iculos"] is not None]),
        "first_recorded_iculos_ever_positive": quantiles([p["first_iculos"] for p in positive if p["first_iculos"] is not None]),
        "first_recorded_iculos_never_positive": quantiles([p["first_iculos"] for p in records if not p["ever_positive"] and p["first_iculos"] is not None]),
        "positive_hours_per_positive_patient": quantiles([p["positive_hours"] for p in positive]),
        "positive_hour_count_distribution": dict(sorted(Counter(p["positive_hours"] for p in positive).items())),
        "recorded_hours_from_first_positive_to_end_inclusive": quantiles([p["hours"] - p["first_positive_row"] + 1 for p in positive]),
        "positive_patients_with_at_most_12_positive_hours": sum(p["positive_hours"] <= 12 for p in positive),
        "positive_patients_with_at_most_12_positive_hours_fraction": sum(p["positive_hours"] <= 12 for p in positive) / len(positive) if positive else None,
        "first_positive_hour_counts": dict(sorted(first_counts.items())),
        "candidate_cohorts": {
            "first_12_hours": cohort_counts(records, 12),
            "first_24_hours": cohort_counts(records, 24),
            "first_24_hours_with_followup": cohort_counts(records, 24, require_later_observation=True),
            "first_24_recorded_hours": cohort_counts(records, 24, reference="observed"),
            "baseline_24_followup_48": cohort_counts(records, 24, 48),
        },
        "temporal_case_12h": {
            "window_hours": 12,
            "definition": "12 recorded hours immediately before the first positive label, excluding the first positive row; delayed starts allowed if preceding history is complete",
            "positive_patients_screened": len(positive),
            "eligible_positive_patients": sum(p["time_valid"] and p["label_valid"] and p["first_positive_row"] > 12 for p in positive),
            "excluded_invalid_time_or_label": sum(not (p["time_valid"] and p["label_valid"]) for p in positive),
            "excluded_insufficient_prelabel_history": sum(p["time_valid"] and p["label_valid"] and p["first_positive_row"] <= 12 for p in positive),
        },
    }


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_files(paths):
    """Prefetch small batches, preserving sorted aggregation order and low memory."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(paths), 128):
            batch = paths[start:start + 128]
            for path, raw in zip(batch, pool.map(Path.read_bytes, batch)):
                yield path, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=root / "reports" / "audit")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variables = defaultdict(Variables)
    baseline_variables = defaultdict(Variables)
    bounded_variables = defaultdict(Variables)
    records = []
    anomalies = Counter()
    examples = defaultdict(list)
    identities = {}
    hashes = {}
    manifest = hashlib.sha256()
    source_files = Counter()
    total_bytes = 0

    def flag(name, path, detail=""):
        anomalies[name] += 1
        if len(examples[name]) < 20:
            examples[name].append({"file": str(path.relative_to(args.data_dir)), "detail": detail})

    for source in ("A", "B"):
        paths = sorted((args.data_dir / f"training_set{source}").rglob("*.psv"))
        if not paths:
            raise SystemExit(f"No PSV files found for source {source}")
        for path, raw in read_files(paths):
            source_files[source] += 1
            total_bytes += len(raw)
            digest = hashlib.sha256(raw).hexdigest()
            rel = path.relative_to(args.data_dir).as_posix()
            manifest.update(f"{rel}\t{digest}\n".encode())
            if path.stem in identities:
                flag("duplicate_patient_id", path, identities[path.stem])
            identities[path.stem] = rel
            if digest in hashes:
                flag("identical_file_content", path, hashes[digest])
            hashes[digest] = rel
            if not raw.strip():
                flag("empty_file", path)
                continue
            if raw.splitlines()[0].decode("utf-8-sig").strip().split("|") != COLUMNS:
                flag("unexpected_header", path)
                continue
            try:
                values = np.loadtxt(io.BytesIO(raw), delimiter="|", skiprows=1, ndmin=2)
            except (ValueError, UnicodeError) as exc:
                flag("numeric_parse_failure", path, str(exc))
                continue
            if values.shape[1] != 41 or not len(values):
                flag("unexpected_dimensions", path, str(values.shape))
                continue
            if np.isinf(values).any():
                flag("infinite_numeric_values", path, str(int(np.isinf(values).sum())))
            times = values[:, INDEX["ICULOS"]]
            labels = values[:, INDEX["SepsisLabel"]]
            time_valid = bool(np.isfinite(times).all() and (times >= 1).all()
                              and np.array_equal(times, np.floor(times))
                              and np.array_equal(np.diff(times), np.ones(len(times) - 1)))
            if not time_valid:
                flag("invalid_or_noncontiguous_iculos", path, f"first={times[0]}, last={times[-1]}, rows={len(values)}")
            label_valid = bool(np.isin(labels, [0, 1]).all())
            if not label_valid:
                flag("invalid_or_missing_label", path)
            if (np.diff(labels) < 0).any():
                flag("label_reversal", path)
                label_valid = False
            for column in ("Age", "Gender", "HospAdmTime"):
                observed = values[:, INDEX[column]]
                observed = observed[np.isfinite(observed)]
                if len(np.unique(observed)) > 1:
                    flag(f"nonconstant_{column}", path)
            for column in ("Gender", "Unit1", "Unit2"):
                observed = values[:, INDEX[column]]
                if (~np.isnan(observed) & ~np.isin(observed, [0, 1])).any():
                    flag(f"invalid_{column}_code", path)
            if ((values[:, INDEX["Unit1"]] == 1) & (values[:, INDEX["Unit2"]] == 1)).any():
                flag("both_units_one", path)
            indices = np.flatnonzero(labels == 1)
            ever = bool(len(indices))
            first_index = int(indices[0]) if ever else None
            p = {
                "patient_id": path.stem, "source": source, "hours": len(values),
                "first_iculos": finite_number(times[0]), "last_iculos": finite_number(times[-1]),
                "ever_positive": ever,
                "first_positive_iculos": finite_number(times[first_index]) if ever else None,
                "first_positive_row": first_index + 1 if ever else None,
                "positive_hours": int(len(indices)), "time_valid": time_valid, "label_valid": label_valid,
            }
            records.append(p)
            status = "positive" if ever else "negative"
            for group in (("all", "all"), (source, "all"), ("all", status), (source, status)):
                variables[group].add(values)
            if (time_valid and times[0] == 1 and label_valid and len(values) >= 24
                    and (not ever or p["first_positive_iculos"] > 24)):
                for group in (("all", "all"), (source, "all"), ("all", status), (source, status)):
                    baseline_variables[group].add(values[:24])
                if len(values) >= 48:
                    bounded_status = "positive" if ever and p["first_positive_iculos"] <= 48 else "negative"
                    for group in (("all", "all"), (source, "all"), ("all", bounded_status), (source, bounded_status)):
                        bounded_variables[group].add(values[:24])
            if sum(source_files.values()) % 5000 == 0:
                print(f"Audited {sum(source_files.values()):,} files", flush=True)

    summary = {
        "description": "All local PSV files, raw recorded values without imputation or clinical filtering",
        "patient_status_definition": "ever_positive means at least one SepsisLabel=1 anywhere in the observed record",
        "hour_definition": "one PSV data row; valid ICULOS is a contiguous sequence of positive integers, which may begin after hour 1",
        "missing_definition": "NaN is missing; infinity is an anomaly and excluded from finite-value summaries",
        "first_positive_definition": "first SepsisLabel=1, NOT the clinical sepsis onset; challenge labels start six hours early",
        "cohort_note": "ICU-reference candidate cohorts require recorded ICU hours1..window (and through48 if bounded). Delayed starts are excluded for incomplete baseline, NOT corrupt data. The explicitly named recorded-row alternative permits delayed starts and uses row indices. Value anomalies are reported without silent filtering.",
        "quantiles_method": "NumPy percentile with default linear interpolation; patient lengths and first positive times are exact",
        "numpy_version": np.__version__, "python_version": sys.version.split()[0],
        "source_file_counts": dict(source_files), "files_discovered": sum(source_files.values()),
        "files_parsed": len(records), "total_source_bytes": total_bytes,
        "source_manifest_sha256": manifest.hexdigest(), "columns": COLUMNS,
        "overall": summarize(records),
        "by_source": {source: summarize([p for p in records if p["source"] == source]) for source in ("A", "B")},
        "anomaly_counts": dict(sorted(anomalies.items())),
        "anomaly_examples": dict(sorted(examples.items())),
        "checks_performed": ["41 exact ordered header names", "numeric table parsing", "nonempty 41-column rows",
                             "no infinite values", "ICULOS contiguous positive integer hours; delayed first recorded hour described separately",
                             "nonmissing binary labels", "no positive-to-negative label reversal",
                             "Age Gender HospAdmTime constant within patient", "Gender Unit1 Unit2 codes in 0/1/NaN",
                             "Unit1 and Unit2 not simultaneously one", "unique patient filename stems", "unique file SHA256 hashes"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "patient_summary.csv", records)
    write_csv(args.output_dir / "variable_summary.csv",
              (row for (source, status), acc in sorted(variables.items()) for row in acc.rows(source, status)))
    write_csv(args.output_dir / "first24_variable_coverage.csv",
              (row for (source, status), acc in sorted(baseline_variables.items()) for row in acc.rows(source, status)))
    bounded_rows = []
    for (source, status), acc in sorted(bounded_variables.items()):
        for row in acc.rows(source, status):
            row["positive_label_hours25_to48_status"] = row.pop("ever_positive_status")
            bounded_rows.append(row)
    write_csv(args.output_dir / "baseline24_followup48_variable_coverage.csv", bounded_rows)
    print(json.dumps({"overall": summary["overall"], "anomaly_counts": summary["anomaly_counts"],
                      "output_dir": str(args.output_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
