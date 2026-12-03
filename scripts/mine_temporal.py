"""Mine descriptive, matched temporal sequences before the first positive label.

Run after cohort and feature preparation: python scripts/mine_temporal.py
Only discovery primary-cohort baseline medians supply discretization boundaries.
The temporal windows themselves contain observed measurements before the reference.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np


VARIABLES = ("HR", "Resp", "MAP", "Temp", "O2Sat")
STATES = ("lower", "middle", "upper", "unknown")
SPLITS = ("discovery", "confirmation")
ROLES = ("case", "control")


@dataclass(frozen=True)
class Patient:
    patient_id: str
    source: str
    split: str
    first_hour: int
    last_hour: int
    first_positive: int | None
    first_positive_row: int | None
    time_valid: bool = True
    label_valid: bool = True

    @property
    def key(self):
        return self.source, self.patient_id


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"Explicit headers required for empty output: {path}")
        fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_bool(value):
    if str(value).lower() not in ("true", "false", "1", "0"):
        raise ValueError(f"Not a boolean: {value}")
    return str(value).lower() in ("true", "1")


def optional_int(value):
    return int(float(value)) if value not in (None, "") else None


def load_patients(audit_path, split_path):
    split_rows = read_csv(split_path)
    splits = {}
    for row in split_rows:
        key = row["source"], row["patient_id"]
        if key in splits or row["split"] not in SPLITS:
            raise ValueError(f"Invalid or duplicate split assignment: {key}")
        splits[key] = row["split"]
    patients = []
    seen = set()
    for row in read_csv(audit_path):
        key = row["source"], row["patient_id"]
        if key in seen or key not in splits:
            raise ValueError(f"Duplicate record or missing global split: {key}")
        seen.add(key)
        patients.append(Patient(
            patient_id=row["patient_id"], source=row["source"], split=splits[key],
            first_hour=int(float(row["first_iculos"])), last_hour=int(float(row["last_iculos"])),
            first_positive=optional_int(row["first_positive_iculos"]),
            first_positive_row=optional_int(row["first_positive_row"]),
            time_valid=as_bool(row["time_valid"]), label_valid=as_bool(row["label_valid"]),
        ))
    if seen != set(splits):
        raise ValueError("Global split manifest and audit patient sets differ")
    return patients


def match_cases(patients, seed=42, history=12):
    """Greedy exact source/time matching, one control use per global subset.

    Cases are processed by reference hour then patient ID within each source and
    split. Each selection is uniform among remaining eligible controls. Controls
    can have a later positive label and can appear once in a later case role.
    """
    rng = np.random.default_rng(seed)
    logs, pairs = [], []
    for split in SPLITS:
        for source in ("A", "B"):
            group = sorted((p for p in patients if p.split == split and p.source == source),
                           key=lambda p: p.patient_id)
            candidates = [p for p in group if p.time_valid and p.label_valid]
            starts = np.array([p.first_hour for p in candidates])
            ends = np.array([p.last_hour for p in candidates])
            positive = np.array([p.first_positive if p.first_positive is not None else np.inf for p in candidates])
            available = np.ones(len(candidates), dtype=bool)
            cases = sorted((p for p in group if p.first_positive is not None),
                           key=lambda p: (p.first_positive, p.patient_id))
            for case in cases:
                reference = case.first_positive
                log = {"source": source, "split": split, "case_id": case.patient_id,
                       "reference_hour": reference, "window_start": reference - history,
                       "window_end": reference - 1, "first_recorded_hour": case.first_hour,
                       "first_positive_row": case.first_positive_row,
                       "status": "unmatched", "reason": "", "control_id": "", "pair_id": ""}
                if not case.time_valid or not case.label_valid:
                    log["reason"] = "invalid_timing_or_label"
                elif case.first_positive_row is None or case.first_positive_row <= history or case.first_hour > reference - history:
                    log["reason"] = "insufficient_pre_reference_history"
                else:
                    eligible = np.flatnonzero(available & (starts <= reference - history) &
                                              (ends >= reference) & (positive > reference))
                    eligible = np.array([i for i in eligible if candidates[i].key != case.key], dtype=int)
                    if len(eligible) == 0:
                        log["reason"] = "no_unused_eligible_control"
                    else:
                        index = int(rng.choice(eligible))
                        available[index] = False
                        control = candidates[index]
                        pair_id = f"{split}_{source}_{case.patient_id}"
                        pair = {"pair_id": pair_id, "source": source, "split": split,
                                "case_id": case.patient_id, "control_id": control.patient_id,
                                "reference_hour": reference, "window_start": reference - history,
                                "window_end": reference - 1,
                                "control_first_positive_hour": control.first_positive,
                                "control_later_positive": control.first_positive is not None}
                        pairs.append(pair)
                        log.update(status="matched", reason="matched", control_id=control.patient_id, pair_id=pair_id)
                logs.append(log)
    for split in SPLITS:
        used = [(p["source"], p["control_id"]) for p in pairs if p["split"] == split]
        if len(used) != len(set(used)):
            raise AssertionError("A control was reused within a split")
    return pairs, logs


def read_record(path):
    raw = path.read_bytes()
    header = raw.splitlines()[0].decode("utf-8-sig").split("|")
    names = list(VARIABLES) + ["ICULOS", "SepsisLabel"]
    indices = [header.index(name) for name in names]
    data = np.loadtxt(io.BytesIO(raw), delimiter="|", skiprows=1, usecols=indices, ndmin=2)
    return data


def extract_window(data, reference, role, history=12):
    """Select exact past ICU hours; reference and later measurements are excluded."""
    times, labels = data[:, 5], data[:, 6]
    mask = (times >= reference - history) & (times < reference)
    expected = np.arange(reference - history, reference)
    if not np.array_equal(times[mask], expected):
        raise ValueError("The complete consecutive pre-reference window is unavailable")
    reference_rows = np.flatnonzero(times == reference)
    if len(reference_rows) != 1:
        raise ValueError("The reference hour must be recorded exactly once")
    if np.any(labels[times < reference] != 0):
        raise ValueError("A positive or missing label occurs before the reference")
    expected_label = 1 if role == "case" else 0
    if role not in ROLES or labels[reference_rows[0]] != expected_label:
        raise ValueError("The reference label is inconsistent with the assigned role")
    return data[mask, :5].copy()


def forward_fill_limited(values, maximum_gap=2):
    """Carry observed values forward within this window for at most two hours."""
    result = np.array(values, dtype=float, copy=True)
    for variable in range(result.shape[1]):
        last_index, last_value = None, None
        for hour in range(len(result)):
            if np.isfinite(values[hour, variable]):
                last_index, last_value = hour, values[hour, variable]
            elif last_index is not None and hour - last_index <= maximum_gap:
                result[hour, variable] = last_value
    return result


def bin_medians(windows):
    if windows.ndim != 3 or windows.shape[1] % 3:
        raise ValueError("Expected N windows, a multiple of three hours, and five variables")
    reshaped = windows.reshape(len(windows), windows.shape[1] // 3, 3, len(VARIABLES))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.where(np.isfinite(reshaped), reshaped, np.nan), axis=2)


def validate_edges(edges):
    if set(edges) != set(VARIABLES):
        raise ValueError("Expected frozen discovery edges for exactly the five temporal variables")
    result = np.array([edges[v] for v in VARIABLES], dtype=float)
    if result.shape != (5, 2) or not np.isfinite(result).all() or (result[:, 0] > result[:, 1]).any():
        raise ValueError("Discretization boundaries must be two finite nondecreasing values per variable")
    return result


def discretize(medians, edge_array):
    """lower <= q1, middle q1 < x <= q2, upper > q2; nonfinite = unknown."""
    result = np.full(medians.shape, 3, dtype=np.uint8)
    for i in range(5):
        finite = np.isfinite(medians[..., i])
        result[..., i][finite] = np.searchsorted(edge_array[i], medians[..., i][finite], side="left")
    return result


def enumerate_patterns(states):
    """Deduplicate consecutive-bin sequences within one patient-role window."""
    items = states + np.arange(len(VARIABLES))[None, :] * 4
    patterns = set()
    for length in (2, 3):
        for start in range(len(states) - length + 1):
            patterns.update(itertools.product(*(items[start + offset].tolist() for offset in range(length))))
    return patterns


def pattern_label(pattern):
    return " -> ".join(f"{VARIABLES[item // 4]}={STATES[item % 4]}" for item in pattern)


def pattern_id(pattern):
    return f"p{len(pattern)}_" + "_".join(f"{item:02}" for item in pattern)


def missingness_class(pattern):
    unknowns = sum(item % 4 == 3 for item in pattern)
    return "fully_observed" if unknowns == 0 else "all_unknown" if unknowns == len(pattern) else "mixed_unknown"


def count_patterns(states, metadata):
    counts = defaultdict(Counter)
    denominators = Counter()
    seen = set()
    for window, meta in zip(states, metadata):
        key = meta["split"], meta["role"], meta["source"], meta["patient_id"]
        if key in seen:
            raise ValueError("Each patient may contribute at most one window per role")
        seen.add(key)
        patterns = enumerate_patterns(window)
        for source in ("all", meta["source"]):
            group = (meta["split"], meta["role"], source)
            denominators[group] += 1
            counts[group].update(patterns)
    return counts, denominators


def select_patterns(counts, denominators):
    case_key, control_key = ("discovery", "case", "all"), ("discovery", "control", "all")
    n_case, n_control = denominators[case_key], denominators[control_key]
    if not n_case or n_case != n_control:
        raise ValueError("Discovery needs a nonempty one-to-one matched sample")
    minimum = max(20, math.ceil(0.05 * n_case))
    qualifying = [pattern for pattern, count in counts[case_key].items() if count >= minimum]
    ranking = lambda pattern: (-(counts[case_key][pattern] / n_case - counts[control_key][pattern] / n_control),
                               -counts[case_key][pattern], pattern_label(pattern))
    qualifying.sort(key=ranking)
    selected = [pattern for pattern in qualifying if missingness_class(pattern) == "fully_observed"][:10]
    observation_selected = [pattern for pattern in qualifying if missingness_class(pattern) != "fully_observed"][:10]
    return qualifying, selected, observation_selected, minimum


def pattern_rows(patterns, counts, denominators, selected, observation_selected, variant):
    rows = []
    for pattern in patterns:
        row = {"variant": variant, "pattern_id": pattern_id(pattern), "pattern": pattern_label(pattern),
               "length": len(pattern), "missingness_class": missingness_class(pattern),
               "selected_primary_display": pattern in selected,
               "selected_observation_display": pattern in observation_selected}
        for split in SPLITS:
            for role in ROLES:
                group = (split, role, "all")
                n = denominators[group]
                count = counts[group][pattern]
                row[f"{split}_{role}_count"] = count
                row[f"{split}_{role}_n"] = n
                row[f"{split}_{role}_support"] = count / n if n else None
            a, b = row[f"{split}_case_support"], row[f"{split}_control_support"]
            row[f"{split}_support_difference"] = a - b if a is not None and b is not None else None
        rows.append(row)
    return rows


def coverage_rows(windows, originals, metadata, variant):
    rows = []
    history = windows.shape[1]
    for split in SPLITS:
        for role in ROLES:
            for source in ("all", "A", "B"):
                selected = [i for i, m in enumerate(metadata) if m["split"] == split and m["role"] == role
                            and (source == "all" or m["source"] == source)]
                arr, original = windows[selected], originals[selected]
                for bin_index in range(history // 3):
                    start = bin_index * 3
                    for vi, variable in enumerate(VARIABLES):
                        finite = np.isfinite(arr[:, start:start + 3, vi])
                        observed = np.isfinite(original[:, start:start + 3, vi])
                        n = len(selected)
                        rows.append({"variant": variant, "split": split, "role": role, "source": source,
                                     "variable": variable, "bin_index": bin_index + 1,
                                     "relative_start_hour": start - history, "relative_end_hour": start + 2 - history,
                                     "patient_denominator": n, "hour_denominator": n * 3,
                                     "patients_with_any_finite_value": int(finite.any(axis=1).sum()),
                                     "patient_coverage_fraction": float(finite.any(axis=1).mean()) if n else None,
                                     "finite_values": int(finite.sum()), "original_observed_values": int(observed.sum()),
                                     "filled_values": int((finite & ~observed).sum())})
    return rows


def run_variant(variant, windows, originals, metadata, edge_array, output):
    medians = bin_medians(windows)
    states = discretize(medians, edge_array)
    counts, denominators = count_patterns(states, metadata)
    qualifying, selected, observation_selected, minimum = select_patterns(counts, denominators)
    rows = pattern_rows(qualifying, counts, denominators, selected, observation_selected, variant)
    fields = list(pattern_rows([(0, 0)], counts, denominators, [], [], variant)[0])
    write_csv(output / f"patterns_{variant}.csv", rows, fields)
    write_csv(output / f"selected_patterns_{variant}.csv", (r for r in rows if r["selected_primary_display"]), fields)
    write_csv(output / f"observation_patterns_{variant}.csv", (r for r in rows if r["selected_observation_display"]), fields)
    source_rows = []
    for pattern in qualifying:
        for split in SPLITS:
            for role in ROLES:
                for source in ("A", "B"):
                    group = (split, role, source)
                    n, count = denominators[group], counts[group][pattern]
                    source_rows.append({"variant": variant, "pattern_id": pattern_id(pattern), "source": source,
                                        "split": split, "role": role, "patient_count": count,
                                        "patient_denominator": n, "support": count / n if n else None})
    source_fields = ["variant", "pattern_id", "source", "split", "role", "patient_count", "patient_denominator", "support"]
    write_csv(output / f"pattern_counts_by_source_{variant}.csv", source_rows, source_fields)
    summary = {"variant": variant, "history_hours": int(windows.shape[1]),
               "matched_discovery_case_n": denominators[("discovery", "case", "all")],
               "minimum_case_count": minimum, "qualifying_patterns": len(qualifying),
               "qualifying_by_missingness_class": dict(Counter(missingness_class(p) for p in qualifying)),
               "selected_pattern_ids": [pattern_id(p) for p in selected],
               "selected_observation_pattern_ids": [pattern_id(p) for p in observation_selected],
               "total_filled_cells": int((np.isfinite(windows) & ~np.isfinite(originals)).sum()),
               "sequence_lengths": [2, 3] if windows.shape[1] >= 9 else [2],
               "pattern_search": "Consecutive bins only, one event per bin; lengths limited by available bins",
               "observed_pattern_count_in_discovery_cases": len(counts[("discovery", "case", "all")])}
    return summary, states, counts, denominators, selected, coverage_rows(windows, originals, metadata, variant)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "reports" / "temporal"
    output.mkdir(parents=True, exist_ok=True)
    audit_path = root / "reports" / "audit" / "patient_summary.csv"
    split_path = root / "reports" / "cohorts" / "patient_splits.csv"
    preprocessing_path = root / "reports" / "features" / "preprocessing.json"
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    edges = preprocessing["temporal_edges"]
    edge_array = validate_edges(edges)
    patients = load_patients(audit_path, split_path)
    pairs, logs = match_cases(patients)
    if not pairs:
        raise ValueError("No matched pairs available")
    write_csv(output / "case_matching.csv", logs)
    write_csv(output / "matched_pairs.csv", pairs)
    print(f"Matched {len(pairs):,} cases; reading unique matched records", flush=True)
    keys = sorted({(p["source"], p[f"{role}_id"]) for p in pairs for role in ROLES})
    paths = [root / "data" / f"training_set{source}" / f"{patient}.psv" for source, patient in keys]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = dict(zip(keys, executor.map(read_record, paths)))
    windows, metadata = [], []
    for pair in pairs:
        for role in ROLES:
            key = pair["source"], pair[f"{role}_id"]
            window = extract_window(records[key], pair["reference_hour"], role)
            windows.append(window)
            metadata.append({"pair_id": pair["pair_id"], "source": pair["source"], "split": pair["split"],
                             "patient_id": pair[f"{role}_id"], "role": role, "reference_hour": pair["reference_hour"],
                             "window_start": pair["window_start"], "window_end": pair["window_end"]})
    observed = np.array(windows)
    write_csv(output / "window_metadata.csv", metadata)
    del records
    filled = np.array([forward_fill_limited(window) for window in observed])
    variants = [("12h_observed", observed, observed), ("12h_ffill2h", filled, observed),
                ("6h_observed", observed[:, -6:], observed[:, -6:])]
    variant_results, summaries, coverage = {}, {}, []
    for name, values, originals in variants:
        result = run_variant(name, values, originals, metadata, edge_array, output)
        summary, states, counts, denominators, selected, cov = result
        summaries[name] = summary
        variant_results[name] = {"counts": counts, "denominators": denominators, "selected": selected, "states": states}
        coverage.extend(cov)
        print(f"{name}: {summary['qualifying_patterns']} qualifying patterns, minimum {summary['minimum_case_count']} discovery cases", flush=True)
    write_csv(output / "measurement_coverage.csv", coverage)
    primary_patterns = variant_results["12h_observed"]["selected"]
    sensitivity_rows = []
    for name, result in variant_results.items():
        applicable = [p for p in primary_patterns if len(p) <= result["states"].shape[1]]
        sensitivity_rows.extend(pattern_rows(applicable, result["counts"], result["denominators"], primary_patterns, [], name))
    sensitivity_fields = list(pattern_rows([(0, 0)], variant_results["12h_observed"]["counts"],
                                          variant_results["12h_observed"]["denominators"], [], [], "12h_observed")[0])
    write_csv(output / "primary_pattern_sensitivity.csv", sensitivity_rows, sensitivity_fields)
    overlap, groups = [], []
    for split in SPLITS:
        for source in ("all", "A", "B"):
            selected_pairs = [p for p in pairs if p["split"] == split and (source == "all" or p["source"] == source)]
            case_keys = {(p["source"], p["case_id"]) for p in selected_pairs}
            control_keys = {(p["source"], p["control_id"]) for p in selected_pairs}
            common = sorted(case_keys & control_keys)
            groups.append({"split": split, "source": source, "matched_cases": len(case_keys),
                           "matched_controls": len(control_keys), "patients_in_both_roles": len(common),
                           "unique_matched_patients": len(case_keys | control_keys),
                           "controls_with_later_positive_label": sum(p["control_later_positive"] for p in selected_pairs)})
            if source != "all":
                overlap.extend({"split": split, "source": s, "patient_id": pid} for s, pid in common)
    write_csv(output / "matching_summary.csv", groups)
    write_csv(output / "role_overlap.csv", overlap, ["split", "source", "patient_id"])
    excluded = Counter(log["reason"] for log in logs if log["status"] != "matched")
    audit_summary = json.loads((root / "reports" / "audit" / "summary.json").read_text(encoding="utf-8"))
    summary = {"seed": 42, "python_version": sys.version.split()[0], "numpy_version": np.__version__,
               "global_split_sha256": sha256_file(split_path), "preprocessing_sha256": sha256_file(preprocessing_path),
               "audit_patient_summary_sha256": sha256_file(audit_path), "script_sha256": sha256_file(Path(__file__)),
               "source_manifest_sha256": audit_summary["source_manifest_sha256"],
               "positive_records_screened": len(logs), "matched_pairs": len(pairs),
               "unmatched_reasons": dict(excluded), "matching_groups": groups, "temporal_edges": edges,
               "bin_boundary_semantics": "lower x<=q1; middle q1<x<=q2; upper x>q2; nonfinite unknown",
               "edge_source": "Frozen observed patient medians from the primary discovery baseline; no temporal or confirmation refitting",
               "matching": "One unused control per case, same source and global split, exact ICU reference hour, twelve preceding recorded hours, no positive label through reference",
               "case_order": "split discovery then confirmation; source A then B; ascending reference hour then patient ID",
               "control_reuse": "None within a split; a patient may occur once per role",
               "sequence_support": "At most one occurrence per patient per role, regardless of repeated subsequences",
               "selection": "Discovery case count threshold, then descending case-minus-control support, descending case count, lexical label; physiological and unknown-containing displays separate",
               "uncertainty": "Descriptive frequencies only; no inferential confidence intervals or population prevalence estimates",
               "sensitivities": "Same matched patients and references; forward fill at most two past hours within window; six-hour variant uses last six hours and permits only length-two patterns",
               "primary_sensitivity_omissions": "Primary length-three patterns have no six-hour entry because two three-hour bins cannot contain them",
               "variants": summaries}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    derived = root / "derived"
    derived.mkdir(exist_ok=True)
    np.savez_compressed(derived / "temporal_windows.npz", values=observed,
                        variables=np.array(VARIABLES), frozen_edges=edge_array,
                        states_12h_observed=variant_results["12h_observed"]["states"],
                        states_12h_ffill2h=variant_results["12h_ffill2h"]["states"],
                        states_6h_observed=variant_results["6h_observed"]["states"],
                        **{field: np.array([m[field] for m in metadata]) for field in metadata[0]})
    text = f"""# Temporal analysis decisions

The analysis matched {len(pairs):,} case records to one control each. Cases contribute the twelve ICU hours before their first positive challenge label. Controls have the same source, split, and reference ICU hour, with no positive label through that reference. Later-positive controls remain eligible. The first positive label is the temporal reference, not clinical onset.

The global patient split is reused unchanged. Cases are processed by ascending reference hour and patient ID within source and split, with seeded random control selection. A control is used at most once per split. Patients appearing in both roles are listed in `role_overlap.csv`. `case_matching.csv` records every positive record and every unmatched reason.

Each three-hour bin uses observed medians for HR, Resp, MAP, Temp, and O2Sat. Frozen tertiles come from primary discovery baseline patient medians. Values equal to the lower boundary enter the lower range; values equal to the upper boundary enter the middle range. Ranges describe the data and are not clinical normality categories. Unmeasured bins remain unknown.

Sequences contain one event from each of two or three consecutive bins. Support counts distinct patients within each role once, even when a sequence recurs. Patterns containing any unknown event are separated from fully observed physiological patterns. All-unknown and mixed-unknown patterns have separate labels.

The discovery threshold is max(20, ceiling(5% of matched discovery cases)). No threshold was relaxed. Displays rank qualifying discovery patterns by case-minus-control support, then case count and lexical pattern label. The ten fully observed display patterns are fixed before confirmation counts are considered. Observation-pattern displays use the same discovery-only rule separately.

The planned sensitivities keep matching fixed. One permits at most two hours of causal forward filling within each window. The other uses the last six hours, giving two bins and therefore only length-two patterns. Each variant's displays are discovery-selected. `primary_pattern_sensitivity.csv` also follows the primary display patterns across applicable variants; three-event patterns are inapplicable to six-hour windows and are omitted there rather than reported as zero.

This matched, potentially overlapping sample supports descriptive sequence frequencies. It does not estimate population label prevalence or establish causal or predictive clinical performance. No inferential confidence intervals are reported. Coverage tables retain both observed and filled counts.

## Reproduction

Run `python scripts/mine_temporal.py` after cohort and feature preparation. `summary.json` records seeds, package versions, frozen edges, input hashes, counts, and the source-manifest hash. Raw files remain unchanged. The saved NPZ contains the extracted observed windows and discrete states, with patient, role, split, and timing metadata.
"""
    (output / "decisions.md").write_text(text, encoding="utf-8")
    print(json.dumps({"matched_pairs": len(pairs), "unmatched_reasons": dict(excluded),
                      "groups": groups, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
