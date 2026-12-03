"""Execute isolated extended-feature and no-follow-up-cohort sensitivities."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_data import COLUMNS, INDEX
from prepare_data import load_patients, cohort_exclusion
from secondary_models import run_variant, save_json, write_csv, clean

VITALS = ("HR", "O2Sat", "Temp", "MAP", "Resp")
EXPECTED_RAW_MANIFEST = "15703baf9b00003e3bbbc814c7bd78e95f85761cc29a93ace4ae66b38d95c241"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observed_summary(hours, values):
    """Linear quantiles and OLS on actual observed times, with no gap filling."""
    hours, values = np.asarray(hours, float), np.asarray(values, float)
    valid = np.isfinite(hours) & np.isfinite(values)
    t, y = hours[valid], values[valid]
    count = len(y)
    result = {"count": count, "median": np.median(y) if count else np.nan,
              "q25": np.nan, "q75": np.nan, "iqr": np.nan,
              "slope_per_hour": np.nan, "slope_intercept": np.nan}
    if count >= 3:
        result["q25"], result["q75"] = np.quantile(y, [.25, .75])
        result["iqr"] = result["q75"] - result["q25"]
    if count >= 3 and len(np.unique(t)) >= 3:
        centered_t = t - t.mean()
        result["slope_per_hour"] = (centered_t @ (y - y.mean())) / (centered_t @ centered_t)
        result["slope_intercept"] = y.mean() - result["slope_per_hour"] * t.mean()
    return result


def extract_baseline(values):
    """The same baseline is accepted with or without a later observation."""
    if values.ndim != 2 or values.shape[1] != 41 or len(values) < 24:
        raise ValueError("Expected 41 columns and at least 24 rows")
    baseline = values[:24]
    if not np.array_equal(baseline[:, INDEX["ICULOS"]], np.arange(1, 25)):
        raise ValueError("Expected contiguous ICU hours 1..24")
    if not np.all(baseline[:, INDEX["SepsisLabel"]] == 0):
        raise ValueError("Positive first-day label is ineligible")
    raw = baseline[:, :34]
    if np.isinf(raw).any():
        raise ValueError("Infinite raw value requires review")
    counts = np.isfinite(raw).sum(axis=0)
    medians = np.full(34, np.nan)
    medians[counts > 0] = np.nanmedian(raw[:, counts > 0], axis=0)
    details = [observed_summary(baseline[:, INDEX["ICULOS"]], baseline[:, INDEX[v]]) for v in VITALS]
    extra = np.array([d[key] for key in ("iqr", "slope_per_hour") for d in details])
    extra_counts = np.array([d["count"] for _ in range(2) for d in details])
    return {"medians": medians, "observed_counts": counts, "extra": extra, "extra_counts": extra_counts,
            "age": baseline[0, INDEX["Age"]], "gender": baseline[0, INDEX["Gender"]],
            "unit1": baseline[0, INDEX["Unit1"]], "unit2": baseline[0, INDEX["Unit2"]],
            "hr": baseline[:, INDEX["HR"]]}


def read_one(item):
    root, patient = item
    path = root / "data" / f"training_set{patient['source']}" / f"{patient['patient_id']}.psv"
    with path.open(encoding="utf-8") as handle:
        header = handle.readline().strip().split("|")
        if header != COLUMNS:
            raise ValueError(f"Header mismatch: {path}")
        values = np.loadtxt(handle, delimiter="|", max_rows=24, ndmin=2)
    return extract_baseline(values)


def write_decisions(report_dir):
    text = """# Secondary profile analyses: decisions fixed before fitting

These exploratory analyses preserve the primary cohort, fitted results, and the global patient split. All models are fitted in discovery; confirmation is assigned by frozen parameters. No outcome, confirmation distribution, or confirmation metric selects features or k.

## Extended representation

Keep the 16 original selected physiological medians as candidates and add interquartile range and ordinary least squares slope for HR, O2Sat, Temp, MAP and Resp. All observations come from recorded ICU hours 1–24. IQR uses NumPy linear Q75 minus Q25 and needs at least three finite observations. Slope uses actual observed ICU hours, needs at least three distinct observed times, and has units per hour. No interpolation, forward filling, clipping, winsorization, or clinical thresholding is applied. Sparse summaries remain NaN. Counts of original observed measurements are retained. The three-observation rule is a documented routine implementation decision, not an outcome-tuned choice. Candidate features require at least 70% availability in each discovery source; pooled discovery median imputation and mean/SD scaling (ddof=0) follow, dropping zero variance. Subsamples refit all preprocessing and PCA.

## Expanded unsupervised cohort

Add only the 665 records that satisfy the full first-day baseline and stop at ICU hour 24. These have no later observation: their future outcome is UNKNOWN (NaN), never relabeled negative. Use all 34 physiological median candidates and independently reapply 70% discovery coverage per source. Existing global discovery/confirmation assignments are reused for every patient. Physiological/source descriptions can include all 23,881; positive fractions and their bootstrap intervals include only the 23,216 patients with eligible known future outcomes. Report missing outcome counts in every cluster. Compare assignments with the primary analysis only on common IDs within the same split.

## Shared fitting and comparison

PCA retains at least 80% discovery variance. K-means considers k=2..6 with 20 initializations each, seed 42. Thirty independently seeded 80% discovery subsamples refit coverage, imputation, scaling, PCA and every candidate model. Select k by equal mean rank of discovery silhouette (fixed random sample up to 5,000 patients), median subsample ARI, and smallest-cluster fraction; lower k breaks exact rank ties. Confirmation silhouette uses the full confirmation subset and is descriptive only. Report source ARI and within-source/common-patient ARI to the primary assignments. Profile contrasts select the three largest standardized discovery median ranges and use exploratory 1,000-resample patient bootstrap intervals, without multiplicity correction. These reused data provide sensitivity evidence, not new hospital validation or predictive accuracy.

## Reproducibility

Extraction caches retain raw medians, additional summaries, counts, IDs and frozen splits. Input file hashes and the audited raw manifest identify provenance. Engine checkpoints use a signature over input arrays, engine/numerics code, parameters and numerical-library versions. Checkpoint reuse cannot cross signatures. The explanatory HR record is the first sorted discovery patient with at least three observed first-day HR values; selection never inspects outcomes.

Preprocessing comparisons retain exact numerical differences in CSV. A difference is classified as substantive only when its absolute magnitude exceeds 1e-12 plus 1e-10 times the absolute primary parameter. Smaller differences can result from floating-point reduction order when the feature matrix layout changes. This reporting tolerance does not alter fitted values, distances, model selection, or assignments.
"""
    (report_dir / "decisions.md").write_text(text, encoding="utf-8")


def extract_all(root, report_dir, cache_dir, workers=8):
    audit = json.loads((root / "reports/audit/summary.json").read_text())
    if audit["source_manifest_sha256"] != EXPECTED_RAW_MANIFEST:
        raise ValueError("Audited raw manifest differs")
    input_paths = ["derived/primary_features.npz", "reports/cohorts/patient_splits.csv",
                   "reports/audit/patient_summary.csv", "reports/features/preprocessing.json"]
    provenance = {"raw_manifest_sha256": EXPECTED_RAW_MANIFEST,
                  "inputs_sha256": {p: sha256(root / p) for p in input_paths},
                  "extraction_code_sha256": sha256(__file__),
                  "policy": "First24 observed rows with ICU1..24 and label0; IQR/slope require3 observations; no filling"}
    with np.load(root / "derived/primary_features.npz", allow_pickle=False) as z:
        primary = {k: z[k].copy() for k in z.files}
    with (root / "reports/cohorts/patient_splits.csv").open(newline="", encoding="utf-8") as h:
        master = {r["patient_id"]: r for r in csv.DictReader(h)}
    patients = load_patients(root / "reports/audit/patient_summary.csv")
    selected = [p for p in patients if cohort_exclusion(p) in (None, "no_later_observation")]
    additions = [p for p in selected if cohort_exclusion(p) == "no_later_observation"]
    assert len(primary["patient_id"]) == 23216 and len(selected) == 23881 and len(additions) == 665
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    extract_dir = cache_dir / "extraction" / signature[:20]
    extract_dir.mkdir(parents=True, exist_ok=True)
    data_path = extract_dir / "baseline.npz"
    if data_path.exists():
        with np.load(data_path, allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
    else:
        arrays = {"patient_id": np.array([p["patient_id"] for p in selected]),
                  "source": np.array([p["source"] for p in selected]),
                  "split": np.array([master[p["patient_id"]]["split"] for p in selected]),
                  "outcome": np.array([float(p["ever_positive"]) if cohort_exclusion(p) is None else np.nan for p in selected]),
                  "future_hours": np.array([p["hours"] - 24 for p in selected]),
                  "medians": np.full((len(selected), 34), np.nan),
                  "observed_counts": np.zeros((len(selected), 34), dtype=np.int16),
                  "extra": np.full((len(selected), 10), np.nan),
                  "extra_counts": np.zeros((len(selected), 10), dtype=np.int16),
                  "hr": np.full((len(selected), 24), np.nan)}
        for key in ("age", "gender", "unit1", "unit2"):
            arrays[key] = np.full(len(selected), np.nan)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for begin in range(0, len(selected), 256):
                batch = selected[begin:begin + 256]
                for i, result in enumerate(pool.map(read_one, [(root, p) for p in batch]), begin):
                    for key, value in result.items():
                        arrays[key][i] = value
                if begin % 2560 == 0:
                    print(f"Secondary extraction: {min(begin + len(batch), len(selected))}/{len(selected)}", flush=True)
        np.savez_compressed(data_path, **arrays)
    save_json(extract_dir / "provenance.json", {"signature": signature, **provenance})
    (extract_dir / "extractor_source.py").write_bytes(Path(__file__).read_bytes())
    save_json(report_dir / "extraction_provenance.json", {"signature": signature, "cache": data_path.relative_to(root).as_posix(), **provenance})
    primary_mask = np.isfinite(arrays["outcome"])
    np.testing.assert_array_equal(arrays["patient_id"][primary_mask], primary["patient_id"])
    for key in ("medians", "observed_counts", "age", "gender", "split", "source", "future_hours"):
        if arrays[key].dtype.kind in "fiu":
            np.testing.assert_allclose(arrays[key][primary_mask], primary[key], rtol=0, atol=0, equal_nan=True)
        else:
            np.testing.assert_array_equal(arrays[key][primary_mask], primary[key])
    assert np.isnan(arrays["outcome"][~primary_mask]).all()
    assert (arrays["future_hours"][~primary_mask] == 0).all()
    write_csv(report_dir / "added_patients.csv", ({"patient_id": pid, "source": source, "split": split, "outcome": None,
               "outcome_status": "unknown_no_later_observation", "baseline_hours": 24}
              for pid, source, split in zip(arrays["patient_id"][~primary_mask], arrays["source"][~primary_mask], arrays["split"][~primary_mask])))
    example_i = next(i for i in range(len(arrays["patient_id"]))
                     if primary_mask[i] and arrays["split"][i] == "discovery" and np.isfinite(arrays["hr"][i]).sum() >= 3)
    hr = arrays["hr"][example_i]
    description = observed_summary(np.arange(1, 25), hr)
    save_json(report_dir / "explanation_example.json", {
        "patient_id": arrays["patient_id"][example_i], "source": arrays["source"][example_i],
        "split": "discovery", "variable": "HR", "unit": "bpm",
        "selection_policy": "First source/ID-sorted PRIMARY discovery patient with >=3 finite first-day HR observations; outcome not inspected",
        "gap_policy": "Only observed values and their actual ICU hours; no interpolation or forward filling",
        "fitting_policy": "Linear Q25/Q75; IQR and OLS slope require >=3 observed values; slope also >=3 distinct times",
        "observations": [{"hour": i + 1, "value": v} for i, v in enumerate(hr) if np.isfinite(v)], **description})
    save_json(report_dir / "extraction_checks.json", {
        "expanded_patients": len(selected), "primary_patients": int(primary_mask.sum()), "added_patients": int((~primary_mask).sum()),
        "raw_primary_features_reproduced_exactly": True, "primary_splits_reused_exactly": True,
        "added_outcomes_all_unknown": True, "added_future_hours_all_zero": True,
        "global_split_manifest_unchanged": sha256(root / "reports/cohorts/patient_splits.csv") == provenance["inputs_sha256"]["reports/cohorts/patient_splits.csv"],
        "added_counts": [{"source": s, "split": sp, "patients": int(((arrays["source"] == s) & (arrays["split"] == sp) & ~primary_mask).sum())}
                         for s in ("A", "B") for sp in ("discovery", "confirmation")],
        "no_future_values_used": "Reader max_rows=24; baseline assertion ICU1..24"})
    return arrays, primary_mask, provenance


def preprocessing_differences(root, output_dir):
    primary = json.loads((root / "reports/features/preprocessing.json").read_text())
    secondary = json.loads((output_dir / "preprocessing.json").read_text())
    rows = []
    for name in sorted(set(primary["selected_variables"]) | set(secondary["selected_variables"])):
        p = primary["selected_variables"].index(name) if name in primary["selected_variables"] else None
        s = secondary["selected_variables"].index(name) if name in secondary["selected_variables"] else None
        row = {"variable": name, "primary_selected": p is not None, "secondary_selected": s is not None}
        for key in ("median_imputation", "mean", "scale"):
            row["primary_" + key] = primary[key][p] if p is not None else None
            row["secondary_" + key] = secondary[key][s] if s is not None else None
            row[key + "_difference"] = secondary[key][s] - primary[key][p] if s is not None and p is not None else None
            row[key + "_substantively_changed"] = (not bool(np.isclose(secondary[key][s], primary[key][p], atol=1e-12, rtol=1e-10))) if s is not None and p is not None else None
        rows.append(row)
    write_csv(output_dir / "preprocessing_comparison.csv", rows)
    summary = json.loads((output_dir / "summary.json").read_text())
    summary["preprocessing_differences"] = {
        "added_variables": [v for v in secondary["selected_variables"] if v not in primary["selected_variables"]],
        "removed_variables": [v for v in primary["selected_variables"] if v not in secondary["selected_variables"]],
        "comparison_tolerance": {"absolute": 1e-12, "relative": 1e-10, "reference": "primary parameter", "rule": "abs(secondary-primary) > absolute + relative*abs(primary)", "raw_differences_retained_in_csv": True},
        "common_variables_with_changed_imputation": [r["variable"] for r in rows if r["median_imputation_substantively_changed"]],
        "common_variables_with_changed_mean_or_scale": [r["variable"] for r in rows if r["mean_substantively_changed"] or r["scale_substantively_changed"]],
        "details": "preprocessing_comparison.csv"}
    summary["reporting_code_sha256"] = sha256(__file__)
    extraction = json.loads((output_dir.parent / "extraction_provenance.json").read_text())
    snapshot = Path(extraction["cache"]).parent / "extractor_source.py"
    if sha256(root / snapshot) != summary["metadata"]["extraction_code_sha256"]:
        raise ValueError("Frozen extraction source snapshot does not match execution provenance")
    summary["reporting_revision"] = {
        "scope": "Parameter-comparison tolerance and interpretation only; no refit or array changes",
        "extraction_code_sha256": summary["metadata"]["extraction_code_sha256"],
        "extraction_code_snapshot": snapshot.as_posix(),
        "reporting_code_sha256": sha256(__file__),
        "model_signature_unchanged": summary["signature"]}
    if summary["variant"] == "extended":
        comparison = next(r for r in summary["primary_comparison"] if r["split"] == "confirmation" and r["source"] == "all")
        selected_metric = next(r for r in summary["candidate_metrics"] if r["k"] == summary["selected_k"])
        summary["interpretation"] = (
            f"The extended representation selected {summary['selected_k']} clusters. Its discovery silhouette is {selected_metric['silhouette']:.4f}; "
            f"agreement with primary assignments on common confirmation patients is ARI={comparison['ari_to_primary']:.4f}. "
            "Adding variability and slopes changed the partition, while separation remains low. Silhouettes are measured in each representation's own distance space; "
            "these results do not establish improvement, clinical validity, or predictive accuracy. Subsample stability does not establish robustness to representation choices.")
    save_json(output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--variant", choices=("all", "extended", "expanded", "extract"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    report_dir, cache_dir = root / "reports/secondary/profiles", root / "derived/secondary/profiles"
    report_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_decisions(report_dir)
    arrays, primary_mask, provenance = extract_all(root, report_dir, cache_dir, args.workers)
    if args.variant == "extract":
        return
    selected = json.loads((root / "reports/features/preprocessing.json").read_text())["selected_indices"]
    summaries = {}
    for variant in ("extended", "expanded"):
        if args.variant not in ("all", variant):
            continue
        mask = primary_mask if variant == "extended" else np.ones(len(primary_mask), dtype=bool)
        data = {key: arrays[key][mask] for key in ("patient_id", "source", "split", "outcome", "age", "gender", "future_hours")}
        if variant == "extended":
            data["features"] = np.column_stack((arrays["medians"][mask][:, selected], arrays["extra"][mask]))
            data["observed_counts"] = np.column_stack((arrays["observed_counts"][mask][:, selected], arrays["extra_counts"][mask]))
            data["feature_names"] = np.array([COLUMNS[i] for i in selected] + [v + suffix for suffix in ("_IQR", "_slope") for v in VITALS])
        else:
            data["features"] = arrays["medians"][mask]
            data["observed_counts"] = arrays["observed_counts"][mask]
            data["feature_names"] = np.array(COLUMNS[:34])
        metadata = {**provenance, "definition": "Primary cohort with first-day variability and slope candidates" if variant == "extended" else "Primary plus665 complete-day records with unknown future outcome",
                    "global_split_unchanged": True, "unknown_outcomes_explicit": True,
                    "primary_assignments_sha256": sha256(root / "reports/models/assignments.csv")}
        run_variant(variant, data, report_dir / variant, cache_dir / variant,
                    primary_assignments=root / "reports/models/assignments.csv", metadata=metadata)
        summaries[variant] = preprocessing_differences(root, report_dir / variant)
    for variant in ("extended", "expanded"):
        path = report_dir / variant / "summary.json"
        if path.exists():
            summaries[variant] = json.loads(path.read_text())
    save_json(report_dir / "summary.json", {"analyses": summaries, "provenance": provenance})


if __name__ == "__main__":
    main()
