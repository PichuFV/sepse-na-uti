"""Source-held classifier transport with matched feature-family ablations."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
import classification_models as baseline
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from classification_data import load_dataset
from verify_classification import alert_results

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/extensions/transfer"
OUTPUT = ROOT / "derived/extensions/transfer"
VARIANTS = ("values", "observation", "combined")
SOURCES = ("A", "B")
CAP = 100_000
THREADS = 2
FP_BUDGET = 20.0


def feature_view(raw, names, variant):
    """Age/Gender are excluded throughout, leaving a clean feature partition.

    Values = 68 current/LOCF features. Observation = 34 recencies and all 102
    missingness flags. Combined = the union, 204 features. Value-focused
    median imputation can still expose measurement status; it does not remove
    every trace of the observation process.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 104 or len(names) != 104:
        raise ValueError("Expected the frozen 104-column classification matrix")
    if np.isinf(raw).any():
        raise ValueError("Infinite input feature")
    missing_names = ["missing__" + str(n) for n in names[:102]]
    if variant == "values":
        return raw[:, :68].copy(), list(names[:68])
    if variant == "observation":
        return np.column_stack((raw[:, 68:102], np.isnan(raw[:, :102]))).astype(np.float32), list(names[68:102]) + missing_names
    if variant == "combined":
        return np.column_stack((raw[:, :102], np.isnan(raw[:, :102]))).astype(np.float32), list(names[:102]) + missing_names
    raise ValueError(f"Unknown feature variant: {variant}")


def fit_preprocessing(raw, names, variant):
    values, selected_names = feature_view(raw, names, variant)
    medians = np.zeros(values.shape[1], dtype=np.float64)
    all_missing = []
    for j in range(values.shape[1]):
        observed = values[np.isfinite(values[:, j]), j]
        if len(observed):
            medians[j] = np.median(observed)
        else:
            all_missing.append(j)
    filled = np.where(np.isnan(values), medians, values).astype(np.float32)
    scaler = StandardScaler(copy=False).fit(filled)
    state = {"medians": medians, "mean": scaler.mean_, "scale": scaler.scale_,
             "all_missing_indices": np.asarray(all_missing, dtype=np.int32),
             "feature_names": np.asarray(selected_names), "variant": np.array(variant)}
    return state, scaler.transform(filled).astype(np.float32, copy=False)


def transform(raw, names, state):
    values, selected_names = feature_view(raw, names, str(state["variant"]))
    if selected_names != state["feature_names"].tolist():
        raise ValueError("Feature order changed")
    output = np.where(np.isnan(values), state["medians"], values).astype(np.float32)
    output -= state["mean"]
    output /= state["scale"]
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite transformed feature")
    return output


def choose_threshold(y, scores, budget=FP_BUDGET):
    """Maximize hourly sensitivity subject to the source-validation FP cap.

    Tied score groups remain intact. Highest threshold wins equal-TP ties.
    A no-alert finite threshold above max(score) is always admissible.
    """
    y = np.asarray(y, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    if not len(y) or not 0 < int(y.sum()) < len(y):
        raise ValueError("Threshold selection needs both classes")
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid score")
    if not 0 <= budget <= 1000:
        raise ValueError("FP budget must be between 0 and 1000 per 1000 negatives")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ranked) != 0), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    negative = int(len(y) - y.sum())
    max_fp = int(np.floor(budget * negative / 1000 + 1e-12))
    allowed = np.flatnonzero(fp <= max_fp)
    threshold = float(np.nextafter(scores.max(), np.inf))
    if len(allowed) and tp[allowed].max() > 0:
        chosen = int(allowed[np.argmax(tp[allowed])])
        threshold = float(ranked[ends[chosen]])
    predicted = scores >= threshold
    actual_fp = int((predicted & (y == 0)).sum())
    actual_tp = int((predicted & (y == 1)).sum())
    return {"threshold": threshold, "budget_fp_per_1000_negative_hours": budget,
            "negative_hours": negative, "max_allowed_false_positive_hours": max_fp,
            "false_positive_hours": actual_fp, "true_positive_hours": actual_tp,
            "actual_fp_per_1000_negative_hours": 1000 * actual_fp / negative,
            "sensitivity": actual_tp / int(y.sum()),
            "rule": "Highest sensitivity within FP budget; highest threshold breaks ties; tied scores remain intact"}


def predict(model, data, rows, state):
    score = np.empty(len(rows), dtype=np.float64)
    with threadpool_limits(limits=THREADS):
        for start in range(0, len(rows), 20_000):
            index = rows[start:start + 20_000]
            score[start:start + len(index)] = model.predict_proba(transform(data["X"][index], data["feature_names"], state))[:, 1]
    return score


def evaluate(data, rows, score, threshold):
    y = data["y"][rows]
    _, groups = np.unique(data["patient_index"][rows], return_inverse=True)
    lead = data["patient_first_positive_row"][data["patient_index"][rows]] - data["recorded_row"][rows]
    return {**baseline.evaluate(y, score, threshold),
            "patient_records": int(groups.max() + 1),
            "events": alert_results(y, groups, score >= threshold, lead)}


def write_json(path, value):
    baseline.write_json(path, value)


def build_protocol(data):
    parameters = {**baseline.PARAMETERS["xgboost"], "n_jobs": THREADS}
    return {
        "experiment": "Bidirectional A/B transport and observation-process ablation",
        "status": "Prespecified before extension model fitting",
        "parameters": parameters, "training_hour_cap_per_source": CAP,
        "source_sampling_seeds": {"A": 43, "B": 44},
        "feature_variants": {
            "values": "68 current and last-observed physiological values; no explicit recency or missing flags",
            "observation": "34 measurement recencies plus102 current/LOCF/recency missingness indicators; no physiological magnitudes",
            "combined": "Union of values and observation features:204 columns",
        },
        "covariates": "Age and Gender excluded from every variant; source and time/length/label metadata never enter features",
        "preprocessing": "Source internal-training sample only: median imputation (all-missing=0), then StandardScaler. Fixed explicit missingness flags only in observation/combined. No refit.",
        "split": "Reuse original patient roles. Each fit and validation uses only its training source; both A/B confirmation subsets are untouched by all fitting and threshold selection.",
        "operating_point": "Maximum hourly validation sensitivity subject to at most20 FP per1000 negative source-validation hours; ties choose highest threshold",
        "evaluation": "Every eligible hour of A and B confirmation; identical rows across variants. Evaluate within-source and transferred fits side-by-side on each target source.",
        "class_imbalance": "XGBoost scale_pos_weight is the negative/positive ratio of the same fixed source training-hour sample",
        "interpretation": [
            "This is source transport using the two public A/B data sources; it is not prospective validation.",
            "Values-only is value-focused: median-imputation point masses and carried-value patterns may still reveal measurement status.",
            "The source-validation FP budget is frozen; target-source false-positive burden can exceed it.",
            "Patient-hour weighting, rather than equal patient weighting, is retained from the original endpoint.",
            "These are exploratory follow-ups after the primary results were inspected. Report every variant and direction, not only the best result.",
            "Scores from class-weighted fitting are not calibrated probabilities. Point estimates condition on these fixed fits.",
        ],
        "inputs": {"dataset_metadata_sha256": baseline.sha256(ROOT / "derived/classification/metadata.json"),
                   "master_patient_split_sha256": data["metadata"]["provenance"]["patient_split_sha256"],
                   "raw_manifest_sha256": data["metadata"]["provenance"]["raw_source_manifest_sha256"],
                   "original_model_splits_sha256": baseline.sha256(ROOT / "derived/classification/models_splits.npz")},
        "code": {"extension_sha256": baseline.sha256(__file__),
                 "classification_models_sha256": baseline.sha256(ROOT / "scripts/classification_models.py"),
                 "event_metrics_sha256": baseline.sha256(ROOT / "scripts/verify_classification.py")},
        "versions": {"numpy": np.__version__, "sklearn": baseline.sklearn.__version__, "xgboost": baseline.xgboost.__version__},
    }


def run():
    REPORT.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    with np.load(ROOT / "derived/classification/models_splits.npz", allow_pickle=False) as original:
        roles = original["patient_role"]
    patient_index = data["patient_index"]
    source_per_row = data["patient_source"][patient_index]
    role_per_row = roles[patient_index]
    confirmation_rows = {source: np.flatnonzero((role_per_row == "confirmation") & (source_per_row == source)) for source in SOURCES}
    source_rows = {}
    for source, seed in zip(SOURCES, (43, 44)):
        training = np.flatnonzero((role_per_row == "training") & (source_per_row == source))
        validation = np.flatnonzero((role_per_row == "validation") & (source_per_row == source))
        fitting = baseline.sample_fit_rows(training, cap=CAP, seed=seed)
        source_rows[source] = {"training": training, "fitting": fitting, "validation": validation}
        assert len(np.intersect1d(data["patient_index"][fitting], data["patient_index"][validation])) == 0
        for evaluation in confirmation_rows.values():
            assert len(np.intersect1d(data["patient_index"][fitting], data["patient_index"][evaluation])) == 0
            assert len(np.intersect1d(data["patient_index"][validation], data["patient_index"][evaluation])) == 0
    protocol = build_protocol(data)
    signature = __import__("hashlib").sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["signature"] = signature
    protocol_file = REPORT / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text())["signature"] != signature:
        raise RuntimeError("Existing extension protocol differs; refusing to replace its experiment")
    write_json(protocol_file, protocol)
    for source in SOURCES:
        np.savez_compressed(OUTPUT / f"rows_{source}.npz", **{k:v.astype(np.uint32) for k,v in source_rows[source].items()},
                            **{f"confirmation_{s}":r.astype(np.uint32) for s,r in confirmation_rows.items()})
    results = []
    for source in SOURCES:
        fitting, validation = source_rows[source]["fitting"], source_rows[source]["validation"]
        y_fit = data["y"][fitting]
        for variant in VARIANTS:
            key = f"train_{source}_{variant}"
            result_file = REPORT / f"{key}.json"
            folder = OUTPUT / key
            folder.mkdir(exist_ok=True)
            if result_file.exists():
                result = json.loads(result_file.read_text())
                if result["signature"] != signature:
                    raise RuntimeError("Cached fit signature differs")
                results.append(result)
                print(f"Reusing {key}", flush=True)
                continue
            started = time.time()
            state, X_fit = fit_preprocessing(data["X"][fitting], data["feature_names"], variant)
            parameters = {**protocol["parameters"], "scale_pos_weight": float((len(y_fit) - y_fit.sum()) / y_fit.sum())}
            model = baseline.XGBClassifier(**parameters)
            print(f"Fitting {key}: {len(fitting):,} hours x {X_fit.shape[1]} features", flush=True)
            with threadpool_limits(limits=THREADS):
                model.fit(X_fit, y_fit)
            del X_fit
            validation_score = predict(model, data, validation, state)
            operating = choose_threshold(data["y"][validation], validation_score)
            threshold = operating["threshold"]
            # Threshold is written before either target confirmation is evaluated.
            write_json(folder / "frozen_threshold.json", operating)
            model.save_model(folder / "model.ubj")
            np.savez_compressed(folder / "preprocessing.npz", **state)
            score_arrays = {"validation_rows": validation.astype(np.uint32), "validation_score": validation_score}
            evaluations = {}
            for target in SOURCES:
                target_rows = confirmation_rows[target]
                score = predict(model, data, target_rows, state)
                score_arrays[f"confirmation_{target}_rows"] = target_rows.astype(np.uint32)
                score_arrays[f"confirmation_{target}_score"] = score
                evaluations[target] = evaluate(data, target_rows, score, threshold)
            np.savez_compressed(folder / "scores.npz", **score_arrays)
            result = {"key": key, "signature": signature, "training_source": source, "variant": variant,
                      "feature_count": len(state["feature_names"]), "feature_names": state["feature_names"].tolist(),
                      "parameters": parameters, "fit_hours": len(fitting),
                      "fit_positive_hours": int(y_fit.sum()), "fit_patients": int(len(np.unique(data["patient_index"][fitting]))),
                      "validation_patients": int(len(np.unique(data["patient_index"][validation]))),
                      "operating_point": operating, "validation": evaluate(data, validation, validation_score, threshold),
                      "confirmation": evaluations, "elapsed_seconds": time.time() - started,
                      "artifacts": {"scores": str((folder / "scores.npz").relative_to(ROOT)).replace("\\", "/"),
                                    "model_sha256": baseline.sha256(folder / "model.ubj"),
                                    "preprocessing_sha256": baseline.sha256(folder / "preprocessing.npz"),
                                    "scores_sha256": baseline.sha256(folder / "scores.npz")}}
            write_json(result_file, result)
            results.append(result)
            print(f"Finished {key}: AP A={evaluations['A']['metrics']['average_precision']:.4f}, B={evaluations['B']['metrics']['average_precision']:.4f}, {result['elapsed_seconds']:.1f}s", flush=True)
    comparisons = []
    by_key = {(r["training_source"], r["variant"]): r for r in results}
    for target in SOURCES:
        other = "B" if target == "A" else "A"
        for variant in VARIANTS:
            native = by_key[(target, variant)]["confirmation"][target]
            transferred = by_key[(other, variant)]["confirmation"][target]
            comparisons.append({"target_source": target, "variant": variant,
                "native_training_source": target, "transfer_training_source": other,
                "same_confirmation_rows": native["n"] == transferred["n"],
                "native": {**native["metrics"], "events_captured": native["events"]["transitions_detected"]},
                "transferred": {**transferred["metrics"], "events_captured": transferred["events"]["transitions_detected"]},
                "ap_difference_transfer_minus_native": transferred["metrics"]["average_precision"] - native["metrics"]["average_precision"]})
    summary = {"protocol": protocol, "models": results, "native_vs_transfer": comparisons}
    write_json(REPORT / "summary.json", summary)
    rows = []
    for result in results:
        for target, evaluation in result["confirmation"].items():
            events, metrics = evaluation["events"], evaluation["metrics"]
            rows.append({"training_source": result["training_source"], "confirmation_source": target,
                "evaluation": "within_source" if target == result["training_source"] else "transfer",
                "variant": result["variant"], "threshold": result["operating_point"]["threshold"],
                "patients": evaluation["patient_records"], "hours": evaluation["n"],
                "positive_hours": evaluation["positive"], **metrics,
                "events": events["transitions"], "events_captured": events["transitions_detected"],
                "event_sensitivity": events["event_sensitivity"], "negative_patients_ever_flagged": events["negative_records_ever_flagged"],
                "false_positive_hours": evaluation["confusion"]["fp"],
                "first_flags_in_event_window": events["transitions_with_first_ever_flag_in_window"]})
    with (REPORT / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    write_report(summary)
    return summary


def write_report(summary):
    lines = ["# Source transport and feature-family ablations", "",
             "Six fixed XGBoost fits compare training on A or B, with three feature sets. Each uses the same 100,000 sampled source-training hours and the original 300-round, depth-4 configuration. No target-source data enter preprocessing, fitting or threshold selection.", "",
             "Values use 68 current/carried physiological measurements. Observation uses 34 recencies and 102 missingness indicators. Combined uses their union (204). Age and Gender are omitted throughout. Median imputation may still encode measurement availability in the value-focused condition.", "",
             "Source internal validation selects maximal hourly sensitivity with at most 20 false-positive hours per 1,000 negative hours. The resulting threshold is frozen for both confirmation sources. Target-source burden can exceed this source-validation budget.", "",
             "| Train | Confirm | Features | AP | AUROC | Precision | Hour sensitivity | FP/1,000 negative hours | Events captured |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary["models"]:
        for target, e in r["confirmation"].items():
            m = e["metrics"]
            precision = "undefined" if m["precision"] is None else f"{m['precision']:.4f}"
            lines.append(f"| {r['training_source']} | {target} | {r['variant']} | {m['average_precision']:.4f} | {m['roc_auc']:.4f} | {precision} | {m['recall']:.4f} | {m['false_positive_per_1000_negative_hours']:.2f} | {e['events']['transitions_detected']}/{e['events']['transitions']} |")
    lines += ["", "Each comparison on a given confirmation source uses exactly the same patients, target hours and prevalence. Source A confirmation has 199,486 hours and 2,723 positives; B has 189,158 hours and 1,697 positives. Compare transferred and source-native fits on the same target source, rather than attributing an A/B AP difference solely to transport.", "",
              "These exploratory follow-ups report point estimates conditional on the fitted models and thresholds. They reuse the public confirmation records examined in the original comparison. All variants and both directions are reported. Hourly predictions remain correlated within records; longer records contribute more hours. The endpoint remains the first observable challenge-label transition in the next six recorded hours.", "",
              "Reproduction: `python scripts/extension_transfer.py`. Completed fits are reused only when their protocol signature matches. Scores, sampled row indices, preprocessing and models are under `derived/extensions/transfer/`. Exact metrics and provenance are in `summary.json`, `metrics.csv` and `protocol.json`."]
    (REPORT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
