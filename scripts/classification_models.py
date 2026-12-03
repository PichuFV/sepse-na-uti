"""Frozen supervised comparison for past-only hourly label-transition examples.

One shared internal-training fit is used for validation and confirmation.
No confirmation result changes preprocessing, hyperparameters or thresholds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "derived/classification"
REPORT = ROOT / "reports/classification"
# Dependencies come from the active environment (requirements.txt), not a private vendor directory.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import joblib
import scipy
import sklearn
from threadpoolctl import threadpool_limits
import xgboost
from xgboost import XGBClassifier

SEED = 42
VALIDATION_FRACTION = .20
FIT_ROW_CAP = 250_000
THREADS = 4
MODEL_NAMES = {"decision_tree": "Decision tree", "random_forest": "Random forest", "xgboost": "XGBoost"}
PARAMETERS = {
    "decision_tree": dict(criterion="gini", max_depth=5, min_samples_leaf=100, class_weight="balanced", random_state=SEED),
    "random_forest": dict(n_estimators=160, criterion="gini", max_depth=12, min_samples_leaf=30,
                          max_features="sqrt", class_weight="balanced", bootstrap=True,
                          max_samples=.8, n_jobs=THREADS, random_state=SEED),
    "xgboost": dict(n_estimators=300, max_depth=4, learning_rate=.05, min_child_weight=20,
                    subsample=.8, colsample_bytree=.8, reg_lambda=5., reg_alpha=0.,
                    tree_method="hist", max_bin=256, objective="binary:logistic",
                    eval_metric="logloss", importance_type="total_gain",
                    n_jobs=THREADS, random_state=SEED),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_patients(patient_source, patient_split, patient_event, eligible, seed=SEED):
    """Patient-held validation inside discovery, stratified without using test rows."""
    patient_source, patient_split = np.asarray(patient_source), np.asarray(patient_split)
    patient_event, eligible = np.asarray(patient_event), np.asarray(eligible, dtype=bool)
    role = np.full(len(patient_split), "excluded_no_rows", dtype="U20")
    role[eligible & (patient_split == "confirmation")] = "confirmation"
    rng = np.random.default_rng(seed)
    for source in sorted(set(patient_source)):
        for event in (0, 1):
            ids = np.flatnonzero(eligible & (patient_split == "discovery") & (patient_source == source) & (patient_event == event))
            if len(ids) < 2:
                raise ValueError(f"Insufficient eligible discovery patients in stratum {source}/{event}")
            ids = rng.permutation(ids)
            n_validation = max(1, min(len(ids) - 1, int(round(VALIDATION_FRACTION * len(ids)))))
            role[ids[:n_validation]] = "validation"
            role[ids[n_validation:]] = "training"
    return role


def sample_fit_rows(training_rows, cap=FIT_ROW_CAP, seed=SEED + 1):
    rows = np.asarray(training_rows, dtype=np.int64)
    if len(rows) > cap:
        rows = np.sort(np.random.default_rng(seed).choice(rows, size=cap, replace=False))
    return rows


def fit_preprocessing(raw, feature_names):
    """Training-only medians, fixed missingness flags, then standardization."""
    raw = np.asarray(raw, dtype=np.float32)
    if np.isinf(raw).any():
        raise ValueError("Infinite feature value; data layer must resolve it")
    medians = np.zeros(raw.shape[1], dtype=np.float64)
    all_missing = []
    for j in range(raw.shape[1]):
        observed = raw[np.isfinite(raw[:, j]), j]
        if len(observed):
            medians[j] = np.median(observed)
        else:
            all_missing.append(j)
    transformed = impute_and_indicate(raw, medians)
    scaler = StandardScaler(copy=False).fit(transformed)
    state = {"medians": medians, "mean": scaler.mean_, "scale": scaler.scale_,
             "all_missing_indices": np.asarray(all_missing, dtype=np.int32),
             "feature_names": np.asarray(feature_names),
             "transformed_feature_names": np.asarray(list(feature_names) + ["missing__" + n for n in feature_names]),
             "fitting_rows": np.array(len(raw), dtype=np.int64)}
    transformed = scaler.transform(transformed).astype(np.float32, copy=False)
    return state, transformed


def impute_and_indicate(raw, medians):
    raw = np.asarray(raw, dtype=np.float32)
    if np.isinf(raw).any():
        raise ValueError("Infinite feature value")
    missing = np.isnan(raw)
    output = np.empty((len(raw), raw.shape[1] * 2), dtype=np.float32)
    output[:, :raw.shape[1]] = np.where(missing, medians, raw)
    output[:, raw.shape[1]:] = missing
    return output


def transform(raw, state):
    output = impute_and_indicate(raw, state["medians"])
    output -= state["mean"]
    output /= state["scale"]
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite preprocessed matrix")
    return output


def threshold_curve(y, probability):
    """Exhaustive score thresholds. Highest threshold wins exact F1 ties."""
    y, probability = np.asarray(y, dtype=np.uint8), np.asarray(probability, dtype=np.float64)
    if not len(y) or not (0 < y.sum() < len(y)):
        raise ValueError("Threshold selection requires both classes")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probability must be finite and within [0,1]")
    order = np.argsort(-probability, kind="stable")
    ordered = probability[order]
    endpoints = np.r_[np.flatnonzero(np.diff(ordered) != 0), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[endpoints]
    predicted = endpoints + 1
    f1 = 2. * tp / (predicted + int(y.sum()))
    best = int(np.argmax(f1))
    return {"threshold": ordered[endpoints], "f1": f1, "tp": tp,
            "fp": predicted - tp, "fn": int(y.sum()) - tp,
            "selected_index": np.array(best), "selected_threshold": float(ordered[endpoints[best]])}


def evaluate(y, probability, threshold):
    y = np.asarray(y, dtype=bool)
    probability = np.asarray(probability, dtype=np.float64)
    pred = probability >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    ratio = lambda a, b: float(a / b) if b else None
    both = 0 < int(y.sum()) < len(y)
    precision, recall, _ = precision_recall_curve(y, probability) if both else (None, None, None)
    return {"n": int(len(y)), "positive": int(y.sum()), "negative": int((~y).sum()),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "metrics": {"prevalence": ratio(int(y.sum()), len(y)), "precision": ratio(tp, tp + fp),
                        "recall": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
                        "f1": ratio(2 * tp, 2 * tp + fp + fn), "accuracy": ratio(tp + tn, len(y)),
                        "roc_auc": float(roc_auc_score(y, probability)) if both else None,
                        "average_precision": float(average_precision_score(y, probability)) if both else None,
                        "pr_auc_trapezoid": float(auc(recall, precision)) if both else None,
                        "predicted_positive_fraction": ratio(tp + fp, len(y)),
                        "false_positive_per_1000_negative_hours": ratio(1000 * fp, tn + fp)}}


def predict_rows(model, X, rows, preprocessing, batch_size=20_000):
    scores = np.empty(len(rows), dtype=np.float64)
    for start in range(0, len(rows), batch_size):
        block = rows[start:start + batch_size]
        scores[start:start + len(block)] = model.predict_proba(transform(X[block], preprocessing))[:, 1]
    return scores


def grouped_importance(model, key, names):
    values = np.asarray(model.feature_importances_, dtype=np.float64)
    if values.sum():
        values /= values.sum()
    grouped = {}
    for name, value in zip(names, values):
        variable = str(name).removeprefix("missing__").split("__")[0]
        grouped[variable] = grouped.get(variable, 0.) + float(value)
    rows = [{"variable": name, "importance": value} for name, value in grouped.items()]
    rows.sort(key=lambda r: (-r["importance"], r["variable"]))
    method = "normalized total training split gain" if key == "xgboost" else "normalized mean decrease in Gini impurity"
    return {"key": key, "name": MODEL_NAMES[key], "method": method,
            "grouping": "Sum current, last-observed, recency and missing-indicator contributions by variable",
            "limitation": "Model-specific training importance; affected by correlated features and splitting opportunities, not a causal effect or directly comparable effect size across algorithms.",
            "grouped": rows,
            "features": [{"feature": str(n), "importance": float(v)} for n, v in zip(names, values)]}


def tree_first_split(model, state):
    j = int(model.tree_.feature[0])
    if j < 0:
        return {"leaf_only": True}
    raw_threshold = float(model.tree_.threshold[0] * state["scale"][j] + state["mean"][j])
    name = str(state["transformed_feature_names"][j])
    return {"leaf_only": False, "feature": name, "feature_index": j,
            "standardized_threshold": float(model.tree_.threshold[0]), "original_threshold": raw_threshold,
            "comparison": "left: feature <= threshold; right: feature > threshold",
            "unit": "binary missingness indicator" if name.startswith("missing__") else "hours" if name.endswith("__recency24h") else "original source unit",
            "imputation_note": "When the source feature was absent, the training median was used; a separate missingness indicator was also available.",
            "root_training_rows": int(model.tree_.n_node_samples[0]),
            "left_training_rows": int(model.tree_.n_node_samples[model.tree_.children_left[0]]),
            "right_training_rows": int(model.tree_.n_node_samples[model.tree_.children_right[0]])}


def protocol():
    return {"seed": SEED, "target": "First observed 0-to-1 challenge-label transition in the next 1–6 hours",
            "unit": "Eligible patient-hour; all splits group entire patient records",
            "internal_validation_fraction_of_discovery_patients": VALIDATION_FRACTION,
            "stratification": "Source A/B and whether the eligible patient has any positive target hour",
            "fit_row_cap": FIT_ROW_CAP, "fit_sampling": "Uniform without replacement among internal-training hours, seed 43; identical sample for all models; no outcome oversampling",
            "evaluation_rows": "All eligible internal-validation and confirmation hours; no row cap",
            "preprocessing": "Fit on sampled internal-training hours only: median imputation (all-missing feature=0), fixed binary missingness indicator for every raw feature, then mean/standard-deviation scaling. No post-selection refit.",
            "threshold_rule": "Maximize hourly validation F1 over unique predicted probabilities; exact ties choose the highest threshold. Predict positive when probability >= threshold.",
            "model_selection": "No hyperparameter search. Comparison uses prespecified configurations; all three confirmation results are reported.",
            "class_imbalance": "Balanced class weights for tree/forest; XGBoost scale_pos_weight=negative/positive fitting rows. Validation and confirmation preserve natural prevalence. Scores are not calibrated risk estimates.",
            "parameters": PARAMETERS, "threads": THREADS,
            "importance": "Grouped normalized model-specific training split importance; no confirmation-based selection",
            "uncertainty": "This module reports point estimates; patient-bootstrap uncertainty is evaluated independently from saved scores.",
            "limitations": ["The target is an observed label transition, not a validated clinical-onset endpoint.",
                            "Hourly observations within one patient are correlated; long stays contribute more training/evaluation hours.",
                            "Positive targets can be established with incomplete six-hour follow-up; negatives require all six hours, so retained outcomes are selected by observation availability.",
                            "The sample cap reduces fitting cost and excludes some training hours; all evaluation hours remain included.",
                            "Public A/B patient-held confirmation is not validation at an unseen hospital."]}


def run(allow_rerun=False):
    from classification_data import load_dataset
    REPORT.mkdir(parents=True, exist_ok=True)
    if (REPORT / "metrics.json").exists() and not allow_rerun:
        raise RuntimeError("Final metrics exist. Use --rerun to explicitly reproduce the same prespecified fit and replace its artifacts; do not tune against confirmation.")
    started = time.time()
    data = load_dataset()
    names = data["feature_names"]
    patients = np.asarray(data["patient_index"])
    y = np.asarray(data["y"])
    eligible = np.bincount(patients, minlength=len(data["patient_ids"])) > 0
    events = np.bincount(patients, weights=y, minlength=len(eligible)) > 0
    role = split_patients(data["patient_source"], data["patient_split"], events, eligible)
    rows = {name: np.flatnonzero(role[patients] == name) for name in ("training", "validation", "confirmation")}
    fit_rows = sample_fit_rows(rows["training"])
    assert len(set(np.unique(patients[rows["training"]])) & set(np.unique(patients[rows["validation"]]))) == 0
    assert len(set(np.unique(patients[rows["training"]])) & set(np.unique(patients[rows["confirmation"]]))) == 0
    np.savez_compressed(DATA / "models_splits.npz", patient_role=role, training_row_index=rows["training"].astype(np.uint32),
                        fitting_row_index=fit_rows.astype(np.uint32), validation_row_index=rows["validation"].astype(np.uint32),
                        confirmation_row_index=rows["confirmation"].astype(np.uint32))
    with (REPORT / "model_patient_split.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f); writer.writerow(["patient_index", "patient_id", "source", "master_split", "eligible_event", "model_role"])
        writer.writerows((i, str(pid), str(data["patient_source"][i]), str(data["patient_split"][i]), int(events[i]), str(role[i])) for i, pid in enumerate(data["patient_ids"]))
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__, "joblib": joblib.__version__}
    locked = {**protocol(), "versions": versions, "script_sha256": sha256(__file__),
              "dataset_metadata_sha256": sha256(DATA / "metadata.json"),
              "patient_split_sha256": sha256(REPORT / "model_patient_split.csv"),
              "fitting_rows": len(fit_rows), "fitting_patients": len(np.unique(patients[fit_rows])),
              "internal_training_rows_available": len(rows["training"]),
              "internal_training_patients": int((role == "training").sum()),
              "validation_patients": int((role == "validation").sum()),
              "confirmation_patients": int((role == "confirmation").sum()),
              "fit_positive_rows": int(y[fit_rows].sum()),
              "fit_negative_rows": int(len(fit_rows) - y[fit_rows].sum()),
              "validation_rows": len(rows["validation"]), "confirmation_rows": len(rows["confirmation"])}
    write_json(REPORT / "model_protocol.json", locked)
    print("Locked protocol", json.dumps({k:locked[k] for k in ("fitting_rows", "validation_rows", "confirmation_rows")}), flush=True)
    preprocessing, X_fit = fit_preprocessing(data["X"][fit_rows], names)
    np.savez_compressed(DATA / "models_preprocessing.npz", **preprocessing)
    write_json(REPORT / "model_preprocessing.json", {k:v.tolist() for k,v in preprocessing.items()})
    y_fit = y[fit_rows]
    models = {}
    validation_scores = {"row_index": rows["validation"].astype(np.uint32)}
    thresholds, validation, importance = {}, {}, {}
    fit_times = {}
    # All fitting and all threshold choices finish before confirmation scores are computed.
    for key in MODEL_NAMES:
        parameters = dict(PARAMETERS[key])
        if key == "decision_tree": model = DecisionTreeClassifier(**parameters)
        elif key == "random_forest": model = RandomForestClassifier(**parameters)
        else:
            parameters["scale_pos_weight"] = float((len(y_fit) - y_fit.sum()) / y_fit.sum())
            model = XGBClassifier(**parameters)
        before = time.time(); print(f"Fitting {key}", flush=True)
        with threadpool_limits(limits=THREADS): model.fit(X_fit, y_fit)
        fit_times[key] = time.time() - before
        scores = predict_rows(model, data["X"], rows["validation"], preprocessing)
        curve = threshold_curve(y[rows["validation"]], scores)
        thresholds[key] = curve["selected_threshold"]
        np.savez_compressed(DATA / f"models_threshold_curve_{key}.npz", **curve)
        validation_scores[key] = scores
        validation[key] = {**evaluate(y[rows["validation"]], scores, thresholds[key]), "threshold": thresholds[key]}
        importance[key] = grouped_importance(model, key, preprocessing["transformed_feature_names"])
        importance[key]["parameters"] = parameters
        if key == "decision_tree": importance[key]["first_split"] = tree_first_split(model, preprocessing)
        if key == "xgboost": model.save_model(DATA / "models_xgboost.ubj")
        else: joblib.dump(model, DATA / f"models_{key}.joblib", compress=3)
        models[key] = model
        print(f"{key}: fit {fit_times[key]:.1f}s; validation AP={validation[key]['metrics']['average_precision']:.5f}, threshold={thresholds[key]:.8f}", flush=True)
    del X_fit
    np.savez_compressed(DATA / "validation_scores.npz", **validation_scores)
    write_json(REPORT / "model_thresholds.json", {"rule": locked["threshold_rule"], "thresholds": thresholds,
                                               "validation": validation, "frozen_before_confirmation": True})
    write_json(REPORT / "importance.json", {"models": list(importance.values()), "interpretation": locked["importance"]})
    confirmation_scores = {"row_index": rows["confirmation"].astype(np.uint32)}
    results = []
    for key, model in models.items():
        before = time.time(); scores = predict_rows(model, data["X"], rows["confirmation"], preprocessing)
        confirmation_scores[key] = scores
        result = {"key": key, "name": MODEL_NAMES[key], "threshold": thresholds[key],
                  **evaluate(y[rows["confirmation"]], scores, thresholds[key]), "validation": validation[key],
                  "parameters": importance[key]["parameters"], "fit_seconds": fit_times[key], "confirmation_predict_seconds": time.time()-before,
                  "by_source": {}, "importance": importance[key]}
        for source in ("A", "B"):
            mask = data["patient_source"][patients[rows["confirmation"]]] == source
            result["by_source"][source] = evaluate(y[rows["confirmation"]][mask], scores[mask], thresholds[key])
        fpr, tpr, roc_threshold = roc_curve(y[rows["confirmation"]], scores)
        precision, recall, pr_threshold = precision_recall_curve(y[rows["confirmation"]], scores)
        np.savez_compressed(DATA / f"models_confirmation_curves_{key}.npz", fpr=fpr, tpr=tpr, roc_threshold=roc_threshold,
                            precision=precision, recall=recall, pr_threshold=pr_threshold)
        results.append(result)
        print(f"{key}: confirmation AP={result['metrics']['average_precision']:.5f}, F1={result['metrics']['f1']:.5f}", flush=True)
    np.savez_compressed(DATA / "confirmation_scores.npz", **confirmation_scores)
    validation_ranking = sorted(MODEL_NAMES, key=lambda key: (-validation[key]["metrics"]["average_precision"], key))
    output = {"protocol": locked, "models": results, "elapsed_seconds": time.time()-started,
              "validation_ap_ranking": validation_ranking, "validation_ap_leader": validation_ranking[0],
              "validation_scores": "derived/classification/validation_scores.npz", "confirmation_scores": "derived/classification/confirmation_scores.npz",
              "importance_path": "reports/classification/importance.json", "curve_files": "derived/classification/models_confirmation_curves_{key}.npz",
              "metric_definitions": {"average_precision": "Step-weighted precision across recall increments, sklearn average_precision_score",
                                     "pr_auc_trapezoid": "Trapezoidal area under precision-recall curve; not the same quantity as AP"}}
    write_json(REPORT / "metrics.json", output)
    with (REPORT / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        columns = ["key", "threshold", "n", "positive", "tn", "fp", "fn", "tp", *results[0]["metrics"].keys()]
        writer = csv.DictWriter(f, fieldnames=columns);writer.writeheader()
        for r in results:writer.writerow({"key":r["key"], "threshold":r["threshold"], "n":r["n"], "positive":r["positive"], **r["confusion"], **r["metrics"]})
    print(f"Complete in {time.time()-started:.1f}s", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser();parser.add_argument("--protocol-only", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="Explicitly reproduce and replace an existing prespecified experiment")
    args = parser.parse_args()
    if args.protocol_only:
        REPORT.mkdir(parents=True, exist_ok=True);write_json(REPORT / "model_protocol_prespecified.json", protocol())
        print(json.dumps(protocol(), indent=2))
    else:
        run(allow_rerun=args.rerun)
