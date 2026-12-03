"""Exploratory, patient-held temporal XGBoost extensions and learning curve."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import time
import numpy as np
os.environ["OMP_NUM_THREADS"] = "2"

import classification_models as cm
from classification_data import load_dataset
from extension_temporal_features import build_cache, fit_resp_edge, pattern_feature, TREND_NAMES, audit_raw_samples
from verify_classification import RankedScores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "derived/extensions/temporal"
REPORT = ROOT / "reports/extensions/temporal"
VARIANTS = ("baseline", "pattern", "pattern_trends")
BUDGETS = (5, 10, 20, 50)
THREADS = 2
BOOTSTRAPS = 200


def protocol():
    return {"seed": 42, "outer_folds": 3, "outer_strata": "patient source and any positive eligible target hour",
            "inner_calibration": "20% of each outer-training patient stratum, never the outer held fold",
            "variants": {"baseline": "Original 104 raw hourly features", "pattern": "Baseline plus frozen Resp upper-upper-upper shape",
                         "pattern_trends": "Baseline plus Resp pattern and 6-hour observed slopes/IQR/counts for Resp, HR, MAP, Temp, O2Sat"},
            "pattern": "Four observed-median three-hour bins spanning t-11..t; either consecutive triple entirely above upper tertile. Missing bins cannot match. Before 12 recorded hours the flag is NaN.",
            "cutpoint": "Linear tertiles of observed first-day primary Resp medians, restricted to fitting-fold patients; original published edge is not applied",
            "trends": "Observed-only t-5..t; partial early windows allowed; OLS slope and linear-quantile IQR need at least three measured hours; count always retained",
            "preprocessing": "Same training-only median imputation, fixed missingness flags and standard scaling as original classifier",
            "fit_rows": "Common uniform cap250000 per fit, within fitting patients; identical across variants; complete calibration/evaluation hours",
            "model_parameters": {**cm.PARAMETERS["xgboost"], "n_jobs": THREADS},
            "thresholds": {"f1": "Original max validation F1 rule", "budgets": list(BUDGETS),
                           "budget_unit": "False positive hours per 1000 negative scored hours",
                           "budget_rule": "Lowest score boundary satisfying the calibration budget, conservatively excluding an entire tied negative-score group when needed"},
            "fixed_comparison": "Original internal training/validation/confirmation patient roles and cap; no post-calibration refit; all variants evaluated",
            "learning_curve": "Baseline250000 vs all729495 original internal-training hours, with preprocessing/class weights refitted on each training size and identical validation/confirmation",
            "uncertainty": "200 paired patient bootstrap resamples of frozen scores; conditional on fold assignments/models/thresholds, no retraining or reselection",
            "interpretation": "Exploratory: the pattern shape was selected in earlier whole-discovery analysis and confirmation has previously been inspected. Fold-only cutpoints prevent direct preprocessing leakage but do not erase prior feature-selection reuse.",
            "threads": THREADS, "scientific_sources_unchanged": True}


def outer_folds(data):
    patients = data["patient_index"]
    eligible = np.diff(data["patient_offsets"]) > 0
    event = np.bincount(patients, weights=data["y"], minlength=len(eligible)) > 0
    fold = np.full(len(eligible), -1, np.int8)
    rng = np.random.default_rng(20261202)
    for source in ("A", "B"):
        for label in (0, 1):
            ids = np.flatnonzero(eligible & (data["patient_split"] == "discovery") & (data["patient_source"] == source) & (event == label))
            ids = rng.permutation(ids)
            fold[ids] = np.arange(len(ids)) % 3
    return fold, event


def inner_roles(data, outer_fold, held, event):
    role = np.full(len(outer_fold), "excluded", dtype="U16")
    role[outer_fold == held] = "held"
    rng = np.random.default_rng(20261300 + held)
    for source in ("A", "B"):
        for label in (0, 1):
            ids = np.flatnonzero((outer_fold >= 0) & (outer_fold != held) & (data["patient_source"] == source) & (event == label))
            ids = rng.permutation(ids); n = max(1, int(round(.2*len(ids))))
            role[ids[:n]] = "calibration"; role[ids[n:]] = "training"
    return role


def budget_threshold(y, score, per_1000):
    negative = np.sort(np.asarray(score)[np.asarray(y) == 0])[::-1]
    allowed = int(np.floor(len(negative)*per_1000/1000))
    if not len(negative): raise ValueError("Calibration needs negative hours")
    if allowed >= len(negative): threshold = 0.
    else: threshold = float(np.nextafter(negative[allowed], np.inf))
    fp = int(np.sum(negative >= threshold))
    assert fp <= allowed
    return {"threshold": threshold, "budget_per_1000_negative_hours": per_1000,
            "calibration_negative_hours": len(negative), "calibration_fp": fp,
            "calibration_achieved_per_1000": 1000*fp/len(negative)}


def flag_metrics(data, rows, flag):
    y = np.asarray(data["y"][rows], bool)
    ids, group = np.unique(data["patient_index"][rows], return_inverse=True)
    n = len(ids)
    event = np.bincount(group, weights=y, minlength=n) > 0
    detected = np.bincount(group, weights=flag & y, minlength=n) > 0
    ever = np.bincount(group, weights=flag, minlength=n) > 0
    first = np.full(n, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(first, group[flag], data["recorded_row"][rows][flag])
    lead = data["patient_first_positive_row"][ids] - first
    first_in_window = event & ever & (lead >= 1) & (lead <= 6)
    fp, tp = int((flag & ~y).sum()), int((flag & y).sum())
    return {"hours": len(rows), "negative_hours": int((~y).sum()), "positive_hours": int(y.sum()),
            "false_positive_hours": fp, "true_positive_hours": tp,
            "false_positive_hours_per_1000_negative_hours": float(1000*fp/(~y).sum()),
            "transitions": int(event.sum()), "transitions_detected": int(detected.sum()),
            "transition_detection_fraction": float(detected.sum()/event.sum()),
            "transitions_with_first_flag_in_window": int(first_in_window.sum()),
            "negative_patients": int((~event).sum()), "negative_patients_ever_flagged": int((ever & ~event).sum())}


def feature_names(data, variant):
    names = list(data["feature_names"])
    if variant != "baseline": names += ["Resp__upper_triple_pattern"]
    if variant == "pattern_trends": names += TREND_NAMES
    return names


def raw_matrix(data, cache, rows, variant, edge):
    raw = data["X"][rows]
    if variant == "baseline": return raw
    flag = pattern_feature(cache["bins"][rows], cache["full"][rows], edge["upper"])
    pieces = [raw, flag[:, None]]
    if variant == "pattern_trends": pieces.append(cache["trends"][rows])
    return np.column_stack(pieces).astype(np.float32, copy=False)


def edge_for(data, training_patients):
    with np.load(ROOT / "derived/primary_features.npz") as primary:
        resp = list(primary["variable_names"]).index("Resp")
        edge = fit_resp_edge(primary["patient_id"], primary["medians"][:, resp], data["patient_ids"][training_patients])
    return edge


def observability(data, cache, rows, edge):
    bins = cache["bins"][rows]; full = cache["full"][rows]
    finite = np.isfinite(bins)
    triple = finite[:, :3].all(axis=1) | finite[:, 1:].all(axis=1)
    flag = pattern_feature(bins, full, edge["upper"])
    source = data["patient_source"][data["patient_index"][rows]]
    results = []
    for s in ("all", "A", "B"):
        for y in (0, 1):
            m = (data["y"][rows] == y) & ((source == s) if s != "all" else True)
            results.append({"source": s, "outcome": y, "hours": int(m.sum()), "full_12h_history": int(full[m].sum()),
                            "all_four_bins_measured": int(finite[m].all(axis=1).sum()), "at_least_one_complete_triple": int(triple[m].sum()),
                            "pattern_matches": int((flag[m] == 1).sum()), "full_history_but_no_complete_triple": int((full[m] & ~triple[m]).sum()),
                            "match_fraction_all_hours": float(np.mean(flag[m] == 1)) if m.any() else None})
    return results


def fit_and_predict(data, cache, fit_rows, evaluations, variant, edge, tag):
    started = time.time()
    pre, X = cm.fit_preprocessing(raw_matrix(data, cache, fit_rows, variant, edge), feature_names(data, variant))
    y = data["y"][fit_rows]
    parameters = {**cm.PARAMETERS["xgboost"], "n_jobs": THREADS, "scale_pos_weight": float((len(y)-y.sum())/y.sum())}
    model = cm.XGBClassifier(**parameters)
    with cm.threadpool_limits(limits=THREADS): model.fit(X, y)
    del X; gc.collect()
    model.save_model(OUT / f"{tag}.ubj")
    np.savez_compressed(OUT / f"{tag}_preprocessing.npz", **pre)
    output = {}
    for name, rows in evaluations.items():
        score = np.empty(len(rows), np.float64)
        for lo in range(0, len(rows), 20000):
            part = rows[lo:lo+20000]
            block = cm.transform(raw_matrix(data, cache, part, variant, edge), pre)
            score[lo:lo+len(part)] = model.predict_proba(block)[:, 1]
        output[name] = score
    del model; gc.collect()
    print(f"{tag}: {len(fit_rows):,} fitting hours, {time.time()-started:.1f}s", flush=True)
    return output, {"seconds": time.time()-started, "fitting_rows": len(fit_rows), "fitting_patients": len(np.unique(data["patient_index"][fit_rows])),
                    "positive_fitting_rows": int(y.sum()), "parameters": parameters, "raw_feature_count": len(feature_names(data, variant))}


def score_result(data, rows, score, thresholds):
    result = cm.evaluate(data["y"][rows], score, thresholds["f1"])
    result["threshold_f1"] = thresholds["f1"]
    result["budgets"] = {str(b): {**thresholds[str(b)], **flag_metrics(data, rows, score >= thresholds[str(b)]["threshold"])} for b in BUDGETS}
    return result


def calibrate(y, score):
    return {"f1": cm.threshold_curve(y, score)["selected_threshold"], **{str(b): budget_threshold(y, score, b) for b in BUDGETS}}


def paired_bootstrap(data, rows, scores, baseline="baseline"):
    ids, groups = np.unique(data["patient_index"][rows], return_inverse=True)
    ranked = {key: RankedScores(value, data["y"][rows], groups) for key,value in scores.items()}
    rng = np.random.default_rng(20261202)
    draws = {key: np.empty(BOOTSTRAPS) for key in scores}
    for i in range(BOOTSTRAPS):
        weights = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)).astype(np.int32)
        for key, rank in ranked.items(): draws[key][i] = rank.average_precision(weights)
    point = {key: float(cm.average_precision_score(data["y"][rows], score)) for key,score in scores.items()}
    return {"replicates": BOOTSTRAPS, "unit": "paired original patient record, all hours retained", "seed": 20261202,
            "conditional": "Frozen models and predictions; no retraining, threshold selection or fold reassignment",
            "average_precision": {key: {"estimate": point[key], "ci95": np.quantile(values,[.025,.975]).tolist()} for key,values in draws.items()},
            "differences_vs_baseline": {key: {"estimate": point[key]-point[baseline], "ci95": np.quantile(values-draws[baseline],[.025,.975]).tolist()} for key,values in draws.items() if key != baseline}}


def run_oof(data, cache):
    fold, event = outer_folds(data)
    rows = np.flatnonzero(fold[data["patient_index"]] >= 0)
    row_fold = fold[data["patient_index"][rows]]
    np.savez_compressed(OUT / "oof_membership.npz", patient_fold=fold, row_index=rows.astype(np.uint32), row_fold=row_fold)
    scores = {v: np.empty(len(rows), np.float64) for v in VARIANTS}
    flags = {v: {b: np.empty(len(rows), bool) for b in BUDGETS} for v in VARIANTS}
    folds = []
    for held in range(3):
        roles = inner_roles(data, fold, held, event)
        fit_available = np.flatnonzero(roles[data["patient_index"]] == "training")
        fit = cm.sample_fit_rows(fit_available, seed=43+held)
        calibration = np.flatnonzero(roles[data["patient_index"]] == "calibration")
        test = rows[row_fold == held]
        edge = edge_for(data, np.flatnonzero(roles == "training"))
        np.savez_compressed(OUT / f"fold{held}_membership.npz", patient_role=roles, fitting_row_index=fit.astype(np.uint32), calibration_row_index=calibration.astype(np.uint32), held_row_index=test.astype(np.uint32))
        entry = {"fold": held, "edge": edge, "calibration_patients": int((roles == "calibration").sum()), "held_patients": int((roles == "held").sum()),
                 "observability": observability(data, cache, test, edge), "models": {}}
        for variant in VARIANTS:
            predicted, fitting = fit_and_predict(data, cache, fit, {"calibration":calibration,"held":test}, variant, edge, f"fold{held}_{variant}")
            thresholds = calibrate(data["y"][calibration], predicted["calibration"])
            scores[variant][row_fold == held] = predicted["held"]
            for b in BUDGETS: flags[variant][b][row_fold == held] = predicted["held"] >= thresholds[str(b)]["threshold"]
            entry["models"][variant] = {"fitting": fitting, "thresholds": thresholds, "held": score_result(data, test, predicted["held"], thresholds)}
            np.savez_compressed(OUT / f"fold{held}_{variant}_calibration.npz", row_index=calibration.astype(np.uint32), score=predicted["calibration"])
        folds.append(entry)
        cm.write_json(REPORT / "oof_folds.json", folds)
    np.savez_compressed(OUT / "oof_scores.npz", row_index=rows.astype(np.uint32), row_fold=row_fold, **scores)
    pooled = {}
    for variant in VARIANTS:
        pooled[variant] = {"average_precision": float(cm.average_precision_score(data["y"][rows], scores[variant])),
                           "roc_auc": float(cm.roc_auc_score(data["y"][rows], scores[variant])),
                           "budgets": {str(b): flag_metrics(data, rows, flags[variant][b]) for b in BUDGETS}, "by_source":{}}
        for source in ("A","B"):
            mask = data["patient_source"][data["patient_index"][rows]] == source
            pooled[variant]["by_source"][source] = {"average_precision": float(cm.average_precision_score(data["y"][rows][mask], scores[variant][mask])),
                                                   "budgets": {str(b): flag_metrics(data, rows[mask], flags[variant][b][mask]) for b in BUDGETS}}
    uncertainty = paired_bootstrap(data, rows, scores)
    result = {"rows":len(rows), "patients":len(np.unique(data["patient_index"][rows])), "positive_hours":int(data["y"][rows].sum()),
              "folds":folds,"pooled":pooled,"paired_uncertainty":uncertainty}
    cm.write_json(REPORT / "oof_results.json", result)
    return result


def run_fixed(data, cache):
    with np.load(ROOT / "derived/classification/models_splits.npz") as old:
        fit = old["fitting_row_index"].copy(); full = old["training_row_index"].copy()
        val = old["validation_row_index"].copy(); test = old["confirmation_row_index"].copy()
        role = old["patient_role"].copy()
    edge = edge_for(data, np.flatnonzero(role == "training"))
    results, validation_scores, confirmation_scores = {}, {}, {}
    # Every configuration was fixed before this run; no OOF-driven feature selection.
    for variant in (*VARIANTS, "baseline_full"):
        is_full = variant == "baseline_full"
        chosen_fit = full if is_full else fit
        if is_full: print("Starting full internal-training learning curve (729495 hours), two threads", flush=True)
        predicted, fitting = fit_and_predict(data, cache, chosen_fit, {"validation":val,"confirmation":test}, "baseline" if is_full else variant, edge, f"fixed_{variant}")
        thresholds = calibrate(data["y"][val], predicted["validation"])
        validation_scores[variant] = predicted["validation"]; confirmation_scores[variant] = predicted["confirmation"]
        results[variant] = {"fitting":fitting,"thresholds":thresholds,
                            "validation":score_result(data,val,predicted["validation"],thresholds),
                            "confirmation":score_result(data,test,predicted["confirmation"],thresholds),"by_source":{}}
        for source in ("A","B"):
            m = data["patient_source"][data["patient_index"][test]] == source
            results[variant]["by_source"][source] = score_result(data,test[m],predicted["confirmation"][m],thresholds)
        cm.write_json(REPORT / "fixed_models.json", results)
    np.savez_compressed(OUT / "fixed_validation_scores.npz", row_index=val.astype(np.uint32), **validation_scores)
    np.savez_compressed(OUT / "fixed_confirmation_scores.npz", row_index=test.astype(np.uint32), **confirmation_scores)
    original = np.load(ROOT / "derived/classification/confirmation_scores.npz")
    assert np.array_equal(original["row_index"], test)
    result = {"edge":edge,"validation_rows":len(val),"confirmation_rows":len(test),"models":results,
              "observability":observability(data,cache,test,edge),
              "baseline_max_score_difference_vs_original":float(np.max(np.abs(original["xgboost"]-confirmation_scores["baseline"]))),
              "paired_uncertainty":paired_bootstrap(data,test,confirmation_scores),
              "validation_paired_uncertainty":paired_bootstrap(data,val,validation_scores)}
    cm.write_json(REPORT / "fixed_results.json", result)
    return result


def write_report(oof, fixed):
    lines = ["# Temporal feature extension experiments", "", protocol()["interpretation"], "",
             "All examples and the six-hour transition endpoint are identical to the original supervised analysis. Features use observations available at or before the current scored hour. No original source, model, deck or report was changed.", "",
             "## Discovery comparisons", "", "Three source/event-stratified patient folds cover discovery once. Within each outer-training set, a further held-out 20% of patients calibrates thresholds. The same capped fitting hours are used across the three variants. AP is pooled from out-of-fold scores; budget results use each fold's independently calibrated threshold.", "",
             "| Variant | OOF AP | AP difference vs baseline (paired 95% interval) | Transitions detected at calibration budget20 | Held-out FP/1000 negative hours |", "|---|---:|---|---:|---:|"]
    for key in VARIANTS:
        p=oof["pooled"][key]; d=oof["paired_uncertainty"]["differences_vs_baseline"].get(key)
        text="Reference" if d is None else f"{d['estimate']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]"
        b=p["budgets"]["20"]
        lines.append(f"| {key} | {p['average_precision']:.5f} | {text} | {b['transitions_detected']}/{b['transitions']} | {b['false_positive_hours_per_1000_negative_hours']:.2f} |")
    lines += ["", "## Reused confirmation and learning curve", "", "The original training/validation/confirmation roles and original250000 fitting rows are held fixed. The full-data curve uses all729495 internal-training hours, with its own training-only preprocessing and validation threshold. There is no final refit. These are exploratory paired comparisons because confirmation was already examined in earlier work.", "",
              "| Variant | Confirmation AP | AP difference vs baseline (paired 95% interval) | Transitions detected at validation budget20 | Confirmation FP/1000 negative hours |", "|---|---:|---|---:|---:|"]
    for key,m in fixed["models"].items():
        d=fixed["paired_uncertainty"]["differences_vs_baseline"].get(key); b=m["confirmation"]["budgets"]["20"]
        text="Reference" if d is None else f"{d['estimate']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]"
        lines.append(f"| {key} | {m['confirmation']['metrics']['average_precision']:.5f} | {text} | {b['transitions_detected']}/{b['transitions']} | {b['false_positive_hours_per_1000_negative_hours']:.2f} |")
    lines += ["", "## Interpretation and limitations", "",
              "The Resp feature is a prior descriptive hypothesis, not a newly independent biomarker. Its upper boundary is relearned from fitting-fold primary first-day medians. An incomplete12-hour recording produces an unavailable feature; within a full window, an unmeasured bin cannot satisfy an upper-state match. Observability and prevalence by outcome/source are reported in the JSON files.", "",
              "A false-positive-hour budget controls calibration only; achieved held-out burdens may differ. Transition detection means at least one positive flag in the next-six-hour target window. It does not ensure the first flag was timely; first-flag and negative-patient counts are also provided. There is no cooldown or persistence in this experiment.", "",
              "Paired patient intervals retain all hours of sampled records and are conditional on frozen predictions. They do not capture model refitting, earlier pattern selection, multiple feature comparisons, or transport to another hospital. Small gains or intervals crossing zero should be treated as inconclusive. Current/recency/missingness/trend-count features can reflect measurement practice as well as physiology.", "",
              "Full-data training changes both fitted population statistics and fitted model, so the learning curve concerns the complete pipeline. No hyperparameter retuning or outcome oversampling was performed. Class-weighted scores are not calibrated risks.", "",
              "## Reproduction", "", "```powershell", "python -m unittest discover -s tests -p test_extension_temporal.py -v", "python scripts/extension_temporal.py", "```", "",
              "Outputs: `reports/extensions/temporal/summary.json`, `oof_results.json`, `fixed_results.json`; scores and models in `derived/extensions/temporal/`. The original dataset arrays are read-only. An explicit `--rerun` replaces this extension's outputs with the same prespecified analysis."]
    (REPORT / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(rerun=False):
    OUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    if (REPORT / "summary.json").exists() and not rerun: raise RuntimeError("Use --rerun to explicitly reproduce completed extension results")
    started=time.time();data=load_dataset()
    cm.write_json(REPORT / "protocol.json", {**protocol(),"data_metadata_sha256":cm.sha256(ROOT/'derived/classification/metadata.json'),
                                            "original_scores_sha256":cm.sha256(ROOT/'derived/classification/confirmation_scores.npz'),
                                            "script_sha256":cm.sha256(__file__)})
    cache=build_cache(data)
    cm.write_json(REPORT / "feature_validation.json",audit_raw_samples(data,cache))
    oof=run_oof(data,cache); fixed=run_fixed(data,cache)
    summary={"protocol":protocol(),"oof":oof,"fixed":fixed,"elapsed_seconds":time.time()-started,
             "score_files":{"discovery_oof":"derived/extensions/temporal/oof_scores.npz","validation":"derived/extensions/temporal/fixed_validation_scores.npz","confirmation":"derived/extensions/temporal/fixed_confirmation_scores.npz"}}
    cm.write_json(REPORT/'summary.json',summary);write_report(oof,fixed)
    print(f"Temporal extensions complete in {time.time()-started:.1f}s",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--rerun",action="store_true")
    run(parser.parse_args().rerun)
