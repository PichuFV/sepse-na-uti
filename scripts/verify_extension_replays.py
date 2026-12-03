"""Reconstruct saved extension findings using alternative counting implementations."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/extensions"
DATA = ROOT / "derived/classification"


def result(section):
    return json.loads((OUT / section / "results.json").read_text())


def load(key):
    return np.load(DATA / (key + ".npy"), mmap_mode="r")


def check_flags(scores, y, ids, h, cutoff, persistence, spacing):
    high = scores >= cutoff
    if persistence == 2:
        high = high & np.r_[False, high[:-1] & (ids[1:] == ids[:-1]) & (np.diff(h) == 1)]
    emitted = []
    last = {}
    for i in np.flatnonzero(high):
        if ids[i] not in last or h[i] >= last[ids[i]] + spacing:
            last[ids[i]] = h[i]
            emitted.append(i)
    rows = np.asarray(emitted, dtype=int)
    true = rows[y[rows]]
    first = [next(group) for _, group in itertools.groupby(rows, key=lambda i: ids[i])]
    return len(rows)-len(true), len(set(ids[true])), int(sum(bool(y[i]) for i in first))


def check_alerts():
    report = result("alerts")
    checked = calibrations = 0
    for split in ("validation","confirmation"):
        with np.load(DATA / (split + "_scores.npz")) as file:
            rows = file["row_index"]
            y, ids, hour = load("y")[rows].astype(bool), load("patient_index")[rows], load("current_iculos")[rows]
            for table in ("hourly_budgets","selected_policies","fixed_threshold_policies"):
                for row in report[table]:
                    if row["split"] != split:
                        continue
                    cutoff = row.get("threshold", row.get("fixed_hourly_threshold"))
                    false, caught, first = check_flags(file[row["model"]], y, ids, hour, cutoff, row.get("persistence",1),
                                                       row.get("minimum_alert_spacing_hours",0))
                    assert (false,caught,first) == (row["false_alerts"],row["detected"],row["first_alert_in_window"])
                    if table == "hourly_budgets" and split == "validation":
                        # The next lower attained cutoff must break the ceiling.
                        s = file[row["model"]]
                        below = s[s < cutoff]
                        maximum = int((~y).sum()) * row["budget"] // 1000
                        assert false <= maximum and (not len(below) or ((s >= below.max()) & ~y).sum() > maximum)
                    checked += 1
            if split == "validation":
                prior = float(y.mean())
                continue
            source = load("patient_source")[ids]
            for row in report["calibration"]:
                s = file[row["model"]].astype(float)
                if row["score"] == "recalibrated":
                    clipped = np.clip(s, 1e-8, 1-1e-8)
                    odds = np.exp(row["calibration_intercept"]) * (clipped / (1-clipped))**row["calibration_slope"]
                    s = odds / (1 + odds)
                elif row["score"] == "validation_prevalence":
                    s = np.full(len(y), prior)
                mask = np.ones(len(y), bool) if row["source"] == "pooled" else source == row["source"]
                np.testing.assert_allclose(np.mean((s[mask]-y[mask])**2), row["brier"], rtol=1e-7)
                calibrations += 1
    return checked, calibrations


def check_matches():
    with np.load(ROOT / "derived/temporal_windows.npz") as raw:
        index = int(np.flatnonzero(raw["variables"] == "Resp")[0])
        mask = raw["split"] == "confirmation"
        state = raw["states_12h_observed"][mask,:,index]
        is_hit = np.all(state[:,0:3] == 2, axis=1) | np.all(state[:,1:4] == 2, axis=1)
        checkable = np.all(state[:,0:3] != 3, axis=1) | np.all(state[:,1:4] != 3, axis=1)
        keys = zip(raw["source"][mask],raw["patient_id"][mask],raw["reference_hour"][mask],raw["role"][mask])
        flags = dict(zip(keys, zip(is_hit,checkable)))
    with (OUT / "matching/original_pairs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for role in ("case","control"):
                k = row["source"], row[role+"_id"], int(row["reference_hour"]), role
                assert flags.pop(k) == (int(row[role+"_pattern"]),int(row[role+"_observable"]))
    assert not flags
    return int(mask.sum())


def check_simple():
    report = result("simple_baselines")
    with np.load(DATA / "models_splits.npz") as split:
        fit, test = split["fitting_row_index"], split["confirmation_row_index"]
    clock = np.digitize(load("recorded_row"), report["recorded_hour_bin_upper_bounds"], right=True)
    names = json.loads((DATA / "feature_names.json").read_text())
    ever = np.isfinite(load("X")[:,names.index("Lactate__recency24h")])
    source = load("patient_source")[load("patient_index")[test]]
    y = load("y")
    states = {"constant":np.zeros_like(clock), "recorded_time":clock, "lactate_measured":ever,
              "recorded_time_and_lactate_measured":2*clock+ever}
    for name, key in states.items():
        cells = report["fits"][name]
        rates = []
        for i in range(len(cells["rates"])):
            yy = y[fit][key[fit] == i]
            assert (len(yy), yy.sum()) == (cells["training_count"][i], cells["training_positives"][i])
            rates.append((yy.sum() + 100*y[fit].mean()) / (len(yy)+100))
        np.testing.assert_allclose(rates, cells["rates"])
        for row in (x for x in report["confirmation"] if x["variant"] == name):
            rows = test if row["source"] == "pooled" else test[source == row["source"]]
            scores, labels = np.asarray(rates)[key[rows].astype(int)], y[rows]
            ap = sum(labels[scores == t].sum() * labels[scores >= t].mean() for t in np.unique(scores)) / labels.sum()
            np.testing.assert_allclose(ap, row["average_precision"], atol=1e-10)
    return len(report["confirmation"])


def check_adaptation():
    data = result("adaptation")["comparisons"]
    for row in data:
        path = ROOT / "derived/extensions/transfer" / ("train_" + row["training"] + "_combined") / "scores.npz"
        with np.load(path) as file:
            ix = file["confirmation_"+row["target"]+"_rows"]
            s = file["confirmation_"+row["target"]+"_score"]
        y, ids = load("y")[ix].astype(bool), load("patient_index")[ix]
        fp, detected, first = check_flags(s,y,ids,load("current_iculos")[ix],row["threshold"],1,0)
        assert (fp,detected,first) == (row["false_positive_hours"],row["detected"],row["first_alert_in_window"])
    return len(data)


def check_rule_transport():
    comparison = result("rule_transport")
    with np.load(ROOT / "derived/primary_features.npz") as data:
        medians = data["medians"]
        names = list(data["variable_names"])
        y, source, split = data["outcome"].astype(bool), data["source"], data["split"]
    with (OUT / "rule_transport/evaluations.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        edges = comparison["source_selection"][row["training_source"]]["source_fitted_edges"]
        subset = (source == row["source"]) & (split == "confirmation")
        selected = subset.copy()
        for item in row["antecedent"].split(" AND "):
            variable, state = item.split("=")
            values = medians[:,names.index(variable)]
            if state in ("observed","missing","unobserved"):
                selected &= (np.isfinite(values) if state == "observed" else ~np.isfinite(values))
            else:
                low, high = edges[variable]
                selected &= {"lower":values <= low, "middle":(values > low) & (values <= high), "upper":values > high}[state]
        n, pos = int(selected.sum()), int((selected & y).sum())
        assert (n,pos) == (int(row["antecedent_count"]),int(row["joint_count"]))
        expected = pos / n / y[subset].mean() if n else None
        if n:
            np.testing.assert_allclose(expected, float(row["lift"]))
        else:
            assert row["lift"] == ""
    return len(rows)


def check_conditional_concordance():
    with np.load(DATA / "confirmation_scores.npz") as original:
        rows = original["row_index"]
        scores = {k:original[k] for k in ("decision_tree","random_forest","xgboost")}
    with np.load(ROOT / "derived/extensions/clock/confirmation_scores.npz") as clock:
        np.testing.assert_array_equal(rows,clock["row_index"])
        scores["clock_xgboost"] = clock["clock_xgboost"]
        scores["recorded_time_and_lactate_measured"] = clock["simple_time_lactate"]
    hour = load("recorded_row")[rows]
    source = load("patient_source")[load("patient_index")[rows]]
    scores["recorded_time"] = hour  # any clock-only score is constant inside an exact-time group
    y = load("y")[rows].astype(bool)
    order = np.lexsort((hour,source))
    breaks = (source[order][1:] != source[order][:-1]) | (np.diff(hour[order]) != 0)
    strata = np.split(order, np.where(breaks)[0]+1)
    records = result("conditional_ranking")["confirmation"]
    for model, score in scores.items():
        results = {scope:[0,0.] for scope in ("pooled","A","B","first_48_hours")}
        for indices in strata:
            outcome = y[indices]
            m, n = int(outcome.sum()), int((~outcome).sum())
            if not (m and n):
                continue
            u = rankdata(score[indices])[outcome].sum() - m*(m+1)/2
            for scope in ["pooled",str(source[indices[0]])] + (["first_48_hours"] if hour[indices[0]] <= 48 else []):
                results[scope][0] += m
                results[scope][1] += u/n
        for record in (r for r in records if r["model"] == model):
            count, credit = results[record["scope"]]
            assert count == record["eligible_positive_hours"]
            np.testing.assert_allclose(credit/count,record["conditional_concordance"],atol=1e-10)
    return len(records)


if __name__ == "__main__":
    policies, brier = check_alerts()
    evidence = {"alert_policies_and_splits":policies,"calibration_brier_comparisons":brier,
                "archived_case_and_control_windows":check_matches(),"lookup_model_average_precisions":check_simple(),
                "transfer_threshold_evaluations":check_adaptation(), "rule_transport_evaluations":check_rule_transport(),
                "same_time_concordances":check_conditional_concordance()}
    (OUT / "replay_verification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(evidence)
