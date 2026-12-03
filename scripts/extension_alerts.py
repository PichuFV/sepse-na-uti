"""Replay alert policies and assess calibration using the three frozen classifiers."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "derived/classification"
OUT = ROOT / "reports/extensions/alerts"
MODELS = ("decision_tree", "random_forest", "xgboost")
BUDGETS = (5, 10, 20, 40)
POLICIES = ((1, 0), (2, 0), (1, 6), (2, 6))
NO_ALERT = float(np.nextafter(np.float32(1), np.float32(2)))


@dataclass
class Split:
    y: np.ndarray
    patient: np.ndarray
    hour: np.ndarray
    lead: np.ndarray
    source: np.ndarray
    scores: dict

    def __post_init__(self):
        assert np.all(np.diff(self.patient) >= 0)
        same = self.patient[1:] == self.patient[:-1]
        assert np.all(np.diff(self.hour)[same] == 1)
        self.ids, self.group = np.unique(self.patient, return_inverse=True)
        self.has_event = np.bincount(self.group, weights=self.y) > 0
        self.n_negative = int(np.sum(self.y == 0))


def load_split(name):
    with np.load(DATA / f"{name}_scores.npz") as stored:
        rows = stored["row_index"]
        assert np.all(rows[1:] > rows[:-1])
        scores = {model: stored[model] for model in MODELS}
    def read(key):
        return np.load(DATA / f"{key}.npy", mmap_mode="r")
    patients = read("patient_index")[rows]
    return Split(read("y")[rows].astype(bool), patients, read("current_iculos")[rows].astype(int),
                 read("transition_distance")[rows], read("patient_source")[patients], scores)


def persistent_score(scores, patient, hour, persistence):
    if persistence == 1:
        return scores
    if persistence != 2:
        raise ValueError("Supported persistence is one or two consecutive hours")
    effective = np.full(len(scores), -np.inf)
    adjacent = (patient[1:] == patient[:-1]) & (np.diff(hour) == 1)
    positions = np.flatnonzero(adjacent) + 1
    effective[positions] = np.minimum(scores[positions], scores[positions - 1])
    return effective


def budget_threshold(scores, y, budget):
    """Lowest attainable validation score threshold within an hourly false-flag cap."""
    negative = np.sort(scores[~y])[::-1]
    max_fp = int(budget * len(negative) // 1000)
    # Equality is positive for all classifiers. A tied score block must enter whole.
    boundary = negative[max_fp]
    allowed = scores[(scores > boundary) & np.isfinite(scores)]
    return float(allowed.min()) if len(allowed) else NO_ALERT


def notifications(effective, patient, hour, cutoff, cooldown):
    candidates = np.flatnonzero(effective >= cutoff)
    if cooldown == 0:
        return candidates
    kept = []
    last_patient, last_hour = -1, -cooldown
    for row in candidates:
        if patient[row] != last_patient or hour[row] - last_hour >= cooldown:
            kept.append(row)
            last_patient, last_hour = patient[row], hour[row]
    return np.asarray(kept, dtype=np.int64)


def tally(split, alerts):
    n = len(split.ids)
    positive = alerts[split.y[alerts]]
    false = alerts[~split.y[alerts]]
    caught = np.bincount(split.group[positive], minlength=n) > 0
    first = alerts[np.r_[True, np.diff(split.group[alerts]) != 0]] if len(alerts) else alerts
    detected_lead = np.zeros(n, dtype=int)
    np.maximum.at(detected_lead, split.group[positive], split.lead[positive])
    return {
        "alerts": len(alerts), "true_alerts": len(positive), "false_alerts": len(false),
        "fp_per_1000_negative_hours": 1000 * len(false) / split.n_negative,
        "precision": float(len(positive) / len(alerts)) if len(alerts) else None,
        "detected": int(caught.sum()), "events": int(split.has_event.sum()),
        "first_alert_in_window": int(split.y[first].sum()),
        "event_recall": float(caught.sum() / split.has_event.sum()),
        "negative_records_alerted": len(np.unique(split.group[false][~split.has_event[split.group[false]]])),
        "median_lead_among_detections": float(np.median(detected_lead[caught])) if caught.any() else None,
    }


def select_policy(split, score, budget, grid):
    # Fixed validation-only grid. Cooldown can shift the timing of an alert, so
    # explicit replay is necessary and monotonicity of event recall is not assumed.
    best = None
    for persistence, cooldown in POLICIES:
        effective = persistent_score(score, split.patient, split.hour, persistence)
        for cutoff in grid:
            result = tally(split, notifications(effective, split.patient, split.hour, cutoff, cooldown))
            if result["fp_per_1000_negative_hours"] > budget:
                continue
            rank = (result["detected"], result["first_alert_in_window"], -result["false_alerts"], cutoff)
            if best is None or rank > best[0]:
                best = (rank, persistence, cooldown, float(cutoff), result)
    _, persistence, cooldown, cutoff, result = best
    return persistence, cooldown, cutoff, result


def score_logit(scores):
    return logit(np.clip(np.asarray(scores, dtype=np.float64), 1e-8, 1 - 1e-8))


def calibrator(y, scores):
    x = score_logit(scores)
    def loss(theta):
        z = theta[0] + theta[1] * x
        residual = expit(z) - y
        return (np.mean(np.logaddexp(0, z) - y * z),
                np.array([np.mean(residual), np.mean(residual * x)]))
    fit = minimize(loss, [float(logit(y.mean())), 1.], jac=True, method="L-BFGS-B",
                   bounds=[(None, None), (0., None)], options={"gtol":1e-10, "ftol":1e-14})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def probability_errors(y, probability):
    p = np.clip(probability, 1e-12, 1 - 1e-12)
    return {"brier": float(np.mean((p - y) ** 2)), "mean_score": float(p.mean()),
            "observed": float(y.mean()), "log_loss": float(-np.mean(np.where(y, np.log(p), np.log1p(-p))))}


def export_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    val = load_split("validation")
    test = load_split("confirmation")
    assert not len(np.intersect1d(val.ids, test.ids))
    hourly, replay, selected, calibration, reliability = [], [], [], [], []
    operating = {}
    for model in MODELS:
        v, t = val.scores[model], test.scores[model]
        for budget in BUDGETS:
            cutoff = budget_threshold(v, val.y, budget)
            for name, split in (("validation", val), ("confirmation", test)):
                scored = split.scores[model]
                result = tally(split, np.flatnonzero(scored >= cutoff))
                hourly.append({"model":model, "budget":budget, "threshold":cutoff, "split":name, **result})
                if name == "validation":
                    assert result["fp_per_1000_negative_hours"] <= budget
                if budget == 20 and name == "confirmation":
                    operating[model] = np.unique(split.group[split.y & (scored >= cutoff)])
        cutoff = budget_threshold(v, val.y, 20)
        for persistence, cooldown in POLICIES:
            for name, split in (("validation", val), ("confirmation", test)):
                effective = persistent_score(split.scores[model], split.patient, split.hour, persistence)
                results = tally(split, notifications(effective, split.patient, split.hour, cutoff, cooldown))
                replay.append({"model":model, "split":name, "fixed_hourly_threshold":cutoff,
                               "persistence":persistence, "minimum_alert_spacing_hours":cooldown, **results})
        # Choose one repeat-notification policy per model. Percentile grid is
        # fixed in advance, with additional cutoffs from all four hourly budgets.
        fractions = np.r_[np.linspace(.5,.95,19), np.linspace(.955,.995,9), .998,.999,1.]
        grid = np.unique(np.r_[np.quantile(v, fractions, method="higher"),
                               [budget_threshold(v, val.y, b) for b in BUDGETS], NO_ALERT])
        persistence, cooldown, cutoff, chosen = select_policy(val, v, 20, grid)
        effective = persistent_score(t, test.patient, test.hour, persistence)
        alerts = notifications(effective, test.patient, test.hour, cutoff, cooldown)
        for name, result in (("validation", chosen), ("confirmation", tally(test, alerts))):
            selected.append({"model":model, "split":name, "threshold":cutoff, "persistence":persistence,
                             "minimum_alert_spacing_hours":cooldown, **result})
        intercept, slope = calibrator(val.y, v)
        calibrated = expit(intercept + slope * score_logit(t))
        for source in ("pooled","A","B"):
            mask = np.ones(len(t), dtype=bool) if source == "pooled" else test.source == source
            for which, p in (("original", t), ("recalibrated", calibrated),
                             ("validation_prevalence", np.full(len(t),val.y.mean()))):
                calibration.append({"model":model, "source":source, "score":which,
                                    "calibration_intercept":intercept, "calibration_slope":slope,
                                    **probability_errors(test.y[mask],p[mask])})
        boundaries = np.unique(np.quantile(v,np.arange(1,10)/10))
        groups = np.searchsorted(boundaries,t,side="left")
        for group in np.unique(groups):
            mask = groups == group
            reliability.append({"model":model,"bin":int(group)+1,"hours":int(mask.sum()),
                                "mean_raw":float(t[mask].mean()),"mean_recalibrated":float(calibrated[mask].mean()),
                                "observed":float(test.y[mask].mean())})
    # Conditional paired event-recall comparison at the common hourly budget.
    events = np.flatnonzero(test.has_event)
    dif = np.isin(events, operating["xgboost"]).astype(int) - np.isin(events, operating["random_forest"]).astype(int)
    rng = np.random.default_rng(42)
    draws = rng.choice(dif, size=(4000,len(dif))).mean(axis=1)
    pair = {"events":len(events),"xgb_only":int((dif==1).sum()),"rf_only":int((dif==-1).sum()),
            "event_recall_difference_xgb_minus_rf":float(dif.mean()),
            "ci95":np.quantile(draws,[.025,.975]).tolist(),"paired_event_bootstrap_draws":4000}
    for name, rows in (("hourly_budgets",hourly),("fixed_threshold_policies",replay),("selected_policies",selected),
                       ("calibration",calibration),("reliability",reliability)):
        export_csv(name + ".csv", rows)
    output = {"hourly_budgets":hourly,"fixed_threshold_policies":replay,"selected_policies":selected,
              "calibration":calibration,"paired_comparison_20":pair,
              "score_sha256":{s:hashlib.sha256((DATA / f"{s}_scores.npz").read_bytes()).hexdigest()
                              for s in ("validation","confirmation")}}
    (OUT / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n",encoding="utf-8")
    print(f"Completed {len(hourly)} hourly comparisons and {len(replay)} persistence/cooldown evaluations.")


if __name__ == "__main__":
    main()
