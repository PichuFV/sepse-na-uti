"""Independently check supervised endpoints and evaluate complete held-out stays."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "derived/classification"
REPORT = ROOT / "reports/classification"
MODELS = ("decision_tree", "random_forest", "xgboost")


def csv_records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_outcomes():
    """Reconstruct every eligible hour from the earlier audit and split manifest."""
    audit = {r["patient_id"]: r for r in csv_records(ROOT / "reports/audit/patient_summary.csv")}
    splits = {r["patient_id"]: r["split"] for r in csv_records(ROOT / "reports/cohorts/patient_splits.csv")}
    ids = np.load(DATA / "patient_ids.npy").astype(str)
    patients = np.load(DATA / "patient_index.npy")
    hours = np.load(DATA / "current_iculos.npy")
    outcome = np.load(DATA / "y.npy")
    if len(set(ids)) != len(ids) or set(ids) != set(audit) or set(ids) != set(splits):
        raise ValueError("Patient manifest does not match the source audit.")
    counts = np.bincount(patients, minlength=len(ids))
    first = np.array([int(float(audit[i]["first_iculos"])) for i in ids])
    last = np.array([int(float(audit[i]["last_iculos"])) for i in ids])
    transition = np.array([int(float(audit[i]["first_positive_iculos"])) if audit[i]["first_positive_iculos"] else -1 for i in ids])
    observed = transition >= 0
    expected = np.where(observed, transition - first, np.maximum(0, last - first + 1 - 6))
    np.testing.assert_array_equal(counts, expected)
    # Every record has exactly its expected consecutive prediction hours.
    boundaries = np.r_[True, np.diff(patients) != 0]
    np.testing.assert_array_equal(patients[boundaries], np.flatnonzero(counts))
    np.testing.assert_array_equal(hours[boundaries], first[patients[boundaries]])
    np.testing.assert_array_equal(np.diff(hours)[~boundaries[1:]], 1)
    lead = transition[patients] - hours
    np.testing.assert_array_equal(outcome, (lead >= 1) & (lead <= 6))
    truncated = hours + 6 > last[patients]
    assert not np.any(truncated & (outcome == 0))
    held = np.array([splits[i] == "confirmation" for i in ids])[patients]
    return patients, outcome, lead, held, truncated


class RankedScores:
    """Threshold-tied rankings reused for each whole-record bootstrap resample."""
    def __init__(self, score, y, group):
        order = np.argsort(-score, kind="stable")
        descending = score[order]
        self.group = group[order]
        self.y = y[order]
        self.ends = np.r_[np.flatnonzero(descending[:-1] != descending[1:]), len(order) - 1]
        positive_at_end = np.cumsum(self.y, dtype=np.int64)[self.ends]
        self.positive_ends = self.ends[np.diff(positive_at_end, prepend=0) > 0]

    def average_precision(self, multiplicity):
        weights = multiplicity[self.group]
        totals = np.cumsum(weights, dtype=np.int64)[self.positive_ends]
        tp = np.cumsum(weights * self.y, dtype=np.int64)[self.positive_ends]
        precision = np.divide(tp, totals, out=np.zeros(len(tp)), where=totals > 0)
        return np.sum(precision * np.diff(tp, prepend=0)) / tp[-1]

    def curves(self, multiplicity):
        weights = multiplicity[self.group]
        total = np.cumsum(weights, dtype=np.int64)[self.ends]
        tp = np.cumsum(weights * self.y, dtype=np.int64)[self.ends]
        precision = np.divide(tp, total, out=np.ones(len(tp)), where=total > 0)
        recall = tp / tp[-1]
        fpr = (total - tp) / (total[-1] - tp[-1])
        ap = np.sum(precision * np.diff(recall, prepend=0))
        return float(ap), float(np.trapezoid(np.r_[0., recall], np.r_[0., fpr])), float(np.trapezoid(np.r_[1., precision], np.r_[0., recall]))


def alert_results(y, group, flag, lead):
    n = int(group.max()) + 1
    counts = np.bincount(group, minlength=n)
    event = np.bincount(group, weights=y, minlength=n) > 0
    detected = np.bincount(group, weights=flag & (y == 1), minlength=n) > 0
    ever_flag = np.bincount(group, weights=flag, minlength=n) > 0
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    earliest = np.zeros(n)
    selected = flag & (y == 1)
    np.maximum.at(earliest, group[selected], lead[selected])
    alerted_events = group[flag & event[group]]
    first_flag_in_window = 0
    if len(alerted_events):
        # On an event-positive record a larger lead always means an earlier hour.
        first_leads = np.zeros(n, dtype=int)
        np.maximum.at(first_leads, alerted_events, lead[flag & event[group]])
        first_flag_in_window = int(np.sum((first_leads >= 1) & (first_leads <= 6)))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=tp/max(tp+fp,1), sensitivity=tp/(tp+fn),
                specificity=tn/(tn+fp), f1=2*tp/max(2*tp+fp+fn,1),
                transitions_detected=int(detected.sum()), transitions=int(event.sum()),
                event_sensitivity=float(detected.sum()/event.sum()),
                transitions_with_first_ever_flag_in_window=first_flag_in_window,
                false_flags_per_100_scored_hours=100*fp/len(y),
                negative_records_ever_flagged=int((ever_flag & ~event).sum()),
                negative_records=int((~event).sum()),
                median_earliest_true_flag_hours_before_label=float(np.median(earliest[detected])) if detected.any() else None,
                scored_hours=int(counts.sum()))


def intervals(values):
    return np.quantile(values, [.025, .975]).tolist()


def evaluate(scores, thresholds):
    patients, outcome, lead, held, truncated = verify_outcomes()
    rows = scores["row_index"]
    np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(held))
    y = outcome[rows]
    _, group = np.unique(patients[rows], return_inverse=True)
    n = int(group.max()) + 1
    results = {}
    ranked = {}
    for name in MODELS:
        score = scores[name]
        if score.shape != y.shape or not np.all((score >= 0) & (score <= 1)):
            raise ValueError(f"Invalid confirmation scores for {name}")
        ranked[name] = RankedScores(score, y, group)
        flag = score >= thresholds[name]
        result = alert_results(y, group, flag, lead[rows])
        ap, roc, pr = ranked[name].curves(np.ones(n, dtype=np.int32))
        result.update(average_precision=ap, roc_auc=roc, pr_auc_trapezoidal=pr)
        results[name] = result
    seed = 20261201
    rng = np.random.default_rng(seed)
    draws = 400
    # A draw keeps every hour belonging to the sampled patient record. All models
    # share draws, giving paired uncertainty for differences in average precision.
    aps = {name: np.empty(draws) for name in MODELS}
    for draw in range(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n).astype(np.int32)
        for name in MODELS:
            aps[name][draw] = ranked[name].average_precision(weights)
    for name in MODELS:
        results[name]["average_precision_ci95"] = intervals(aps[name])
    differences = {}
    for i, name in enumerate(MODELS):
        for other in MODELS[:i]:
            differences[f"{name}_minus_{other}"] = {
                "estimate": results[name]["average_precision"] - results[other]["average_precision"],
                "ci95": intervals(aps[name] - aps[other]),
            }
    return {
        "eligible_hours": int(len(held)), "eligible_positive_hours": int(outcome.sum()),
        "confirmation_hours": int(len(y)), "confirmation_positive_hours": int(y.sum()),
        "confirmation_positive_prevalence": float(y.mean()),
        "incomplete_horizon_positives": int(truncated.sum()),
        "incomplete_horizon_positives_confirmation": int(truncated[held].sum()),
        "bootstrap": {"replicates": draws, "seed": seed, "unit": "confirmation patient record",
                      "method": "paired percentile intervals, conditional on fitted models"},
        "models": results, "paired_ap_differences": differences,
    }


def verify_selection(thresholds):
    y = np.load(DATA / "y.npy", mmap_mode="r")
    patients = np.load(DATA / "patient_index.npy", mmap_mode="r")
    with np.load(DATA / "models_splits.npz") as split, np.load(DATA / "validation_scores.npz") as scores:
        validation = scores["row_index"]
        np.testing.assert_array_equal(validation, split["validation_row_index"])
        groups = []
        for key in ("training_row_index", "validation_row_index", "confirmation_row_index"):
            groups.append(np.unique(patients[split[key]]))
        for i, group in enumerate(groups):
            for other in groups[:i]:
                assert len(np.intersect1d(group, other)) == 0
        training = split["training_row_index"]
        fit = split["fitting_row_index"]
        assert len(np.unique(fit)) == len(fit) and np.all(np.isin(fit, training))
        labels = y[validation]
        for name in MODELS:
            unique, inv = np.unique(scores[name], return_inverse=True)
            positive_counts = np.bincount(inv, weights=labels)
            tp = positive_counts[::-1].cumsum()
            flags = np.bincount(inv)[::-1].cumsum()
            f1 = 2 * tp / (flags + labels.sum())
            np.testing.assert_equal(unique[::-1][np.argmax(f1)], thresholds[name])
    return {"patient_roles_disjoint": True, "fit_rows_subset_of_training": True,
            "all_three_validation_f1_thresholds_reproduced": True}


def main():
    metrics_path = REPORT / "metrics.json"
    published = json.loads(metrics_path.read_text(encoding="utf-8"))
    models = {m["key"]: m for m in published["models"]}
    thresholds = {name: models[name]["threshold"] for name in MODELS}
    selection = verify_selection(thresholds)
    with np.load(DATA / "confirmation_scores.npz") as scores:
        report = evaluate(scores, thresholds)
    for name, result in report["models"].items():
        source = models[name]
        for key in ("tp", "tn", "fp", "fn"):
            assert result[key] == source["confusion"][key]
        for key, reference in (("average_precision", "average_precision"), ("roc_auc", "roc_auc"),
                               ("pr_auc_trapezoidal", "pr_auc_trapezoid"), ("f1", "f1"),
                               ("precision", "precision"), ("sensitivity", "recall"), ("specificity", "specificity")):
            np.testing.assert_allclose(result[key], source["metrics"][reference], rtol=1e-10, atol=1e-12)
    report.update(selection)
    report.update({"verified": True, "source_metrics_sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest()})
    output = REPORT / "verification.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified thresholds, splits and all three metrics sets. Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
