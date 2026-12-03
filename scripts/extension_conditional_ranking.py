"""Compare each positive hour to negatives in the same hospital at the same recorded hour."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "derived/classification"
OUT = ROOT / "reports/extensions/conditional_ranking"


def same_time_concordance(labels, scores, strata):
    """Each comparable positive hour gets equal weight. Score ties receive half credit."""
    per_stratum = []
    for key, rows in strata:
        y = labels[rows]
        positive = scores[rows[y]]
        negative = np.sort(scores[rows[~y]])
        if not len(positive) or not len(negative):
            continue
        left = np.searchsorted(negative, positive, side="left")
        right = np.searchsorted(negative, positive, side="right")
        n = len(positive)
        per_stratum.append((key, n, float(np.sum((left + right) / (2 * len(negative))))))
    return per_stratum


def main():
    def read(key):
        return np.load(DATA / f"{key}.npy", mmap_mode="r")
    with np.load(DATA / "confirmation_scores.npz") as frozen:
        ix = frozen["row_index"]
        scores = {model: frozen[model] for model in ("decision_tree","random_forest","xgboost")}
    with np.load(ROOT / "derived/extensions/clock/confirmation_scores.npz") as augmented:
        np.testing.assert_array_equal(ix, augmented["row_index"])
        scores["clock_xgboost"] = augmented["clock_xgboost"]
    summary = json.loads((ROOT / "reports/extensions/simple_baselines/results.json").read_text())
    elapsed = read("recorded_row")[ix]
    band = np.searchsorted(summary["recorded_hour_bin_upper_bounds"], elapsed)
    names = json.loads((DATA / "feature_names.json").read_text())
    lactate = np.isfinite(read("X")[ix, names.index("Lactate__recency24h")]).astype(int)
    for model, cells in (("recorded_time", band), ("recorded_time_and_lactate_measured", band*2 + lactate)):
        scores[model] = np.array(summary["fits"][model]["rates"])[cells]
    label = read("y")[ix].astype(bool)
    source = read("patient_source")[read("patient_index")[ix]]
    keys = np.rec.fromarrays([source, elapsed], names=["source","hour"])
    ordered = np.argsort(keys, order=["source", "hour"])
    boundaries = np.flatnonzero(keys[ordered][1:] != keys[ordered][:-1]) + 1
    strata = [((str(source[r[0]]), int(elapsed[r[0]])), r) for r in np.split(ordered, boundaries)]
    out = []
    for model, score in scores.items():
        parts = same_time_concordance(label, score, strata)
        for scope in ("pooled", "A", "B", "first_48_hours"):
            subset = [(n, credit) for (s,t), n, credit in parts
                      if scope == "pooled" or scope == s or (scope == "first_48_hours" and t <= 48)]
            n = sum(x for x,_ in subset)
            total = np.sum(label & (np.ones(len(ix), dtype=bool) if scope == "pooled" else
                                    (elapsed <= 48 if scope == "first_48_hours" else source == scope)))
            out.append({"model":model,"scope":scope,"eligible_positive_hours":n, "all_positive_hours":int(total),
                        "eligible_strata":len(subset),"conditional_concordance":sum(a for _,a in subset)/n})
    assert all(p["conditional_concordance"] == .5 for p in out if p["model"] == "recorded_time")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"confirmation":out}, indent=2) + "\n", encoding="utf-8")
    print([(p["model"], round(p["conditional_concordance"],4), p["eligible_positive_hours"]) for p in out if p["scope"]=="pooled"])


if __name__ == "__main__":
    main()
