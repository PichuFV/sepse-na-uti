"""Estimate how much hourly signal a clock and one measurement indicator can capture."""
from pathlib import Path

import classification_models as models
import numpy as np
from classification_data import load_dataset
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PRIOR_HOURS = 100
UPPER_BOUNDS = [1, 6, 12, 24, 48, 72, 120]


def main():
    data = load_dataset()
    with np.load(models.DATA / "models_splits.npz") as split:
        fit = split["fitting_row_index"]
        confirmation = split["confirmation_row_index"]
    y = data["y"]
    age = np.searchsorted(UPPER_BOUNDS, data["recorded_row"], side="left")
    lactate = np.isfinite(data["X"][:, data["feature_names"].index("Lactate__recency24h")]).astype(int)
    source = data["patient_source"][data["patient_index"][confirmation]]
    assert not len(np.intersect1d(data["patient_index"][fit], data["patient_index"][confirmation]))
    prevalence = float(y[fit].mean())
    groups = {"constant": (np.zeros_like(age), 1), "recorded_time": (age, 8),
              "lactate_measured": (lactate, 2), "recorded_time_and_lactate_measured": (2*age + lactate, 16)}
    fits, result = {}, []
    for name, (key, size) in groups.items():
        counts = np.bincount(key[fit], minlength=size)
        cases = np.bincount(key[fit], weights=y[fit], minlength=size)
        rates = (cases + PRIOR_HOURS * prevalence) / (counts + PRIOR_HOURS)
        fits[name] = {"training_count":counts.tolist(),"training_positives":cases.astype(int).tolist(),"rates":rates.tolist()}
        for label in ("pooled", "A", "B"):
            ix = confirmation if label == "pooled" else confirmation[source == label]
            score = rates[key[ix]]
            result.append({"variant":name, "source":label, "hours":len(ix),"positives":int(y[ix].sum()),
                           "average_precision":float(average_precision_score(y[ix], score)),
                           "auroc":float(roc_auc_score(y[ix],score)),"brier":float(np.mean((y[ix]-score)**2))})
    output = ROOT / "reports/extensions/simple_baselines"
    output.mkdir(exist_ok=True, parents=True)
    models.write_json(output / "results.json", {"fit_hours":len(fit), "training_prevalence":prevalence,
             "shrinkage_prior_hours":PRIOR_HOURS, "recorded_hour_bin_upper_bounds":UPPER_BOUNDS,
             "fits":fits, "confirmation":result})
    for row in result:
        if row["source"] == "pooled":
            print(row["variant"], round(row["average_precision"],5), round(row["auroc"],4))


if __name__ == "__main__":
    main()
