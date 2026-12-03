"""Adjust a transferred model's threshold on labeled validation records at its destination."""
import json
from pathlib import Path

import extension_transfer as transfer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/extensions/adaptation"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = transfer.load_dataset()
    rows = []
    for training, target in (("A", "B"), ("B", "A")):
        folder = transfer.OUTPUT / f"train_{training}_combined"
        with np.load(transfer.OUTPUT / f"rows_{target}.npz") as split:
            validation = split["validation"]
        with np.load(folder / "scores.npz") as scores:
            confirmation = scores[f"confirmation_{target}_rows"]
            confirm_score = scores[f"confirmation_{target}_score"]
        validation_ids = np.unique(data["patient_index"][validation])
        assert not len(np.intersect1d(validation_ids, data["patient_index"][confirmation]))
        assert np.all(data["patient_source"][validation_ids] == target)
        model = transfer.baseline.XGBClassifier(n_jobs=2)
        model.load_model(folder / "model.ubj")
        with np.load(folder / "preprocessing.npz") as state:
            validation_score = transfer.predict(model, data, validation, state)
        local = transfer.choose_threshold(data["y"][validation], validation_score)
        original = json.loads((folder / "frozen_threshold.json").read_text())
        settings = (("original", original), ("target_validation", local))
        for rule, settings_for_rule in settings:
            result = transfer.evaluate(data, confirmation, confirm_score, settings_for_rule["threshold"])
            rows.append({"training":training, "target":target, "cutoff_source":rule,
                         "threshold":settings_for_rule["threshold"],
                         "threshold_validation_fp_per_1000":settings_for_rule["actual_fp_per_1000_negative_hours"],
                         "target_validation_records":len(validation_ids), "target_validation_hours":len(validation),
                         "average_precision":result["metrics"]["average_precision"],
                         "fp_per_1000_negative_hours":result["metrics"]["false_positive_per_1000_negative_hours"],
                         "false_positive_hours":result["confusion"]["fp"], "detected":result["events"]["transitions_detected"],
                         "events":result["events"]["transitions"], "precision":result["metrics"]["precision"],
                         "first_alert_in_window":result["events"]["transitions_with_first_ever_flag_in_window"]})
        assert rows[-1]["average_precision"] == rows[-2]["average_precision"]
    transfer.write_json(OUT / "results.json", {"budget":20,"family":"combined","comparisons":rows})
    for v in rows:
        print(v["training"], v["target"], v["cutoff_source"], v["detected"], round(v["fp_per_1000_negative_hours"],2))


if __name__ == "__main__":
    main()
