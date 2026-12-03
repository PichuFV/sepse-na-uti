"""Verify saved source-transfer fits without refitting any classifier."""
import json
from pathlib import Path

import classification_models as environment
import numpy as np
from classification_data import load_dataset
from verify_classification import RankedScores

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/extensions/transfer"
OUTPUT = ROOT / "derived/extensions/transfer"


def direct_features(raw, variant):
    # Independent construction instead of importing the extension transformer.
    physiological = raw[:, :102]
    flags = (~np.isfinite(physiological)).astype(np.float32)
    if variant == "values":
        return physiological[:, :68]
    if variant == "observation":
        return np.concatenate([physiological[:, 68:], flags], axis=1)
    return np.concatenate([physiological, flags], axis=1)


def main():
    summary = json.loads((REPORT / "summary.json").read_text(encoding="utf-8"))
    data = load_dataset()
    with np.load(ROOT / "derived/classification/models_splits.npz", allow_pickle=False) as original:
        roles = original["patient_role"]
    records = []
    for result in summary["models"]:
        source, variant = result["training_source"], result["variant"]
        folder = OUTPUT / result["key"]
        with np.load(OUTPUT / f"rows_{source}.npz", allow_pickle=False) as index:
            fit_rows = index["fitting"]
            validation_rows = index["validation"]
        fit_patients = data["patient_index"][fit_rows]
        validation_patients = data["patient_index"][validation_rows]
        assert len(fit_rows) == len(np.unique(fit_rows)) == 100_000
        assert np.all(data["patient_source"][fit_patients] == source)
        assert np.all(data["patient_source"][validation_patients] == source)
        assert np.all(roles[fit_patients] == "training")
        assert np.all(roles[validation_patients] == "validation")
        assert not len(np.intersect1d(fit_patients, validation_patients))
        with np.load(folder / "preprocessing.npz", allow_pickle=False) as stored:
            state = {k:stored[k].copy() for k in stored.files}
        raw_fit = direct_features(data["X"][fit_rows], variant)
        medians = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in raw_fit.T])
        np.testing.assert_array_equal(medians, state["medians"])
        filled = np.where(np.isfinite(raw_fit), raw_fit, medians).astype(np.float32)
        means = filled.mean(axis=0, dtype=np.float64)
        scales = filled.std(axis=0, dtype=np.float64)
        scales[scales == 0] = 1
        np.testing.assert_allclose(means, state["mean"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(scales, state["scale"], rtol=1e-10, atol=1e-10)
        del raw_fit, filled
        model = environment.XGBClassifier(n_jobs=1)
        model.load_model(folder / "model.ubj")
        model.set_params(n_jobs=1)
        with np.load(folder / "scores.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["validation_rows"], validation_rows)
            score, y = saved["validation_score"], data["y"][validation_rows]
            unique, inverse = np.unique(score, return_inverse=True)
            positives = np.bincount(inverse, weights=y)[::-1].cumsum()
            totals = np.bincount(inverse)[::-1].cumsum()
            false_positives = totals - positives
            max_fp = int((len(y) - y.sum()) * 20 // 1000)
            admissible = np.flatnonzero(false_positives <= max_fp)
            expected_threshold = np.nextafter(score.max(), np.inf)
            if len(admissible) and positives[admissible].max() > 0:
                expected_threshold = unique[::-1][admissible[np.argmax(positives[admissible])]]
            threshold = result["operating_point"]["threshold"]
            assert threshold == expected_threshold
            assert ((score >= threshold) & (y == 0)).sum() <= max_fp
            for target in ("A", "B"):
                rows = saved[f"confirmation_{target}_rows"]
                scores = saved[f"confirmation_{target}_score"]
                wanted = np.flatnonzero((data["patient_split"][data["patient_index"]] == "confirmation") &
                                       (data["patient_source"][data["patient_index"]] == target))
                np.testing.assert_array_equal(rows, wanted)
                target_patients = data["patient_index"][rows]
                assert not len(np.intersect1d(fit_patients, target_patients))
                assert not len(np.intersect1d(validation_patients, target_patients))
                y = data["y"][rows]
                _, groups = np.unique(target_patients, return_inverse=True)
                ap, roc, pr = RankedScores(scores, y, groups).curves(np.ones(groups.max() + 1, dtype=np.int32))
                reference = result["confirmation"][target]
                np.testing.assert_allclose([ap, roc, pr], [reference["metrics"]["average_precision"], reference["metrics"]["roc_auc"], reference["metrics"]["pr_auc_trapezoid"]], rtol=1e-10, atol=1e-12)
                flag = scores >= threshold
                tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
                assert reference["confusion"] == {"tp":tp,"fp":fp,"fn":int(y.sum())-tp,"tn":int((y==0).sum())-fp}
                events = set(target_patients[y == 1].tolist())
                detected = set(target_patients[flag & (y == 1)].tolist())
                negatives = set(target_patients.tolist()) - events
                false_patients = set(target_patients[flag].tolist()) & negatives
                assert reference["events"]["transitions"] == len(events)
                assert reference["events"]["transitions_detected"] == len(detected)
                assert reference["events"]["negative_records_ever_flagged"] == len(false_patients)
                positions = np.unique(np.linspace(0, len(rows)-1, 32).astype(int))
                raw = direct_features(data["X"][rows[positions]], variant)
                transformed = np.where(np.isfinite(raw), raw, state["medians"]).astype(np.float32)
                transformed -= state["mean"]
                transformed /= state["scale"]
                np.testing.assert_array_equal(model.predict_proba(transformed)[:, 1], scores[positions])
            records.append({"key":result["key"], "source_only_fit_and_validation":True,
                            "training_only_preprocessing_reproduced":True,"patient_splits_disjoint":True,
                            "validation_budget_threshold_reproduced":True,"both_confirmation_row_sets_exact":True,
                            "metrics_and_event_captures_reproduced":True,"saved_model_predictions_checked":64})
    output = {"status":"passed","fits_verified":len(records),"evaluations_verified":len(records)*2,
              "predict_checks":sum(r["saved_model_predictions_checked"] for r in records),
              "methods":"Independent source/role checks, training-statistic recomputation, unique-score threshold aggregation, rank-based AP/AUC integration, set-based event counts and saved-model prediction checks. No classifier refit.",
              "summary_sha256":environment.sha256(REPORT/'summary.json'),"fits":records}
    environment.write_json(REPORT / "verification.json", output)
    print(json.dumps({k:v for k,v in output.items() if k!='fits'},indent=2))


if __name__ == "__main__":
    main()
