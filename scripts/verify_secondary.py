"""Independently check secondary cohorts, fitted parameters and reported estimates.

No analysis implementation is imported. The stability fits and bootstrap draws
are checked structurally and via saved aggregates, not recomputed here.
"""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]


def obj(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def arrays(path):
    with np.load(ROOT / path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(a, b, message="Values disagree"):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-8, equal_nan=True, err_msg=message)


def ari(a, b):
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    choose2 = lambda x: np.sum(x * (x - 1) / 2)
    observed = choose2(table)
    aa, bb, total = choose2(table.sum(axis=1)), choose2(table.sum(axis=0)), len(a) * (len(a) - 1) / 2
    expected = aa * bb / total
    denominator = (aa + bb) / 2 - expected
    return float((observed - expected) / denominator) if denominator else 1.0


def silhouette(x, labels):
    groups = np.unique(labels)
    if not 1 < len(groups) < len(x):
        return 0.0
    sizes = {g: int(np.sum(labels == g)) for g in groups}
    result = []
    for start in range(0, len(x), 256):
        distance = cdist(x[start:start + 256], x)
        for j, own in enumerate(labels[start:start + 256]):
            if sizes[own] == 1:
                result.append(0.0)
                continue
            a = distance[j, labels == own].sum() / (sizes[own] - 1)
            b = min(distance[j, labels == g].mean() for g in groups if g != own)
            result.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return float(np.mean(result))


def verify_variant(name, report_dir, cache_dir, audit, manifest, primary):
    d = arrays(cache_dir / "input.npz")
    pre = obj(report_dir / "preprocessing.json")
    summary = obj(report_dir / "summary.json")
    x = arrays(cache_dir / "prepared.npz")["X"]
    pca = arrays(cache_dir / "pca.npz")
    scores = arrays(cache_dir / "scores.npz")["scores"]
    discovery, confirmation = d["split"] == "discovery", d["split"] == "confirmation"
    expected = set()
    for pid, row in audit.items():
        valid = row["time_valid"] == row["label_valid"] == "True"
        first_positive = float(row["first_positive_iculos"]) if row["first_positive_iculos"] else np.inf
        minimum = 24 if name == "expanded" else 48 if name == "horizon48" else 25
        if valid and float(row["first_iculos"]) == 1 and int(row["hours"]) >= minimum and first_positive > 24:
            expected.add(pid)
    require(set(d["patient_id"]) == expected, f"{name}: cohort membership")
    for i, pid in enumerate(d["patient_id"]):
        row = audit[str(pid)]
        require(d["split"][i] == manifest[str(pid)]["split"] and d["source"][i] == row["source"], "Global split/source changed")
        first_positive = float(row["first_positive_iculos"]) if row["first_positive_iculos"] else np.inf
        if name == "expanded" and int(row["hours"]) == 24:
            require(np.isnan(d["outcome"][i]), "No-follow-up outcome must remain unknown")
        else:
            outcome = 25 <= first_positive <= 48 if name == "horizon48" else np.isfinite(first_positive)
            require(d["outcome"][i] == int(outcome), "Incorrect outcome horizon")
    selected = np.flatnonzero(np.logical_and.reduce([
        np.isfinite(d["features"][discovery & (d["source"] == source)]).mean(axis=0) >= .70 for source in ("A", "B")]))
    values = d["features"][discovery][:, selected]
    medians = np.nanmedian(values, axis=0)
    filled = np.where(np.isfinite(values), values, medians)
    scale = filled.std(axis=0)
    keep = scale > 0
    selected, medians, means, scale = selected[keep], medians[keep], filled.mean(axis=0)[keep], scale[keep]
    require(selected.tolist() == pre["selected_indices"], "Discovery coverage selection differs")
    close(medians, pre["median_imputation"])
    close(means, pre["mean"])
    close(scale, pre["scale"])
    raw = d["features"][:, selected]
    close(x, (np.where(np.isfinite(raw), raw, medians) - means) / scale)
    for j, variable in zip(selected, pre["selected_variables"]):
        v = d["features"][discovery, j]
        close(np.quantile(v[np.isfinite(v)], [1/3, 2/3]), pre["tertile_edges"][variable])
    cov = np.cov(x[discovery], rowvar=False)
    eigenvalues = np.linalg.eigvalsh(cov)[::-1]
    close(pca["explained_variance"], eigenvalues)
    close(pca["components"] @ pca["components"].T, np.eye(len(eigenvalues)))
    close(pca["mean"], x[discovery].mean(axis=0))
    close(pca["components"] @ cov @ pca["components"].T, np.diag(eigenvalues))
    close(scores, (x - pca["mean"]) @ pca["components"].T)
    ratios = eigenvalues / eigenvalues.sum()
    count = int(np.searchsorted(ratios.cumsum(), .8) + 1)
    require(count == summary["pca_components_80"], "80% PCA target differs")
    active = obj(cache_dir / "active_signature.json")
    checkpoint = cache_dir / "checkpoints" / active["signature"][:20]
    require(active["engine_sha256"] == digest("scripts/secondary_models.py"), "Stale secondary engine cache")
    require(active["numerics_sha256"] == digest("scripts/numerics.py"), "Stale numerical cache")
    metrics = rows(report_dir / "candidate_metrics.csv")
    stability = rows(report_dir / "stability.csv")
    sample = np.load(ROOT / cache_dir / "silhouette_discovery_indices.npy")
    require(len(stability) == 150 and {int(r["k"]) for r in metrics} == set(range(2, 7)), "Incomplete k/stability evaluation")
    for row in metrics:
        k = int(row["k"])
        model = arrays(checkpoint / f"candidate_k{k}.npz")
        labels = cdist(scores[discovery, :count], model["centers"], metric="sqeuclidean").argmin(axis=1)
        require(np.array_equal(labels, model["labels"]), "Candidate nearest-center assignments differ")
        close(float(row["silhouette"]), silhouette(scores[discovery, :count][sample], labels[sample]))
        close(float(row["smallest_cluster_fraction"]), np.bincount(labels, minlength=k).min() / discovery.sum())
        values = [float(r["ari"]) for r in stability if int(r["k"]) == k]
        require(len(values) == 30, "Missing stability subsamples")
        close(float(row["stability_median_ari"]), np.median(values))
        require(int(model["n_init"]) == int(model["converged_initializations"]) == 20, "Candidate initialization convergence")
        for r in (r for r in stability if int(r["k"]) == k):
            b = int(r["subsample"])
            idx = np.load(ROOT / checkpoint / f"subsample_{b:02d}_indices.npy")
            sub = arrays(checkpoint / f"subsample_{b:02d}_k{k}.npz")
            require(len(idx) == int(.8 * discovery.sum()) and len(set(idx)) == len(idx), "Subsample size/replacement")
            close(float(r["ari"]), ari(labels[idx], sub["labels"]))
            require(int(sub["n_init"]) == int(sub["converged_initializations"]) == 20, "Stability initialization convergence")
    rank_columns = [rankdata(-np.array([float(r[key]) for r in metrics]), method="average") for key in ("silhouette", "stability_median_ari", "smallest_cluster_fraction")]
    ranks = np.mean(rank_columns, axis=0)
    chosen = int(metrics[min(range(len(metrics)), key=lambda i: (ranks[i], int(metrics[i]["k"])) )]["k"])
    require(chosen == summary["selected_k"], "Outcome-free k selection differs")
    close(ranks, [float(r["mean_selection_rank"]) for r in metrics])
    model = arrays(cache_dir / "frozen_model.npz")
    labels = cdist(scores[:, :count], model["centers"], metric="sqeuclidean").argmin(axis=1)
    assignments = rows(report_dir / "assignments.csv")
    require([r["patient_id"] for r in assignments] == d["patient_id"].tolist(), "Assignment identifiers/order")
    require(np.array_equal(labels, [int(r["cluster"]) for r in assignments]), "Frozen assignments")
    close(summary["confirmation_silhouette"], silhouette(scores[confirmation, :count], labels[confirmation]))
    for row in rows(report_dir / "cluster_descriptions.csv"):
        mask = (d["split"] == row["split"]) & (labels == int(row["cluster"]))
        if row["source"] != "all":
            mask &= d["source"] == row["source"]
        known = mask & np.isfinite(d["outcome"])
        require(int(row["patients"]) == mask.sum(), "Cluster count")
        require(int(row["known_outcome_patients"]) == known.sum(), "Known outcome denominator")
        require(int(row["unknown_outcome_patients"]) == np.sum(mask & ~np.isfinite(d["outcome"])), "Unknown outcome count")
        require(int(row["positive_count"]) == d["outcome"][known].sum(), "Cluster positives")
        if known.any():
            close(float(row["positive_fraction_among_known"]), d["outcome"][known].mean())
    for row in summary["primary_comparison"]:
        ids = [i for i, pid in enumerate(d["patient_id"]) if pid in primary and d["split"][i] == row["split"] and (row["source"] == "all" or d["source"][i] == row["source"])]
        require(len(ids) == row["common_patients"], "Common-patient denominator")
        close(row["ari_to_primary"], ari(labels[ids], [int(primary[str(d["patient_id"][i])]["cluster"]) for i in ids]))
    return {"variant": name, "patients": len(d["patient_id"]), "selected_k": chosen,
            "selected_features": len(selected), "pca_components": count, "stability_rows": len(stability),
            "unknown_outcomes": int(np.isnan(d["outcome"]).sum()), "positive_outcomes": int(np.nansum(d["outcome"])),
            "confirmation_silhouette_recomputed_on_all": int(confirmation.sum())}


def verify_raw_features():
    primary = arrays("derived/primary_features.npz")
    pmap = {str(pid): i for i, pid in enumerate(primary["patient_id"])}
    result = {}
    for name in ("extended", "expanded"):
        d = arrays(Path("derived/secondary/profiles") / name / "input.npz")
        names = list(map(str, d["feature_names"]))
        common = [i for i, pid in enumerate(d["patient_id"]) if pid in pmap]
        median_cols = [j for j, name in enumerate(names) if name in primary["variable_names"]]
        source_cols = [list(primary["variable_names"]).index(names[j]) for j in median_cols]
        close(d["features"][np.ix_(common, median_cols)], primary["medians"][np.ix_([pmap[str(d["patient_id"][i])] for i in common], source_cols)])
        # Every added record is independently extracted; extended trends use a fixed ID sample.
        indices = [i for i, pid in enumerate(d["patient_id"]) if pid not in pmap] if name == "expanded" else np.linspace(0, len(common)-1, 12, dtype=int).tolist()
        for i in indices:
            file = ROOT / "data" / f"training_set{d['source'][i]}" / f"{d['patient_id'][i]}.psv"
            header = file.open(encoding="utf-8").readline().strip().split("|")
            raw = np.loadtxt(file, delimiter="|", skiprows=1, ndmin=2)
            time = raw[:, header.index("ICULOS")]
            baseline = (time >= 1) & (time <= 24)
            for j, feature in enumerate(names):
                # Both statistics use original, irregular observation-time coordinates.
                variable, stat = feature, "median"
                for suffix in ("_iqr", "_slope", "__iqr", "__slope"):
                    if feature.lower().endswith(suffix):
                        variable, stat = feature[:-len(suffix)], suffix.strip("_")
                        break
                values = raw[baseline, header.index(variable)]
                times = time[baseline]
                finite = np.isfinite(values)
                v, t = values[finite], times[finite]
                expected = np.nan
                if stat == "median" and len(v):
                    expected = np.median(v)
                elif stat == "iqr" and len(v) >= 3:
                    expected = np.subtract(*np.quantile(v, [.75, .25]))
                elif stat == "slope" and len(np.unique(t)) >= 3:
                    expected = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t]), v, rcond=None)[0][1]
                close(d["features"][i, j], expected, f"Raw {feature} mismatch for {d['patient_id'][i]}")
        result[name] = {"common_primary_baselines_compared": len(common), "raw_records_recomputed": len(indices)}
    h = arrays("derived/secondary/horizon48/features.npz")
    close(h["medians"], primary["medians"][[pmap[str(pid)] for pid in h["patient_id"]]])
    result["horizon48"] = {"common_primary_baselines_compared": len(h["patient_id"])}
    return result


def verify_rules():
    h = arrays("derived/secondary/horizon48/features.npz")
    primary = arrays("derived/primary_features.npz")
    base_pre = obj("reports/features/preprocessing.json")
    fresh_pre = obj("reports/secondary/horizon48/preprocessing.json")
    tables = [
        ("reports/secondary/horizon48/rules/frozen_primary_evaluations.csv", False),
        ("reports/secondary/horizon48/rules/fresh/evaluations.csv", True),
    ]
    checked = 0
    for path, fresh in tables:
        for row in rows(path):
            scenario = row.get("scenario", "restricted_horizon25_48")
            data = primary if scenario == "original_primary_any_later" else h
            outcome = data["primary_observed_outcome"] if scenario == "restricted_any_later" else data["outcome"]
            pre = fresh_pre if fresh else base_pre
            eligible = data["split"] == row["split"]
            if row["source"] != "all":
                eligible &= data["source"] == row["source"]
            antecedent = np.ones(len(outcome), dtype=bool)
            complete = np.ones(len(outcome), dtype=bool)
            for item in row["antecedent"].split(" AND "):
                variable, state = item.split("=")
                j = list(data["variable_names"]).index(variable)
                v = data["medians"][:, j]
                observed = np.isfinite(v)
                complete &= observed
                if state in ("observed", "missing"):
                    antecedent &= observed if state == "observed" else ~observed
                else:
                    q1, q2 = pre["tertile_edges"][variable]
                    antecedent &= observed & ((v <= q1) if state == "lower" else ((v > q1) & (v <= q2)) if state == "middle" else (v > q2))
            if row["scope"] == "antecedent_complete_case":
                eligible &= complete
            y, x = outcome[eligible].astype(bool), antecedent[eligible]
            n, nx, ny, joint = len(y), int(x.sum()), int(y.sum()), int(np.sum(x & y))
            for key, value in (("n", n), ("antecedent_count", nx), ("outcome_count", ny), ("joint_count", joint)):
                require(int(row[key]) == value, f"Rule {key} mismatch")
            for key, value in (("support", joint/n if n else None), ("confidence", joint/nx if nx else None),
                               ("lift", (joint/nx)/(ny/n) if nx and ny else None)):
                if value is None:
                    require(row[key] == "", f"Undefined rule {key} must be empty")
                else:
                    close(float(row[key]), value)
            checked += 1
    fresh = obj("reports/secondary/horizon48/rules/fresh/summary.json")
    threshold = max(20, int(np.ceil(.005 * np.sum(h["split"] == "discovery"))))
    require(fresh["minimum_discovery_joint_count"] == threshold, "Rule threshold relaxed")
    candidates = rows("reports/secondary/horizon48/rules/fresh/discovery_candidates.csv")
    require(all(int(r["joint_count"]) >= threshold for r in candidates), "Below-threshold candidate")
    frozen = rows("reports/secondary/horizon48/rules/fresh/frozen_selected.csv")
    disc = h["split"] == "discovery"
    y = h["outcome"][disc].astype(bool)
    for family in ("physiology", "observation_process"):
        masks = {}
        for j, variable in enumerate(h["variable_names"]):
            v = h["medians"][disc, j]
            observed = np.isfinite(v)
            if family == "observation_process":
                masks[f"{variable}=observed"] = observed
                masks[f"{variable}=missing"] = ~observed
            elif variable in fresh_pre["selected_variables"]:
                q1, q2 = fresh_pre["tertile_edges"][str(variable)]
                masks[f"{variable}=lower"] = observed & (v <= q1)
                masks[f"{variable}=middle"] = observed & (v > q1) & (v <= q2)
                masks[f"{variable}=upper"] = observed & (v > q2)
        eligible = {key: value for key, value in masks.items() if np.sum(value & y) >= threshold}
        computed = {key: (int(np.sum(value & y)), int(value.sum())) for key, value in eligible.items()}
        for a, b in itertools.combinations(sorted(eligible), 2):
            if a.split('=')[0] == b.split('=')[0]:continue
            value = eligible[a] & eligible[b]
            joint = int(np.sum(value & y))
            if joint >= threshold:computed[f"{a} AND {b}"] = (joint, int(value.sum()))
        saved = {r["antecedent"]: r for r in candidates if r["family"] == family}
        require(set(computed) == set(saved), "Fresh discovery candidate search differs")
        retained = []
        for antecedent, (joint, nx) in computed.items():
            require(int(saved[antecedent]["joint_count"]) == joint and int(saved[antecedent]["antecedent_count"]) == nx, "Fresh candidate discovery counts differ")
            parts = antecedent.split(" AND ")
            redundant = len(parts) == 2 and any(joint * computed[part][1] <= computed[part][0] * nx for part in parts)
            if not redundant:retained.append((antecedent, joint, nx))
        retained.sort(key=lambda r: (-(r[1]/r[2])/(y.sum()/len(y)), -r[1], r[0]))
        actual = sorted([r for r in frozen if r["family"] == family], key=lambda r: int(r["selection_rank"]))
        require([r["antecedent"] for r in actual] == [r[0] for r in retained[:10]], "Fresh frozen discovery order/redundancy differs")
    original = {r["rule_id"]: r for r in rows("reports/rules/frozen_selected.csv") if r["family"] == "physiology"}
    pooled = rows("reports/secondary/horizon48/rules/frozen_primary_confirmation.csv")
    for scenario, denominator, positives in (("original_primary_any_later", 6965, 346), ("restricted_any_later", 2331, 273), ("restricted_horizon25_48", 2331, 42)):
        subset = [r for r in pooled if r["scenario"] == scenario]
        require(len(subset) == 10 and {r["rule_id"] for r in subset} == set(original), "Original frozen rules missing from scenario")
        for r in subset:
            require(r["antecedent"] == original[r["rule_id"]]["antecedent"] and r["selection_rank"] == original[r["rule_id"]]["selection_rank"], "Original rule order/definition changed")
            require(int(r["n"]) == denominator and int(r["outcome_count"]) == positives, "Scenario denominator differs")
    return {"all_rule_evaluation_rows_recomputed": checked, "discovery_minimum_joint_count": threshold,
            "fresh_candidates_reconstructed": len(candidates), "fresh_ranking_reconstructed": True,
            "all_original_frozen_rule_scenarios_complete": True}


def main():
    checks = []
    failure = None
    try:
        before = obj("reports/validation/secondary_completion/primary_inputs_before.json")
        require(all(digest(path) == expected for path, expected in before.items()), "Protected primary artifact changed")
        checks.append({"check": "original_primary_artifacts_unchanged", "files": len(before)})
        audit = {r["patient_id"]: r for r in rows("reports/audit/patient_summary.csv")}
        manifest = {r["patient_id"]: r for r in rows("reports/cohorts/patient_splits.csv")}
        primary = {r["patient_id"]: r for r in rows("reports/models/assignments.csv")}
        for name, report, cache in (
            ("extended", "reports/secondary/profiles/extended", "derived/secondary/profiles/extended"),
            ("expanded", "reports/secondary/profiles/expanded", "derived/secondary/profiles/expanded"),
            ("horizon48", "reports/secondary/horizon48/models", "derived/secondary/horizon48/models"),
        ):
            print(f"Independently checking {name}", flush=True)
            checks.append({"check": name, **verify_variant(name, Path(report), Path(cache), audit, manifest, primary)})
        checks.append({"check": "baseline_and_trend_extraction", **verify_raw_features()})
        checks.append({"check": "rule_point_estimates", **verify_rules()})
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    result = {"status": "failed" if failure else "passed", "checks": checks, "error": failure,
              "verifier_sha256": digest("scripts/verify_secondary.py"),
              "limits": ["Stability fits are not rerun: cached assignments, convergence and ARI aggregates are independently checked.",
                         "Patient bootstrap confidence intervals are not rerun; all saved rule point estimates are recomputed.",
                         "Extended trends are independently extracted for 12 fixed records; all 665 added baseline records are extracted.",
                         "Raw-file integrity is inherited from the earlier full audit; this verifier checks all protected primary artifacts."]}
    out = ROOT / "reports/validation/secondary_completion/evidence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if failure:
        raise AssertionError(failure)
    print(f"Passed {len(checks)} independent secondary evidence groups.", flush=True)


if __name__ == "__main__":
    main()
