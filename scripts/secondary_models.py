"""Isolated secondary PCA/K-means engine with discovery-only fitting.

Public API: run_variant(name, data, output_dir, cache_dir, **options).
Required arrays: patient_id, source, split, features, feature_names, outcome.
An unknown outcome is NaN, never zero. Outcome does not enter model selection.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.stats import rankdata

from numerics import fit_pca, transform_pca, fit_kmeans, predict_kmeans, adjusted_rand, silhouette


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    rows = [clean(row) for row in rows]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["empty"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fit_preprocessing(raw, sources, feature_names, coverage_threshold=.70):
    """Accept discovery rows only; return parameters and its standardized matrix."""
    raw = np.asarray(raw, dtype=float)
    sources = np.asarray(sources)
    observed = np.isfinite(raw)
    coverage = {}
    for source in ("A", "B"):
        mask = sources == source
        if not mask.any():
            raise ValueError(f"No discovery observations for source {source}")
        coverage[source] = observed[mask].mean(axis=0)
    selected = np.flatnonzero((coverage["A"] >= coverage_threshold) & (coverage["B"] >= coverage_threshold))
    if not len(selected):
        raise ValueError("No features meet source-specific discovery coverage")
    values = raw[:, selected]
    imputation = np.nanmedian(values, axis=0)
    filled = np.where(np.isfinite(values), values, imputation)
    mean, scale = filled.mean(axis=0), filled.std(axis=0, ddof=0)
    keep = np.isfinite(scale) & (scale > 0)
    dropped = selected[~keep]
    selected, imputation, mean, scale = selected[keep], imputation[keep], mean[keep], scale[keep]
    if not len(selected):
        raise ValueError("No nonconstant discovery features")
    names = np.asarray(feature_names)[selected]
    edges = {}
    for i, name in zip(selected, names):
        observed_values = raw[np.isfinite(raw[:, i]), i]
        edges[str(name)] = np.quantile(observed_values, [1 / 3, 2 / 3]).tolist()
    metadata = {
        "coverage_threshold": coverage_threshold, "selected_indices": selected.tolist(),
        "selected_variables": names.tolist(), "median_imputation": imputation.tolist(),
        "mean": mean.tolist(), "scale": scale.tolist(), "standard_deviation_ddof": 0,
        "tertile_edges": edges, "tertile_boundary_rule": "lower x<=q1; middle q1<x<=q2; upper x>q2; missing stays absent",
        "tertile_fit": "Linear 1/3 and 2/3 quantiles of observed discovery values; no imputed observations",
        "discovery_coverage_by_source": {s: dict(zip(map(str, feature_names), v.tolist())) for s, v in coverage.items()},
        "dropped_zero_variance_variables": np.asarray(feature_names)[dropped].tolist(),
    }
    return metadata, transform_preprocessing(raw, metadata)


def transform_preprocessing(raw, metadata):
    values = np.asarray(raw, dtype=float)[:, metadata["selected_indices"]]
    filled = np.where(np.isfinite(values), values, np.asarray(metadata["median_imputation"]))
    return (filled - np.asarray(metadata["mean"])) / np.asarray(metadata["scale"])


def choose_candidate(metrics):
    """Predeclared equal mean rank; no labels or confirmation metrics accepted."""
    rows = [dict(row) for row in metrics]
    for key in ("silhouette", "stability_median_ari", "smallest_cluster_fraction"):
        values = np.asarray([row[key] if row[key] is not None else -np.inf for row in rows])
        for row, rank in zip(rows, rankdata(-values, method="average")):
            row[key + "_rank"] = float(rank)
    for row in rows:
        row["mean_selection_rank"] = float(np.mean([row[key + "_rank"] for key in ("silhouette", "stability_median_ari", "smallest_cluster_fraction")]))
    chosen = min(rows, key=lambda row: (row["mean_selection_rank"], row["k"]))["k"]
    return chosen, rows


def outcome_description(outcomes, rng=None, replicates=1000):
    values = np.asarray(outcomes, dtype=float)
    known = values[np.isfinite(values)]
    if not np.isin(known, [0, 1]).all():
        raise ValueError("Known outcomes must be binary")
    low = high = None
    if len(known) and rng is not None:
        low, high = np.quantile(rng.binomial(len(known), known.mean(), replicates) / len(known), [.025, .975])
    return {"patients": len(values), "known_outcome_patients": len(known),
            "unknown_outcome_patients": int((~np.isfinite(values)).sum()), "positive_count": int(known.sum()),
            "positive_fraction_among_known": float(known.mean()) if len(known) else None,
            "positive_ci_low": low, "positive_ci_high": high}


def array_fingerprint(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        array = np.ascontiguousarray(data[key])
        if array.dtype.kind == "O":
            raise ValueError(f"Object array is unsupported: {key}")
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def cached_fit(path, values, k, seed, n_init):
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    fitted = fit_kmeans(values, k, seed=seed, n_init=n_init)
    np.savez_compressed(path, **fitted)
    return fitted


def bootstrap_median_contrast(a, b, rng, replicates):
    a, b = np.asarray(a), np.asarray(b)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return None, None, None
    draws = np.empty(replicates)
    for i in range(replicates):
        draws[i] = np.median(a[rng.integers(len(a), size=len(a))]) - np.median(b[rng.integers(len(b), size=len(b))])
    low, high = np.quantile(draws, [.025, .975])
    return float(np.median(a) - np.median(b)), float(low), float(high)


def compare_primary(data, labels, primary_assignments):
    if primary_assignments is None:
        return []
    with Path(primary_assignments).open(newline="", encoding="utf-8") as handle:
        primary = {row["patient_id"]: row for row in csv.DictReader(handle)}
    rows = []
    for split in ("discovery", "confirmation"):
        for source in ("all", "A", "B"):
            pairs = [(i, primary[str(pid)]) for i, pid in enumerate(data["patient_id"])
                     if str(pid) in primary and data["split"][i] == split
                     and primary[str(pid)]["split"] == split
                     and (source == "all" or data["source"][i] == source)]
            indices = [i for i, _ in pairs]
            original = [int(row["cluster"]) for _, row in pairs]
            rows.append({"split": split, "source": source, "common_patients": len(pairs),
                         "ari_to_primary": adjusted_rand(labels[indices], original) if len(pairs) >= 2 else None})
    return rows


def run_variant(name, data, output_dir, cache_dir, *, feature_coverage=.70, seed=42,
                stability_replicates=30, primary_assignments=None, metadata=None,
                k_values=(2, 3, 4, 5, 6), n_init=20, bootstrap_replicates=1000):
    output_dir, cache_dir = Path(output_dir), Path(cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    data = {key: np.asarray(value) for key, value in data.items()}
    required = ("patient_id", "source", "split", "features", "feature_names", "outcome")
    if any(key not in data for key in required):
        raise ValueError("Missing required data arrays")
    n = len(data["patient_id"])
    if len(set(data["patient_id"])) != n or len(data["feature_names"]) != data["features"].shape[1]:
        raise ValueError("Duplicate patient IDs or mismatched feature names")
    if any(len(data[key]) != n for key in required if key != "feature_names"):
        raise ValueError("Patient arrays have different lengths")
    if set(data["split"]) != {"discovery", "confirmation"}:
        raise ValueError("Both frozen subsets are required")
    if not set(data["source"]).issubset({"A", "B"}) or np.isinf(data["features"]).any():
        raise ValueError("Unexpected source or infinite feature")
    outcome_description(data["outcome"])
    params = {"name": name, "feature_coverage": feature_coverage, "seed": seed,
              "stability_replicates": stability_replicates, "subsample_fraction": .8,
              "k_values": list(k_values), "n_init": n_init, "bootstrap_replicates": bootstrap_replicates,
              "pca_variance_target": .8, "silhouette_sample_maximum": 5000}
    signature_payload = {"params": params, "arrays_sha256": array_fingerprint(data),
                         "engine_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         "numerics_sha256": hashlib.sha256(Path(__file__).with_name("numerics.py").read_bytes()).hexdigest(),
                         "numpy_version": np.__version__, "scipy_version": scipy.__version__}
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    checkpoint = cache_dir / "checkpoints" / signature[:20]
    checkpoint.mkdir(parents=True, exist_ok=True)
    signature_path = checkpoint / "signature.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature_payload:
        raise RuntimeError("Checkpoint signature collision")
    save_json(signature_path, signature_payload)
    save_json(cache_dir / "active_signature.json", {"signature": signature, **signature_payload})
    np.savez_compressed(cache_dir / "input.npz", **data)

    discovery = data["split"] == "discovery"
    confirmation = data["split"] == "confirmation"
    raw, names = data["features"].astype(float), data["feature_names"]
    preprocessing, xd = fit_preprocessing(raw[discovery], data["source"][discovery], names, feature_coverage)
    preprocessing.update({"seed": seed, "signature": signature, "discovery_patients": int(discovery.sum()),
                          "confirmation_patients": int(confirmation.sum())})
    save_json(output_dir / "preprocessing.json", preprocessing)
    x = transform_preprocessing(raw, preprocessing)
    pca = fit_pca(xd)
    count = pca["n_components_80"]
    scores = transform_pca(x, pca)
    np.savez_compressed(cache_dir / "prepared.npz", patient_id=data["patient_id"], split=data["split"], X=x,
                        selected_indices=np.asarray(preprocessing["selected_indices"]),
                        selected_variables=np.asarray(preprocessing["selected_variables"]))
    np.savez_compressed(cache_dir / "pca.npz", **pca)
    np.savez_compressed(cache_dir / "scores.npz", patient_id=data["patient_id"], split=data["split"], scores=scores)
    write_csv(output_dir / "pca_variance.csv", ({"component": i + 1, "variance": v, "ratio": r, "cumulative_ratio": c}
              for i, (v, r, c) in enumerate(zip(pca["explained_variance"], pca["explained_variance_ratio"], np.cumsum(pca["explained_variance_ratio"])))))
    write_csv(output_dir / "pca_loadings.csv", ({"component": i + 1, "variable": variable,
              "weight": pca["components"][i, j], "loading": pca["components"][i, j] * np.sqrt(pca["explained_variance"][i])}
              for i in range(x.shape[1]) for j, variable in enumerate(preprocessing["selected_variables"])))
    sample = np.sort(np.random.default_rng(seed).choice(len(xd), min(5000, len(xd)), replace=False))
    np.save(cache_dir / "silhouette_discovery_indices.npy", sample)
    fits, metrics = {}, []
    for k in k_values:
        fitted = cached_fit(checkpoint / f"candidate_k{k}.npz", scores[discovery, :count], k, seed, n_init)
        fits[k] = fitted
        sizes = np.bincount(fitted["labels"], minlength=k)
        metrics.append({"k": k, "silhouette": silhouette(scores[discovery, :count][sample], fitted["labels"][sample]),
                        "smallest_cluster_n": int(sizes.min()), "smallest_cluster_fraction": sizes.min() / len(xd),
                        "inertia": float(fitted["inertia"]), "converged_initializations": int(fitted["converged_initializations"])})
        print(f"{name}: k={k}, silhouette={metrics[-1]['silhouette']:.4f}, sizes={sizes.tolist()}", flush=True)
    stability = []
    for b in range(stability_replicates):
        batch_path = checkpoint / f"stability_{b:02d}.json"
        if batch_path.exists():
            batch = json.loads(batch_path.read_text())
        else:
            idx = np.sort(np.random.default_rng(seed + 1000 + b).choice(len(xd), int(np.floor(.8 * len(xd))), replace=False))
            sub_pre, sub_x = fit_preprocessing(raw[discovery][idx], data["source"][discovery][idx], names, feature_coverage)
            sub_pca = fit_pca(sub_x)
            sub_scores = transform_pca(sub_x, sub_pca, sub_pca["n_components_80"])
            batch = []
            for k in k_values:
                fitted = cached_fit(checkpoint / f"subsample_{b:02d}_k{k}.npz", sub_scores, k, seed, n_init)
                batch.append({"subsample": b, "k": k, "patients": len(idx), "selected_features": len(sub_pre["selected_indices"]),
                              "n_components": sub_scores.shape[1], "ari": adjusted_rand(fits[k]["labels"][idx], fitted["labels"]),
                              "converged_initializations": int(fitted["converged_initializations"])})
            save_json(checkpoint / f"subsample_{b:02d}_preprocessing.json", sub_pre)
            np.save(checkpoint / f"subsample_{b:02d}_indices.npy", idx)
            save_json(batch_path, batch)
        stability.extend(batch)
        print(f"{name}: stability {b + 1}/{stability_replicates}", flush=True)
    write_csv(output_dir / "stability.csv", stability)
    for row in metrics:
        values = np.asarray([r["ari"] for r in stability if r["k"] == row["k"]])
        row.update({"stability_median_ari": np.median(values), "stability_p25": np.quantile(values, .25),
                    "stability_p75": np.quantile(values, .75), "stability_minimum": values.min()})
    chosen, metrics = choose_candidate(metrics)
    write_csv(output_dir / "candidate_metrics.csv", metrics)
    model = fits[chosen]
    selected_raw = raw[:, preprocessing["selected_indices"]]
    selected_names = np.asarray(preprocessing["selected_variables"])
    discovery_profiles = np.vstack([np.nanmedian(selected_raw[discovery][model["labels"] == k], axis=0) for k in range(chosen)])
    contrast_indices = np.argsort(-np.ptp(discovery_profiles, axis=0) / np.asarray(preprocessing["scale"]), kind="stable")[:3]
    reference = int(np.argmax(np.bincount(model["labels"], minlength=chosen)))
    frozen = {"signature": signature, "selected_k": chosen, "n_components_80": count,
              "contrast_variables": selected_names[contrast_indices].tolist(), "reference_cluster": reference,
              "selection": "Minimum equal mean rank of descending discovery silhouette, median subsample ARI and smallest-cluster fraction; lower k breaks ties; no outcome used"}
    save_json(output_dir / "frozen_selection.json", frozen)
    np.savez_compressed(cache_dir / "frozen_model.npz", centers=model["centers"], **pca)
    labels = predict_kmeans(scores[:, :count], model["centers"])
    np.testing.assert_array_equal(labels[discovery], model["labels"])
    write_csv(output_dir / "assignments.csv", ({"patient_id": pid, "source": src, "split": split,
              "outcome": outcome, "outcome_known": int(np.isfinite(outcome)), "cluster": int(label),
              "PC1": score[0], "PC2": score[1] if len(score) > 1 else None}
              for pid, src, split, outcome, label, score in zip(data["patient_id"], data["source"], data["split"], data["outcome"], labels, scores)))
    rng = np.random.default_rng(seed)
    descriptions, profiles = [], []
    for split in ("discovery", "confirmation"):
        for source in ("all", "A", "B"):
            for cluster in range(chosen):
                mask = (data["split"] == split) & (labels == cluster)
                if source != "all":
                    mask &= data["source"] == source
                if not mask.any():
                    continue
                row = {"split": split, "source": source, "cluster": cluster,
                       **outcome_description(data["outcome"][mask], rng, bootstrap_replicates),
                       "source_A_fraction": float(np.mean(data["source"][mask] == "A")),
                       "missing_selected_fraction": float(np.mean(~np.isfinite(selected_raw[mask]))),
                       "any_standardized_value_above_abs5_fraction": float(np.mean((np.abs(x[mask]) > 5).any(axis=1)))}
                for descriptor in ("age", "gender", "future_hours"):
                    if descriptor in data:
                        row[descriptor + "_median"] = np.nanmedian(data[descriptor][mask])
                descriptions.append(row)
                for j, variable in enumerate(selected_names):
                    values = selected_raw[mask, j]
                    finite = values[np.isfinite(values)]
                    item = {"split": split, "source": source, "cluster": cluster, "variable": variable,
                            "patients": int(mask.sum()), "observed_patients": len(finite),
                            "median": np.median(finite) if len(finite) else None,
                            "p25": np.quantile(finite, .25) if len(finite) else None,
                            "p75": np.quantile(finite, .75) if len(finite) else None,
                            "missing_fraction": float(np.mean(~np.isfinite(values)))}
                    if "observed_counts" in data:
                        item["mean_observed_count"] = np.mean(data["observed_counts"][mask, preprocessing["selected_indices"][j]])
                    profiles.append(item)
    write_csv(output_dir / "cluster_descriptions.csv", descriptions)
    write_csv(output_dir / "cluster_profiles.csv", profiles)
    contrasts = []
    for split in ("discovery", "confirmation"):
        for cluster in range(chosen):
            if cluster == reference:
                continue
            for j in contrast_indices:
                point, low, high = bootstrap_median_contrast(selected_raw[(data["split"] == split) & (labels == cluster), j],
                    selected_raw[(data["split"] == split) & (labels == reference), j], rng, bootstrap_replicates)
                contrasts.append({"split": split, "cluster": cluster, "reference_cluster": reference,
                                  "variable": selected_names[j], "median_difference": point, "ci_low": low, "ci_high": high})
    write_csv(output_dir / "profile_contrasts.csv", contrasts)
    comparison = compare_primary(data, labels, primary_assignments)
    write_csv(output_dir / "primary_comparison.csv", comparison)
    source_ari = [{"split": split, "patients": int((data["split"] == split).sum()),
                   "ari_cluster_vs_source": adjusted_rand(labels[data["split"] == split], data["source"][data["split"] == split])}
                  for split in ("discovery", "confirmation")]
    write_csv(output_dir / "source_ari.csv", source_ari)
    summary = {"variant": name, "signature": signature, "parameters": params, "metadata": metadata or {},
               "patients": n, "discovery_patients": int(discovery.sum()), "confirmation_patients": int(confirmation.sum()),
               "outcomes": outcome_description(data["outcome"]), "selected_variables": preprocessing["selected_variables"],
               "pca_components_80": count, "pca_retained_variance": np.sum(pca["explained_variance_ratio"][:count]),
               "pca_first_two_variance": np.sum(pca["explained_variance_ratio"][:2]), "selected_k": chosen,
               "candidate_metrics": metrics, "confirmation_silhouette": silhouette(scores[confirmation, :count], labels[confirmation]),
               "confirmation_silhouette_scope": "All confirmation patients; never used for selection",
               "primary_comparison": comparison, "source_ari": source_ari,
               "cluster_descriptions": [r for r in descriptions if r["source"] == "all"],
               "preprocessing_differences": {"coverage_threshold": feature_coverage, "selected_variables": preprocessing["selected_variables"]},
               "limits": ["Exploratory secondary analysis on the same public A/B data; not unseen-hospital validation",
                          "Different representation or population can change distances and selected k",
                          "Unknown outcomes are excluded from positive fractions and their bootstrap denominators",
                          "Bootstrap intervals condition on frozen discovery selection and do not adjust multiplicity"],
               "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}}
    save_json(output_dir / "summary.json", summary)
    checks = {"patients_unique": len(set(data["patient_id"])) == n, "finite_scaled_values": bool(np.isfinite(x).all()),
              "unknown_outcomes": int((~np.isfinite(data["outcome"])).sum()),
              "discovery_assignments_reproduced": True, "no_outcome_used_in_selection": True,
              "stability_rows": len(stability), "expected_stability_rows": stability_replicates * len(k_values),
              "all_candidates_converged": all(r["converged_initializations"] == n_init for r in metrics),
              "all_subsample_initializations_converged": all(r["converged_initializations"] == n_init for r in stability),
              "max_abs_discovery_mean": np.max(np.abs(x[discovery].mean(axis=0))),
              "max_discovery_std_error": np.max(np.abs(x[discovery].std(axis=0) - 1)),
              "profile_denominators_reconcile": all(r["known_outcome_patients"] + r["unknown_outcome_patients"] == r["patients"] for r in descriptions)}
    save_json(output_dir / "checks.json", checks)
    print(json.dumps(clean({"variant": name, "selected_k": chosen, "pca_components": count, "primary_comparison": comparison}), indent=2), flush=True)
    return clean(summary)
