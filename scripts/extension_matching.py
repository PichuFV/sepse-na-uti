"""Repeat the original respiratory-pattern comparison under alternative risk-set matches."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

try:
    from . import mine_temporal as temporal
except ImportError:  # Direct script invocation.
    import mine_temporal as temporal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/extensions/matching"
SEEDS = range(100, 130)


def respiratory_flags(windows, upper):
    medians = temporal.bin_medians(windows)[:, :, temporal.VARIABLES.index("Resp")]
    A = np.lib.stride_tricks.sliding_window_view(medians, 3, axis=1)
    return (A > upper).all(axis=-1).any(axis=1), np.isfinite(A).all(axis=-1).any(axis=1)


def component_interval(pairs, draws=5000):
    """Resample connected groups of pairs, keeping both roles of a patient together."""
    parent = {}
    def root(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    for row in pairs:
        source = row["source"]
        a, b = root((source, row["case_id"])), root((source, row["control_id"]))
        parent[b] = a
    groups = defaultdict(lambda: [0, 0])
    for row in pairs:
        key = root((row["source"], row["case_id"]))
        groups[key][0] += 1
        groups[key][1] += row["case_pattern"] - row["control_pattern"]
    size, diff = np.asarray(list(groups.values())).T
    picks = np.random.default_rng(42).integers(len(size), size=(draws, len(size)))
    distribution = diff[picks].sum(axis=1) / size[picks].sum(axis=1)
    return {"components": len(size), "largest_component_pairs": int(size.max()),
            "bootstrap_draws": draws, "interval": np.quantile(distribution, [.025,.975]).tolist()}


def summarize(rows):
    n = len(rows)
    case = sum(p["case_pattern"] for p in rows)
    control = sum(p["control_pattern"] for p in rows)
    seen_case = sum(p["case_observable"] for p in rows)
    seen_control = sum(p["control_observable"] for p in rows)
    return {"pairs": n, "case_pattern": case, "control_pattern": control,
            "case_only": sum(p["case_pattern"] > p["control_pattern"] for p in rows),
            "control_only": sum(p["case_pattern"] < p["control_pattern"] for p in rows),
            "support_difference": (case - control) / n,
            "case_observable": seen_case, "control_observable": seen_control,
            "case_support_if_observable": case / seen_case, "control_support_if_observable": control / seen_control}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    patients = temporal.load_patients(ROOT / "reports/audit/patient_summary.csv", ROOT / "reports/cohorts/patient_splits.csv")
    confirmation = [p for p in patients if p.split == "confirmation"]
    archived = [p for p in temporal.read_csv(ROOT / "reports/temporal/matched_pairs.csv") if p["split"] == "confirmation"]
    params = json.loads((ROOT / "reports/features/preprocessing.json").read_text(encoding="utf-8"))
    upper = params["temporal_edges"]["Resp"][1]

    @lru_cache(maxsize=None)
    def record(source, patient):
        return temporal.read_record(ROOT / "data" / f"training_set{source}" / f"{patient}.psv")
    @lru_cache(maxsize=None)
    def flags(source, patient, reference, role):
        window = temporal.extract_window(record(source, patient), reference, role)
        match, observable = respiratory_flags(window[None], upper)
        return int(match[0]), int(observable[0])
    def annotate(pairs):
        result = []
        for pair in pairs:
            reference = int(pair["reference_hour"])
            row = {k: pair[k] for k in ("source", "case_id", "control_id")}
            row["reference_hour"] = reference
            for role in ("case", "control"):
                row[role + "_pattern"], row[role + "_observable"] = flags(row["source"], row[role + "_id"], reference, role)
            result.append(row)
        return result
    original = annotate(archived)
    def subsets(rows):
        for source in ("pooled", "A", "B"):
            yield source, [p for p in rows if source == "pooled" or p["source"] == source]
    anchor = {source: {**summarize(rows), **component_interval(rows)} for source, rows in subsets(original)}
    assert (anchor["pooled"]["pairs"], anchor["pooled"]["case_pattern"], anchor["pooled"]["control_pattern"]) == (517, 180, 125)
    temporal.write_csv(OUT / "original_pairs.csv", original)
    original_keys = {(p["source"], p["case_id"]) for p in original}
    assignments = []
    all_keys = original_keys.copy()
    for seed in SEEDS:
        pairs, _ = temporal.match_cases(confirmation, seed=seed)
        rows = annotate(pairs)
        all_keys.intersection_update((p["source"], p["case_id"]) for p in rows)
        assignments.append((seed, rows))
    repeats = []
    for seed, rows in assignments:
        for source, subset in subsets(rows):
            keys = {(p["source"], p["case_id"]) for p in subset}
            common = [p for p in subset if (p["source"], p["case_id"]) in all_keys]
            repeats.append({"seed": seed, "source": source, **summarize(subset),
                            "overlap_with_archived_cases": len(keys & original_keys),
                            "common_cases": len(common), "common_case_difference": summarize(common)["support_difference"]})
    temporal.write_csv(OUT / "rematches.csv", repeats)
    summary = {}
    for source in anchor:
        group = [p for p in repeats if p["source"] == source]
        summary[source] = {}
        for name in ("pairs", "overlap_with_archived_cases", "support_difference", "common_cases", "common_case_difference"):
            v = [p[name] for p in group]
            summary[source][name] = dict(zip(("min","median","max"), np.quantile(v,[0,.5,1]).tolist()))
    out = {"resp_upper": upper, "seeds": list(SEEDS), "original": anchor, "rematch_ranges": summary}
    (OUT / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"original":anchor["pooled"],"rematches":summary["pooled"]}, indent=2))


if __name__ == "__main__":
    main()
