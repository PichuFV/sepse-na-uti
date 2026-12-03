"""Mine rules at each hospital and apply its frozen rules and cutpoints to both sites."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import mine_rules as rules

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/extensions/rule_transport"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "derived/primary_features.npz") as data:
        medians, names = data["medians"], data["variable_names"]
        y, source, split = data["outcome"].astype(bool), data["source"], data["split"]
    results, protocol, summary, frozen = [], {}, [], []
    for training in ("A","B"):
        discovery = (source == training) & (split == "discovery")
        subset = medians[discovery]
        selected = np.flatnonzero(np.isfinite(subset).mean(axis=0) >= .70)
        selected = [i for i in selected if np.nanmin(subset[:,i]) != np.nanmax(subset[:,i])]
        edges = {str(names[i]):np.nanquantile(subset[:,i], [1/3,2/3]).tolist() for i in selected}
        floor = rules.minimum_joint_count(discovery.sum())
        protocol[training] = {"n":int(discovery.sum()),"minimum_joint_count":floor,"source_fitted_edges":edges}
        for family, (items, masks) in {
                "physiology":rules.value_items(medians, names, selected, edges),
                "observation_process":rules.observation_items(medians, names)}.items():
            candidates, stats = rules.mine_candidates(items, masks[discovery], y[discovery], family, floor)
            chosen, _ = rules.select_rules(candidates, 10)
            protocol[training][family] = stats
            for rank, rule in enumerate(chosen, 1):
                frozen.append({"training_source":training,"family":family,"rank":rank,"antecedent":rule.antecedent,
                               **rules.metrics(rule.counts)})
                for target in ("A","B"):
                    row = rules.evaluate(rule, masks, y, (source == target) & (split == "confirmation"),
                                         "confirmation", target, "all_patients", 1000, 42)
                    interval = (None, None)
                    if row["antecedent_count"]:
                        interval = binomtest(row["joint_count"], row["antecedent_count"]).proportion_ci(method="exact")
                    row["confidence_exact_low"], row["confidence_exact_high"] = interval
                    results.append({"training_source":training,"rank":rank, **row})
            for target in ("A","B"):
                group = [r for r in results if (r["training_source"],r["source"],r["family"])==(training,target,family)]
                summary.append({"training_source":training,"confirmation_source":target,"family":family,
                                "selected":len(group),"with_antecedent":sum(r["antecedent_count"] > 0 for r in group),
                                "point_lift_above_one":sum(r["lift"] is not None and r["lift"] > 1 for r in group),
                                "interval_above_one":sum(r["lift_ci_low"] is not None and r["lift_ci_low"] > 1 for r in group),
                                "zero_positive_nonempty_antecedents":sum(r["antecedent_count"] > 0 and r["joint_count"] == 0 for r in group)})
    rules.write_csv(OUT / "source_selected.csv", frozen)
    rules.write_csv(OUT / "evaluations.csv", results)
    output = {"coverage_threshold":.7,"max_rules_per_family":10,"bootstrap_draws":1000,
              "source_selection":protocol,"confirmation":summary}
    (OUT / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        if row["training_source"] != row["confirmation_source"]:
            print(row)


if __name__ == "__main__":
    main()
