# Which association rules recur at the other hospital?

We independently mined the ten highest-ranked physiology rules and ten highest-ranked measurement rules at each hospital. We fitted coverage, value cutpoints and rankings using that hospital's discovery patients. We then applied each frozen rule to both confirmation hospitals.

| Family | Discovery → confirmation | Rules observable | Lift above 1 | 95% bootstrap interval entirely above 1 |
|---|---|---:|---:|---:|
| Physiology | A → B | 10/10 | 9/10 | 4/10 |
| Physiology | B → A | 10/10 | 9/10 | 6/10 |
| Measurement | A → B | 10/10 | 10/10 | 10/10 |
| Measurement | B → A | 4/10 | 4/10 | 4/10 |

Lift divides the positive-outcome proportion among records satisfying the rule by the corresponding hospital's positive-outcome proportion. A value above 1 describes enrichment. An observable rule has at least one record satisfying its antecedent.

The strongest physiology rule discovered in A combined high phosphate and high respiratory rate. At B, 14 of 135 patients meeting that rule later had a positive label, giving lift **2.49** (95% interval 1.39–3.78). B's strongest physiology rule combined high BUN and low calcium. At A, 25 of 255 had the outcome, giving lift **1.61** (1.08–2.18).

Transfer of measurement rules was asymmetric. The top B rule required both EtCO₂ and arterial oxygen saturation (SaO₂) to be recorded. No A confirmation patient met it. Six of the ten B measurement rules had no A antecedent. Some physiological combinations were also rare. Only two B records met A's low-bicarbonate/high-respiratory-rate rule, with zero positives. Its exact 95% interval for the positive proportion spans 0%–84.2%. A joint-cell bootstrap cannot represent unseen events in an empty cell.

Discovery used 6,838 A and 9,413 B patients. Each source retained variables observed in at least 70% of its own discovery patients (20 variables in A, 17 in B), used observed patient-median tertiles, and required at least 35 or 48 patients jointly supporting the rule and outcome. We retained the original redundancy filter and ten-rule limit for each family. The 1,000-replicate lift intervals condition on source selection and have no multiplicity adjustment. Counts of intervals above 1 describe the returned rules.

Run `python scripts/extension_rule_transport.py`. All 40 [source-selected rules](source_selected.csv), all 80 [confirmation evaluations](evaluations.csv) and the [source cutpoints and counts](results.json) are available.
