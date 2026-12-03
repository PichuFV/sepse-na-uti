# How much does the choice of control change the respiratory finding?

In the original 517 confirmation pairs, sustained high respiratory rate occurred before 180 cases and 125 controls. The paired difference was **10.6 percentage points**. Repeating the matching 30 times gave **3.7 to 11.9 points**, with a median of **7.3 points**. Each repeat gave a positive difference within each hospital.

| Original assignment | Pairs | Case only | Control only | Difference | 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Both hospitals | 517 | 133 | 78 | +10.6 pp | +5.5 to +15.6 pp |
| A | 300 | 79 | 49 | +10.0 pp | +3.1 to +17.0 pp |
| B | 217 | 54 | 29 | +11.5 pp | +4.1 to +19.1 pp |

The comparison uses four three-hour bins in the 12 hours **before** the reference. Either sequence of three consecutive observed bin medians above the frozen discovery cutpoint of 19.5833 breaths/min qualifies. Among windows with sufficient respiratory measurements to evaluate at least one triple, support was 180/475 (37.9%) for cases and 125/495 (25.3%) for controls. These two denominators describe observability within each role.

The 30 repeats use seeds 100–129 and the original greedy exact hospital/ICU-hour algorithm on confirmation patients. A candidate control must have all 12 hours of history, remain label-negative at the reference and be available for matching. Controls can become cases later. Reassigning a control can change who is matchable later. The repeats yielded 509–526 pairs. Among the 506 cases matched in the original assignment and all 30 repeats, the case–control difference ranged from 4.5 to 11.9 points. The rematching range describes variation across these seeds.

For the original assignment, 85 records appeared in both roles. The bootstrap connects any pairs that share a record and resamples the resulting 432 independent-by-record groups 5,000 times. The largest contains four pairs. Intervals condition on the selected pattern, these matches and the recorded patients. The procedure does not account for screening candidate sequences in discovery or unmeasured differences between matched patients.

Run `python scripts/extension_matching.py` after the original temporal analysis. The response for each original pair *(record-level artifact; not included in the public aggregate bundle)*, [30 repeat assignments summarized by source](rematches.csv) and [exact estimates and intervals](results.json) accompany the report.

> Public bundle note: Links to record-level artifacts above were replaced with explicit omission notices. Aggregate results and their interpretation are unchanged.
