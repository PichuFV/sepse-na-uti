# Temporal analysis decisions

The analysis matched 1,636 case records to one control each. Cases contribute the twelve ICU hours before their first positive challenge label. Controls have the same source, split, and reference ICU hour, with no positive label through that reference. Later-positive controls remain eligible. The first positive label is the temporal reference, not clinical onset.

The global patient split is reused unchanged. Cases are processed by ascending reference hour and patient ID within source and split, with seeded random control selection. A control is used at most once per split. Patients appearing in both roles are listed in `role_overlap.csv`. `case_matching.csv` records every positive record and every unmatched reason.

Each three-hour bin uses observed medians for HR, Resp, MAP, Temp, and O2Sat. Frozen tertiles come from primary discovery baseline patient medians. Values equal to the lower boundary enter the lower range; values equal to the upper boundary enter the middle range. Ranges describe the data and are not clinical normality categories. Unmeasured bins remain unknown.

Sequences contain one event from each of two or three consecutive bins. Support counts distinct patients within each role once, even when a sequence recurs. Patterns containing any unknown event are separated from fully observed physiological patterns. All-unknown and mixed-unknown patterns have separate labels.

The discovery threshold is max(20, ceiling(5% of matched discovery cases)). No threshold was relaxed. Displays rank qualifying discovery patterns by case-minus-control support, then case count and lexical pattern label. The ten fully observed display patterns are fixed before confirmation counts are considered. Observation-pattern displays use the same discovery-only rule separately.

The planned sensitivities keep matching fixed. One permits at most two hours of causal forward filling within each window. The other uses the last six hours, giving two bins and therefore only length-two patterns. Each variant's displays are discovery-selected. `primary_pattern_sensitivity.csv` also follows the primary display patterns across applicable variants; three-event patterns are inapplicable to six-hour windows and are omitted there rather than reported as zero.

This matched, potentially overlapping sample supports descriptive sequence frequencies. It does not estimate population label prevalence or establish causal or predictive clinical performance. No inferential confidence intervals are reported. Coverage tables retain both observed and filled counts.

## Reproduction

Run `python scripts/mine_temporal.py` after cohort and feature preparation. `summary.json` records seeds, package versions, frozen edges, input hashes, counts, and the source-manifest hash. Raw files remain unchanged. The saved NPZ contains the extracted observed windows and discrete states, with patient, role, split, and timing metadata.
