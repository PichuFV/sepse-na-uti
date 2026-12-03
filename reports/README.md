# Public aggregate research results

This directory contains a curated subset of the project’s computed scientific reports. All 22 local report targets cited by the final presentation are included. Counts, summary statistics, model metrics, PCA loadings, cluster profiles, association-rule estimates, selected temporal patterns, secondary analyses and extension results are retained.

## Reading the results

- [Primary cohort flow](cohorts/primary_cohort_flow.csv), [data audit](audit/summary.json) and [feature preparation](features/decisions.md).
- [Primary profiles](models/summary.json), [clustering decisions](models/decisions.md), [association rules](rules/summary.json) and [temporal patterns](temporal/decisions.md).
- [Classification metrics](classification/metrics.json), [training protocol](classification/model_protocol.json) and [feature-family importance](classification/importance.json).
- [Secondary profile analyses](secondary/profiles/decisions.md) and [48-hour analysis](secondary/horizon48/decisions.md).
- [Profile extensions](extensions/profiles/report.md), [rematching](extensions/matching/report.md), [rule transfer](extensions/rule_transport/report.md), [temporal feature tests](extensions/temporal/report.md), [recorded-time models](extensions/clock/report.md), [conditional ranking](extensions/conditional_ranking/report.md), [simple baselines](extensions/simple_baselines/report.md), [hospital transfer](extensions/transfer/report.md), [threshold adaptation](extensions/adaptation/report.md) and [alert policies](extensions/alerts/report.md).

## What is deliberately not distributed here

Raw records, patient-level cohorts and splits, individual cluster assignments, matched-pair/window records, saved patient-hour predictions, fitted model binaries, record-level audit examples, UI screenshots/backups and operational caches are excluded. The large exhaustive temporal candidate-count grids are also omitted; selected patterns, their aggregate measurements, sensitivity results and summaries remain available. Reproduction requires the separately obtained PhysioNet data and generated intermediate files.

Some JSON provenance fields name original scripts or derived `.npy`/`.npz` files. These are lineage references, not downloadable dependencies of the presentation. Input hashes are preserved. No claim is made that those per-record artifacts are included in this public bundle.

## Public-copy changes

- `secondary/horizon48/rules/fresh/summary.json`: two absolute workstation paths were normalized to project-relative provenance paths.
- `extensions/profiles/verification.json`: twelve individual audit examples were replaced by their count; machine-specific library paths were removed. Aggregate verification outcomes and runtime/library versions remain.
- `extensions/profiles/report.md` and `extensions/matching/report.md`: links to omitted patient-membership/original-pair tables became explicit non-link omission notices.

No scientific result values were changed. [publication_manifest.json](publication_manifest.json) records every included file, its original and public SHA-256 hashes, exact public-copy changes, exclusions and completed packaging checks. Aggregate figure assets may be supplied separately by the site build and are outside this tabular/text manifest.
